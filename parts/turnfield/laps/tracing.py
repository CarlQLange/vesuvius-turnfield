"""Finds papyrus in slabs of scan: points on the sheet's surface, with no turn numbers. Finished slabs are kept and skipped."""

import ctypes
import itertools
import os
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np

from ..scan import Scan
from .native import merger, tracer

OFF, LEAST, SMALL = 0.18, 0.12, 300
LINK, RAY, WEIGH_RAYS, WEAKEST = 2.0, 1.5, 3.0, 2.0  # how patches are joined

at = lambda a: a.ctypes.data_as(ctypes.c_void_p)
size = lambda a: [ctypes.c_int64(n) for n in a.shape]
real = ctypes.c_float


def levels(scan):
    """Air and papyrus grey levels from the histogram: air is the lower peak, and papyrus starts a third of the way from it to the upper one."""
    counts = np.bincount(scan[::16, ::4, ::4].ravel(), minlength=256).astype(float)
    counts[0] = 0
    smooth = np.convolve(counts, np.ones(5) / 5, "same")
    peaks = [i for i in range(8, 240) if smooth[i] == smooth[i - 7 : i + 8].max() and smooth[i] > 0.03 * smooth.max()]
    air = peaks[0]
    above = [i for i in peaks if i >= air + 30]
    if not above:
        raise ValueError(f"no papyrus peak in the scan's greys, only peaks at {peaks}")
    papyrus = max(above, key=lambda i: smooth[i])
    return air, round(air + (papyrus - air) / 3)


def surface(scan, air, cut):
    """Points on the crest of the layer whose fibres run round the roll: x y z, normal, strength."""
    trace = tracer()
    Z, Y, X = scan.shape
    facing = np.empty((Z // 4, Y // 4, X // 4, 3), "f4")
    trace.normals(at(scan), *size(scan), real(air), at(facing))
    fibres = np.zeros(scan.shape, "i1")
    trace.fibres(at(scan), *size(scan), at(facing), real(air), cut, at(fibres), 0)
    points = np.empty((trace.crests(at(fibres), *size(scan), at(facing), real(OFF), real(LEAST)), 7), "f4")
    trace.take(at(points))
    return points


def outward(points, axis):
    """Turns every normal away from the roll's centre. Also the angle of each point round it."""
    x, y = (points[:, k] - np.interp(points[:, 2], axis[:, 0], axis[:, k + 1]) for k in (0, 1))
    points[x * points[:, 3] + y * points[:, 4] < 0, 3:6] *= -1
    return np.arctan2(y, x).astype("f4")


def seam(a, b):
    """1 or -1 where going from angle a to angle b crosses the line the angles start from."""
    return np.where(b - a > np.pi, -1, np.where(b - a < -np.pi, 1, 0))


def pieces(points, angle, lo, shape, winding):
    """Which patch each point is in, and how many points the piece has that its patch ends up in."""
    trace = tracer()
    c, counts = np.empty(len(points), "i4"), np.empty(2, "i8")
    n = trace.patches(at(points), ctypes.c_int64(len(points)), at(np.array(lo, "i8")), at(np.array(shape, "i8")), at(c), at(counts))
    links, rays = ((np.empty(m, "i8"), np.empty(m, "i4")) for m in counts)
    trace.pairs(at(links[0]), at(links[1]), at(rays[0]), at(rays[1]))
    big = np.bincount(c, minlength=n).astype("i4")
    middle = np.arctan2(np.bincount(c, np.sin(angle), n), np.bincount(c, np.cos(angle), n))
    (a, b), w = np.divmod(links[0], n), LINK * links[1]
    keep = rays[1] >= 2
    (i, o), r = np.divmod(rays[0][keep], n), WEIGH_RAYS * RAY * rays[1][keep]
    A, B = np.r_[a, i], np.r_[b, o]
    turns = winding * seam(middle[A], middle[B]) + np.r_[np.zeros(len(a), "i4"), np.ones(len(i), "i4")]
    root, shift, told = np.empty(n, "i4"), np.empty(n, "i4"), np.zeros(5, "i8")
    form = lambda v, t: np.ascontiguousarray(v, t)
    lists = [form(A, "i4"), form(B, "i4"), form(turns, "i4"), form(np.arange(len(A)) >= len(a), "i1"), form(np.r_[w, r], "f4")]
    merger()(ctypes.c_int64(n), ctypes.c_int64(len(A)), *map(at, lists), real(WEAKEST), 10**9, at(big), at(root), at(shift), at(told))
    return c, np.bincount(root, big, n)[root][c]


def traced(scan, lo, roll, say=lambda what: None):
    """The points of one slab of scan whose corner is at lo: x y z, normal, and the patch each is in."""
    air, cut = levels(scan)
    points = surface(scan, air, cut)
    shape = scan.shape
    del scan
    say(f"{len(points)} points")
    points[:, :3] += np.array(lo[::-1])
    angle = outward(points, roll.axis)
    c, big = pieces(points, angle, lo, shape, roll.winding)
    keep = big >= SMALL
    say("joined")
    return dict(xyz=points[keep, :3], normal=np.round(points[keep, 3:6] * 127).astype("i1"), c=np.unique(c[keep], return_inverse=True)[1].astype("i4"))


def fetched(place, lo, hi, file):
    """A box of scan as a file, so that the next slab can wait on disk while this one is traced."""
    if file.exists():
        return file
    scan = Scan(place, workers=32)
    lo, hi, side = np.array(lo), np.minimum(hi, scan.shape), np.array(scan.meta["chunks"])
    half = file.with_name(file.name + ".part")
    out = np.lib.format.open_memmap(half, "w+", np.dtype(scan.meta["dtype"]), tuple(int(n) for n in hi - lo))

    def put(index):
        chunk = scan.chunk(index)
        if chunk is None:
            return
        corner = np.array(index) * side
        a, b = np.maximum(corner, lo), np.minimum(corner + side, hi)
        out[tuple(map(slice, a - lo, b - lo))] = chunk[tuple(map(slice, a - corner, b - corner))]

    with ThreadPoolExecutor(scan.workers) as pool:
        list(pool.map(put, itertools.product(*(range(a, b + 1) for a, b in zip(lo // side, (hi - 1) // side)))))
    out.flush()
    del out
    half.replace(file)
    return file


def trace(scroll, folder, say=print, slabs=None, far=lambda done, of: None):
    """Writes NAME.npz (xyz, normal, c) for every slab of the scroll, or only those named, that isn't in the folder yet."""
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    todo = [name for name in slabs or scroll.slabs if not (folder / f"{name}.npz").exists()]
    kept = bool(os.environ.get("TURNFIELD_KEEP"))  # the scan is on disk already, so it needs no second copy there

    def fetch(name):
        lo, hi = scroll.slabs[name]
        if not kept:
            return fetched(scroll.place, lo, hi, folder / f"scan-{name}.npy")
        scan = Scan(scroll.place, workers=16)
        return scan.box(lo, np.minimum(hi, scan.shape))

    with ThreadPoolExecutor(1) as ahead:
        waiting = ahead.submit(fetch, todo[0]) if todo else None
        for name, following in zip(todo, [*todo[1:], None]):
            start = time.time()
            tell = lambda what: say(f"slab {name}: {time.time() - start:.0f}s {what}", flush=True)
            here = waiting.result()
            tell("scan here")
            far(1, 4)
            waiting = ahead.submit(fetch, following) if following else None
            got = traced(here if kept else np.load(here), scroll.slabs[name][0], scroll.roll, tell)
            far(3, 4)
            half = folder / f"{name}.part.npz"
            np.savez(half, **got)
            half.replace(folder / f"{name}.npz")
            for spare in folder.glob(f"scan-{name}.npy*"):
                spare.unlink()
            tell(f"{len(got['c'])} points kept")
            far(4, 4)
