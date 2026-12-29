"""The patches of one tile, from the scan alone.

    python patches.py PIPELINE_FOLDER ROLL.json OUT Z Y X [--side 192 384 384]    Z Y X: the tile's place in the grid, which starts at 0, 0, 0

It reads 40 voxels past every edge and keeps the points inside. Patches are cut off at the edge, and links join them again. There are no larger patches yet, so `inside` is each patch itself."""
import argparse
import ctypes
import json
import sys
import time
from pathlib import Path

import numpy as np

PAST = 40  # voxels read past every edge
EDGE = 0  # of those, the ones nobody needs an answer for
BY = 3  # voxels from a traced point that count as traced


def rows(n, of, values):
    """The mean of some values over each patch."""
    return np.stack([np.bincount(of, v, n) for v in values.T], 1) / np.bincount(of, minlength=n)[:, None]


def nearest(place, of, middle):
    """Of each patch, the point nearest its middle."""
    away = ((place - middle[of]) ** 2).sum(1)
    order = np.lexsort((away, of))
    return place[order[np.r_[True, of[order][1:] != of[order][:-1]]]]


def layers(scan, air, papyrus):
    """Points of three kinds, with their directions off the sheet: x y z, normal, strength.

    1: the middle of the layer whose fibres run round the roll. 2: of the layer whose fibres run up it.
    3: of whatever papyrus is left more than a few voxels from both, which is mostly in crushed places."""
    from turnfield.laps.tracing import LEAST, OFF, at, real, size
    from turnfield.laps.native import tracer

    trace, floor = tracer(), round(air + (papyrus - air) / 3)
    facing = np.empty((*(n // 4 for n in scan.shape), 3), "f4")
    trace.normals(at(scan), *size(scan), real(air), at(facing))
    fibres = np.zeros(scan.shape, "i1")
    trace.fibres(at(scan), *size(scan), at(facing), real(air), floor, at(fibres), EDGE)

    def crest(which):
        points = np.empty((trace.crests(at(which), *size(which), at(facing), real(OFF), real(LEAST)), 7), "f4")
        trace.take(at(points))
        return points

    found = [crest(fibres), crest(np.negative(fibres))]
    traced, rest = np.concatenate(found), np.empty(scan.shape, "i1")
    trace.rest(at(scan), *size(scan), at(traced), ctypes.c_int64(len(traced)), BY, floor, at(rest))
    return [*found, crest(rest)]


def cut(scan, corner, roll, lo, hi, air, papyrus, more=False, found=None):
    """One tile's patches, numbered layer by layer. No patch holds points of two layers.

    found: the points of the three layers, if card.py has found them already.
    more: also each point's own direction off the sheet (x y z) and strength, which the judging of links reads."""
    from turnfield.laps import tracing
    from turnfield.laps.native import tracer

    at, parts, n = tracing.at, [], 0
    for layer, points in enumerate(found if found is not None else layers(scan, air, papyrus), 1):
        if not len(points):
            continue
        points[:, :3] += np.array(corner[::-1])
        tracing.outward(points, roll.axis)
        c = np.empty(len(points), "i4")
        tracer().patches(at(points), ctypes.c_int64(len(points)), at(np.array(corner, "i8")), at(np.array(scan.shape, "i8")), at(c), None)
        place = points[:, 2::-1]
        mine = ((place >= lo) & (place < hi)).all(1)
        if mine.any():
            many, of = np.unique(c[mine], return_inverse=True)
            parts.append((place[mine], points[mine, 5:2:-1], of + n, np.full(len(many), layer, "u1"), points[mine, 3:7]))
            n += len(many)
    if not n:
        return dict(at=np.zeros((0, 3), "f4"), out=np.zeros((0, 3), "i1"), angle=np.zeros(0, "f4"), points=np.zeros(0, "i4"), inside=np.zeros(0, "i4"), layer=np.zeros(0, "u1"), place=np.zeros((0, 3), "f4"), of=np.zeros(0, "i4"), **(dict(own=np.zeros((0, 4), "f2")) if more else {}))
    place, out, of, layer, _ = (np.concatenate(v) for v in zip(*parts))
    middle, facing = nearest(place, of, rows(n, of, place)), rows(n, of, out)
    facing /= np.linalg.norm(facing, axis=1, keepdims=True) + 1e-9
    cy, cx = roll.middle(middle[:, 0])
    angle = np.arctan2(middle[:, 1] - cy, middle[:, 2] - cx) / (2 * np.pi)
    return dict(at=middle.astype("f4"), out=np.rint(facing * 127).astype("i1"), angle=angle.astype("f4"), points=np.bincount(of).astype("i4"), inside=np.arange(n, dtype="i4"), layer=layer, place=place.astype("f4"), of=of.astype("i4"), **(dict(own=np.concatenate([p[4] for p in parts]).astype("f2")) if more else {}))


def main():
    ask = argparse.ArgumentParser()
    ask.add_argument("pipeline", type=Path)
    ask.add_argument("roll", type=Path)
    ask.add_argument("out", type=Path)
    ask.add_argument("tile", type=int, nargs=3)
    ask.add_argument("--side", type=int, nargs=3, default=(192, 384, 384))
    args = ask.parse_args()
    sys.path[:0] = [str(args.pipeline), str(args.pipeline / "parts")]
    from turnfield.roll import Roll
    from turnfield.scan import Scan

    spec = json.loads(args.roll.read_text())
    roll, scan = Roll.of(spec.get("roll", spec)), None
    scan = Scan(roll.scan, workers=16)
    lo = np.array(args.tile) * args.side
    hi = lo + args.side
    corner, end = np.maximum(lo - PAST, 0), np.minimum(hi + PAST, scan.shape)
    begun = time.time()
    box = scan.box(corner, end)
    read = time.time()
    made = cut(box, corner, roll, lo, hi, spec["air"], spec["papyrus"])
    args.out.mkdir(parents=True, exist_ok=True)
    name = "-".join(f"{v:03d}" for v in args.tile)
    np.savez(args.out / f"part-{name}.npz", **made)
    (args.out / f"part-{name}.npz").replace(args.out / f"{name}.npz")
    (args.out / "head.json").write_text(json.dumps(dict(scan=roll.scan, corner=[0, 0, 0], side=list(args.side), scan_shape=[int(v) for v in scan.shape], roll=spec), indent=1))
    print(f"tile {name}: {len(made['at']):,} patches of {len(made['place']):,} points, scan {read - begun:.0f} s, cutting {time.time() - read:.0f} s")


if __name__ == "__main__":
    main()
