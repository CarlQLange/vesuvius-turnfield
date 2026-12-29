"""The boundary between papyrus and air, tile by tile: small patches of it, patches joined into pieces, and every bit of every piece.

P = patches(v, origin, axis)     v: anything that slices to uint8 (z, y, x): an array, a memmap, or a class that fetches
J = join(P)                      a piece number (face) and a count of turns for every patch
for tile in places(P, J): ...    every bit of every piece, one tile after another"""

import ctypes
import time
from concurrent.futures import ThreadPoolExecutor
from types import SimpleNamespace
import numpy as np
import numba as nb

from .native import merger, tiler

CELL, DS, PAD = 8, 4, 40
SET = dict(air=42.0, pap=111.0, thr=0.5, sig=1.0, cut=0.7, rounds=12, neck=6)
PATCH = np.dtype([("key", "u8")] + [(k, "i8") for k in ("n", "z", "y", "x", "nz", "ny", "nx", "side")])
EDGE = np.dtype([("a", "u8"), ("b", "u8"), ("n", "i8")])
FACET = np.dtype([("z", "i4"), ("y", "i4"), ("x", "i4"), ("d", "i1"), ("n", "i1", 3), ("c", "f4"), ("face", "i4"), ("turn", "i4"), ("patch", "u8")], align=True)
LOOK = np.dtype(
    [("a", "u8"), ("b", "u8"), ("n", "i4"), ("kind", "i4"), ("turn", "i4")] + [(k, "f4") for k in ("far", "inside", "grey", "narrow", "wide")], align=True
)
ptr = lambda a: a.ctypes.data_as(ctypes.c_void_p)
I = lambda *a: np.array(a, np.int64)


@nb.njit(parallel=True)
def side_by_side(ptr, ids, cz, cy, cx, Z, Y, X, pos, nor, sd, lat, n):
    "pairs of patches side by side on the same side but not touching: how far one stands above the other"
    cnt = np.zeros(n + 1, np.int64)
    out = np.empty((1, 2), np.int32)
    st = np.empty(1, np.float32)
    for ph in range(2):
        if ph == 1:
            cnt = np.cumsum(cnt)
            out = np.empty((cnt[-1], 2), np.int32)
            st = np.empty(cnt[-1], np.float32)
        for i in nb.prange(n):
            k = cnt[i] if ph else 0
            for a in range(max(cz[i] - 1, 0), min(cz[i] + 2, Z)):
                for b in range(max(cy[i] - 1, 0), min(cy[i] + 2, Y)):
                    for c in range(max(cx[i] - 1, 0), min(cx[i] + 2, X)):
                        q = (a * Y + b) * X + c
                        for w in range(ptr[q], ptr[q + 1]):
                            j = ids[w]
                            if j <= i or sd[j] != sd[i]:
                                continue
                            g = 0.0
                            h = 0.0
                            l = 0.0
                            for e in range(3):
                                d = pos[j, e] - pos[i, e]
                                g += d * (nor[i, e] + nor[j, e]) * 0.5
                                h += d * d
                                l += nor[i, e] * nor[j, e]
                            if l < 0.5 or h - g * g > lat * lat or abs(g) < 2.0:
                                continue
                            if ph:
                                out[k, 0] = i
                                out[k, 1] = j
                                st[k] = abs(g)
                            k += 1
            if ph == 0:
                cnt[i + 1] = k
    return out, st


def coarse(v, z0, z1, air):
    "the scan averaged over cubes of 4, for slices z0 to z1 of the coarse grid"
    Z, Y, X = z1 - z0, v.shape[1] // DS, v.shape[2] // DS
    out = np.empty((Z, Y, X), "f4")
    for a in range(Z):
        out[a] = v[(z0 + a) * DS : (z0 + a + 1) * DS, : Y * DS, : X * DS].reshape(DS, Y, DS, X, DS).mean((0, 2, 4), dtype="f4")
    return np.maximum(out, air, out=out)


def tiles(shape, size):
    return [
        (I(z, y, x), np.minimum(I(z, y, x) + size, shape))
        for z in range(0, shape[0], size[0])
        for y in range(0, shape[1], size[1])
        for x in range(0, shape[2], size[2])
    ]


def work(P, c0, c1, PAD=PAD):
    "what the compiled part is given for one tile"
    box = I(*P.shape)
    lo, hi = np.maximum(c0 - PAD, 0), np.minimum(c1 + PAD, box)
    g = np.ascontiguousarray(P.v[tuple(map(slice, lo, hi))])
    if not g[tuple(map(slice, c0 - lo, c1 - lo))].any():
        return None
    cbox = box // DS
    cl, ch = np.maximum(lo // DS - 20, 0), np.minimum(-(-hi // DS) + 20, cbox)
    s = np.array(P.small[tuple(map(slice, cl, ch))], "f4", order="C")
    A = P.axis
    at = lambda z: [np.interp(z + P.origin[0], A[:, 0], A[:, k]) - P.origin[3 - k] for k in (2, 1)]
    ay, ax = at((np.arange(lo[0] // DS, (hi[0] - 1) // DS + 1) + 0.5) * DS)
    st = np.array([P.set[k] for k in ("air", "pap", "thr", "sig", "cut", "rounds", "neck")], float)
    keep = [g, I(*g.shape), lo, box, st, s, I(*s.shape), cl, cbox, ay, ax, c0, c1]
    return keep, at(np.arange(lo[0], hi[0]))


def got(h):
    n = np.zeros(5, np.int64)
    tiler().sizes(ctypes.c_void_p(h), ptr(n))
    p, e, f = np.empty(n[0], PATCH), np.empty(n[1], EDGE), np.empty(n[2], FACET)
    k = np.empty(n[4], LOOK)
    tiler().take(ctypes.c_void_p(h), ptr(p), ptr(e), ptr(f), ptr(k))
    return p, e, f, n[3], k


def patches(v, origin, axis, size=(256, 512, 512), threads=4, log=False, hold=False, far=lambda done, of: None, **settings):
    "hold: keep what `finished` needs of every tile, about 12 bytes a facet, so that it needn't build them all again"
    t = time.time()
    P = SimpleNamespace(v=v, shape=v.shape, origin=origin, axis=axis, size=size, threads=threads, set=SET | settings)
    with ThreadPoolExecutor(threads) as pool:
        P.small = np.concatenate(list(pool.map(lambda z: coarse(v, z, min(z + 8, v.shape[0] // DS), P.set["air"]), range(0, v.shape[0] // DS, 8))))
    if log:
        print(f"  {time.time() - t:.0f}s coarse", flush=True)

    def one(c):
        w = work(P, *c)
        if not w:
            return None
        a, middle = w
        made = tiler().patches(*map(ptr, a))
        if hold:
            P.held.append((c, middle, tiler().hold(*map(ptr, (a[1], a[2], *c)), int(P.set["neck"]) + 4)))
        return got(made)

    P.held = []
    with ThreadPoolExecutor(threads) as pool:
        todo, out = tiles(v.shape, size), []
        for done, o in enumerate(pool.map(one, todo), 1):
            far(done, len(todo))
            if o:
                out.append(o)
    p = np.concatenate([o[0] for o in out])
    p = p[np.argsort(p["key"])]
    e = np.concatenate([o[1] for o in out])
    P.facets = sum(o[3] for o in out)
    del out
    if log:
        print(f"  {time.time() - t:.0f}s {len(p)} patches", flush=True)
    a, b = np.searchsorted(p["key"], e["a"]), np.searchsorted(p["key"], e["b"])
    assert (p["key"][np.minimum(a, len(p) - 1)] == e["a"]).all() and (p["key"][np.minimum(b, len(p) - 1)] == e["b"]).all()
    k = a * len(p) + b
    u, at = np.unique(k, return_inverse=True)
    P.edge = np.stack([u // len(p), u % len(p)], 1)
    P.border = np.bincount(at, e["n"])
    P.key, P.n = p["key"].copy(), p["n"].copy()
    mean = lambda *q: np.stack([(p[k] / p["n"]).astype("f4") for k in q], 1)
    P.pos, P.nor = mean("z", "y", "x"), mean("nz", "ny", "nx")
    P.nor /= np.linalg.norm(P.nor, axis=1)[:, None] + 1e-9
    P.side = np.sign(p["side"]).astype("i1")
    z = P.pos[:, 0] + origin[0]
    P.ang = (
        np.arctan2(P.pos[:, 1] + origin[1] - np.interp(z, axis[:, 0], axis[:, 2]), P.pos[:, 2] + origin[2] - np.interp(z, axis[:, 0], axis[:, 1])) / 2 / np.pi
    ).astype("f4")
    if log:
        print(f"  {time.time() - t:.0f}s table", flush=True)
    return P


def join(P, steps=True, thr=0.3, neg=1.0, tol=5.0, slack=2, frac=0.01, NT=720, lat=11.0, small=300, log=False, strict=0):
    "average linkage over the patches; a join that would pass the same angle twice is refused"
    t = time.time()
    m = len(P.n)
    Z, Y, X = [s // CELL + 1 for s in P.shape]
    E, pos, nor, sd = P.edge, P.pos, P.nor, P.side
    d = pos[E[:, 1]] - pos[E[:, 0]]
    nn = (nor[E[:, 0]] + nor[E[:, 1]]) / 2
    step = abs((d * nn).sum(1))
    al = np.clip((nor[E[:, 0]] * nor[E[:, 1]]).sum(1), 0, 1)
    l1 = np.clip(P.border / CELL, 0.1, 1.5)
    s1 = np.where(step < 2, l1 * al, l1 * (al * np.exp(-((step / 3) ** 2)) * (1 + neg) - neg))
    parts = [(E[:, 0], E[:, 1], s1, l1)]
    q = (pos // CELL).astype("i4")
    if steps:
        cid = (q[:, 0].astype(np.int64) * Y + q[:, 1]) * X + q[:, 2]
        ids = np.argsort(cid, kind="stable")
        at = np.r_[0, np.cumsum(np.bincount(cid, minlength=Z * Y * X))]
        E2, st = side_by_side(at, ids, q[:, 0], q[:, 1], q[:, 2], Z, Y, X, pos, nor, sd, lat, m)
        u, u2 = E[:, 0] * m + E[:, 1], E2[:, 0].astype(np.int64) * m + E2[:, 1]
        fr = u[np.minimum(np.searchsorted(u, u2), len(u) - 1)] != u2
        s2 = -neg * np.clip((st[fr] - 2) / 4, 0, 1)
        g = s2 < 0
        parts.append((E2[fr, 0][g], E2[fr, 1][g], s2[g], -s2[g] / neg))
    ei, ej, es, el = [np.concatenate(c).astype(k) for c, k in zip(zip(*parts), ("i4", "i4", "f4", "f4"))]
    J = SimpleNamespace(face=np.empty(m, "i4"), turn=np.empty(m, "i4"))
    if log:
        print(f"  {time.time() - t:.0f}s {len(ei)} links", flush=True)
    R, C = ctypes.c_double, ctypes.c_int64
    J.refused = merger()(
        C(m),
        C(len(ei)),
        *map(ptr, (ei, ej, es, el, pos, nor, P.ang, q[:, 0].copy())),
        R(thr),
        R(8.0),
        R(tol),
        R(slack),
        R(frac),
        1,
        C(NT),
        C(Z),
        ptr(J.face),
        ptr(J.turn),
        int(strict),
    )
    tot = np.bincount(J.face, P.n, m)
    k = np.flatnonzero(tot >= small)
    new = np.full(m, -1, "i4")
    new[k] = np.arange(len(k))
    J.face = new[J.face]
    J.nface = len(k)
    if log:
        print(f"  {time.time() - t:.0f}s {J.nface} faces", flush=True)
    return J


def second(P, J, pad=PAD, reach=0, beyond=0, want=1, size=None, ahead=2, each=lambda r: r):
    "every tile again, in order, now that the faces are known; each is done to every result where it was made"

    def one(c):
        w = work(P, *c, pad)
        if not w:
            return None
        a, (cy, cx) = w
        return each(got(
            tiler().label(
                *map(ptr, a),
                ctypes.c_int64(len(P.key)),
                ptr(P.key),
                ptr(J.face),
                ptr(J.turn),
                ptr(P.ang),
                ptr(cy),
                ptr(cx),
                P.set["neck"] + 2,
                reach,
                beyond,
                want,
            )
        ))

    with ThreadPoolExecutor(P.threads) as pool:
        todo = tiles(P.shape, size or P.size)
        run = [pool.submit(one, c) for c in todo[: P.threads + ahead]]
        rest = iter(todo[P.threads + ahead :])
        while run:
            r = run.pop(0).result()
            c = next(rest, None)
            if c is not None:
                run.append(pool.submit(one, c))
            if r is not None:
                yield r


def finished(P, J, each=lambda f: f, far=lambda done, of: None):
    "places again, from tiles that were held, which this lets go of. Facets come without c and the key of their patch"

    def one(h):
        _, (cy, cx), held = h
        r = got(tiler().finish(ctypes.c_void_p(held), ctypes.c_int64(len(P.key)), *map(ptr, (P.key, J.face, J.turn, P.ang, cy, cx)), P.set["neck"] + 2))[2]
        tiler().drop(ctypes.c_void_p(held))
        return each(r) if len(r) else None

    todo, P.held = sorted(P.held, key=lambda h: h[0][0].tolist()), []
    with ThreadPoolExecutor(P.threads) as pool:
        for done, r in enumerate(pool.map(one, todo), 1):
            far(done, len(todo))
            if r is not None:
                yield r


def places(P, J, each=lambda f: f):
    "tile by tile, in box voxels: every facet lying on a face, with its face, turn along the face, and the key of its patch"
    return (r for r in second(P, J, each=lambda r: each(r[2]) if len(r[2]) else None) if r is not None)


def facing(P, J, reach=48, beyond=0, size=(256, 384, 384)):
    """which patches look at each other, by a ray from every facet along its own normal. One row per pair, kind and turn: a, b (rows of the patch table), n rays,
    kind 0 clear air to b, 1 back through the papyrus to the sheet's other side; with beyond=96, rays that first meet something on no face go on that far to the next face: 2 outward, 3 inward,
    turn: what the two faces' own counts differ by there, and means over the rays: far (length), inside (length in papyrus), grey (summed grey above air in there), narrow and wide (air gaps crossed, under and over 2 voxels)"""
    k = np.concatenate([r[4] for r in second(P, J, -(-(max(reach, beyond) + 32) // 8) * 8, reach, beyond, 0, size)])
    f = lambda q: np.searchsorted(P.key, k[q])
    return SimpleNamespace(
        a=f("a"), b=f("b"), n=k["n"], kind=k["kind"].astype("i1"), turn=k["turn"], **{q: k[q] / k["n"] for q in ("far", "inside", "grey", "narrow", "wide")}
    )
