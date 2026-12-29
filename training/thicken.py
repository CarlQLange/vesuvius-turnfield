"""Gives lessons points on the side of each sheet that the tracing leaves out. A tracing runs along one face, so a thick sheet's other face has no
answer, and a network taught by traced points alone never hears that the two faces are one sheet.

    python thicken.py out/lessons out/sides --workers 6

A place in papyrus gets the lap it's joined to with no air between, if air parts it from the next nearest lap. That's the method of relabel.py. A small file of points comes out for each lesson, and the lessons stay as they are. Finished ones are skipped, and so are
lessons kept for judging."""

import argparse
import os
import time
import zlib
from concurrent.futures import ProcessPoolExecutor, as_completed
from dataclasses import replace
from pathlib import Path

import numpy as np
import torch
from scipy.ndimage import gaussian_filter, map_coordinates
from scipy.spatial import cKDTree

HALF = {"PHerc0139_0": 85, "PHerc0139_1": 65, "PHerc0139_2": 72, "PHerc0172_0": 148, "PHerc1667_0": 75, "PHercParis4_0": 78}  # grey between air and papyrus


def joined_to(block, at, lap, half, rng, tries=20000, far=12, most=40):
    """Places in papyrus that no tracing passes, and their laps. All places z, y, x."""
    soft = gaussian_filter(block.astype("f4"), 0.8)
    X = rng.uniform(4, block.shape[0] - 5, (tries, 3)).astype("f4")
    X = X[map_coordinates(soft, X.T, order=1) > half]
    laps = np.unique(lap)
    if len(laps) < 2 or not len(X):
        return X[:0], lap[:0]
    D, J = np.full((len(laps), len(X)), np.inf), np.zeros((len(laps), len(X)), int)
    for r, k in enumerate(laps):
        mine = np.flatnonzero(lap == k)
        D[r], j = cKDTree(at[mine]).query(X, distance_upper_bound=most)
        J[r] = mine[np.minimum(j, len(mine) - 1)]
    first, second = np.argsort(D, 0)[:2]
    every = np.arange(len(X))
    near, next_ = D[first, every], D[second, every]
    ok = (near < far) & (near > 2) & np.isfinite(next_)

    def air(which, d):
        """Voxels of air on the straight line to that lap, but for its last voxel and a half: a tracing runs along the sheet's face."""
        end = at[J[which, every]][ok]
        t = np.linspace(0, 1, 28)[None, :, None] * np.clip(1 - 1.5 / np.maximum(d[ok], 1.6), 0, 1)[:, None, None]
        line = X[ok][:, None] + (end - X[ok])[:, None] * t
        return (map_coordinates(soft, line.reshape(-1, 3).T, order=1, mode="nearest").reshape(len(end), 28) < half).mean(1) * d[ok]

    good = (air(first, near) < 0.5) & (air(second, next_) > 2)
    return X[ok][good], laps[first[ok][good]]


def one(path, out):
    if (out / path.name).exists():
        return None
    with np.load(path) as f:
        if f["aside"]:
            return None
        d = {k: f[k] for k in ("blocks", "at", "block", "lap")}
    rng, half, more = np.random.default_rng(zlib.crc32(path.stem.encode())), HALF[path.stem.rsplit("_", 1)[0]], []
    for b in range(len(d["blocks"])):
        mine = d["block"] == b
        at, lap = joined_to(d["blocks"][b], d["at"][mine], d["lap"][mine], half, rng)
        more.append((at, np.full(len(at), b), lap))
    at, block, lap = (np.concatenate(x) for x in zip(*more))
    with open(part := out / (path.stem + ".part"), "wb") as f:
        np.savez(f, at=at.astype("f4"), block=block.astype("u1"), lap=lap.astype("i2"))
    os.replace(part, out / path.name)
    return len(at) / len(d["at"])


def fuller(lesson, *folders):
    """The lesson with its sheets' other sides, from the first folder that has them. A lesson's places are x, y, z once it's loaded.
    Laps come out doubled, and one more on the other sides, so that whoever needs the traced side alone can tell: see parted."""
    traced = replace(lesson, lap=lesson.lap * 2)
    found = next((p for f in folders if f and (p := f / f"{lesson.name}.npz").exists()), None)
    if found is None:
        return traced
    with np.load(found) as d:
        more = dict(at=torch.from_numpy(d["at"]).flip(-1), block=torch.from_numpy(d["block"]).long(), lap=torch.from_numpy(d["lap"]).long() * 2 + 1)
    return replace(traced, **{k: torch.cat([getattr(traced, k), v]) for k, v in more.items()})


def taught(lesson, folder):
    """A lesson with a teacher's own answers for pairs of places, if the folder has them, or None. In a file: at (n, 3) z, y, x, block (n,), pairs (m, 2)
    rows of at, apart (m,) turns from the first to the second, trust (m,) the chance that's right, tie (m,) and face (n, 2) as faces.answered takes them.
    The places come back with their row as their lap."""
    if not folder or not (found := folder / f"{lesson.name}.npz").exists():
        return None
    with np.load(found) as d:
        at, block = torch.from_numpy(d["at"].astype("f4")).flip(-1), torch.from_numpy(d["block"].astype("i8"))
        answers = [torch.from_numpy(d[k].astype(t)) for k, t in (("pairs", "i8"), ("apart", "f4"), ("trust", "f4"), ("tie", "i8"), ("face", "i8"))]
    return replace(lesson, at=at, block=block, lap=torch.arange(len(at))), answers


def parted(points):
    """From a view of a fuller lesson: every point with its lap, and the traced ones alone."""
    return [(at, lap // 2) for at, lap in points], [(at[lap % 2 == 0], lap[lap % 2 == 0] // 2) for at, lap in points]


def main():
    ask = argparse.ArgumentParser()
    ask.add_argument("lessons", type=Path)
    ask.add_argument("out", type=Path)
    ask.add_argument("--workers", type=int, default=6)
    ask = ask.parse_args()
    ask.out.mkdir(parents=True, exist_ok=True)
    files, begun, told, shares = sorted(ask.lessons.glob("PHerc0*.npz")), time.time(), 0, []
    with ProcessPoolExecutor(ask.workers) as pool:
        for i, f in enumerate(as_completed([pool.submit(one, p, ask.out) for p in files]), 1):
            shares += [s for s in [f.result()] if s is not None]
            if time.time() - told > 20 or i == len(files):
                told = time.time()
                print(f"{i}/{len(files)}, {(told - begun) / i * (len(files) - i) / 60:.0f} min left, {np.mean(shares or [0]):.2f} more points for each traced one", flush=True)
    (ask.out / "DONE").touch()


if __name__ == "__main__":
    main()
