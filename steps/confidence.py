"""How far to trust each point of the drawn pages, from 0 to 1: how likely the page is to be on its own sheet there.

    python confidence.py PIPELINE OUT [--name count] [--roll ROLL] [--jobs 4]

OUT is a finished run. It reads the pages (pages-NAME/clean and final), the count (field-NAME) and what the network said (cells-NAME), and changes none of them.
OUT/pages-NAME/confidence gets a folder a lap, on that lap's own grid: confidence.tif, -1 off the page, and filled.tif, 1 where no papyrus was followed and the page was filled in.

What tells is whether the lap's points lie on its page, whether more of them lie a sheet's thickness away (two sheets under one number), whether another lap's points lie on it,
how far the finished count departs from what the network said there, and how much the network doubted itself.

It was learnt on hand-traced papyrus of PHerc. 139. On PHerc. 1667, which it didn't learn from, it leaned cautious: places it gave .85 were right about nine times in ten.
It says nothing about the lap's number. A turn lost all the way round doesn't show in it."""
import argparse
import json
import os
import shutil
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from functools import partial
from multiprocessing import get_context
from pathlib import Path

import numpy as np

ON, BESIDE = 4.0, (5.5, 14.0)  # voxels across the sheet: on it, and where a second sheet under the same number would lie
ASIDE = 7.0  # voxels along the sheet from a place to the points it answers for
CLOSE, WIDE = 3.0, 15.0  # places over which points are counted, .2 and 1.2 mm
FOLLOWED = 0.15  # the share of places round one with points on them, under which it counts as filled in
SURE, UNSURE = -4.76, -1.89  # the least and most the network doubts a step across the sheets, as a logarithm
WEIGHTS = Path(__file__).with_name("confidence.json")
HALF = (slice(None, None, 2),) * 2


def heard(cells, field, lo, cell, to):
    """What the network said, on the count's lattice and kept in one file: how far the count departs from it, in turns, and its doubt, 0 to 1. Averages over the windows that saw a cell; nan where none did."""
    turns = np.load(field, mmap_mode="r")
    both = np.lib.format.open_memmap(to, "w+", "f2", (*turns.shape, 2))
    both[:] = np.nan
    waiting, first = np.zeros((0, *turns.shape[1:], 3), "f4"), 0  # layers that later windows can still add to

    def done(many):
        nonlocal waiting, first
        total = waiting[:many]
        with np.errstate(invalid="ignore", divide="ignore"):
            both[first : first + many] = np.where(total[..., 2:] > 0, total[..., :2] / total[..., 2:], np.nan)
        waiting, first = waiting[many:], first + many

    for file in sorted(cells.glob("[0-9]*.npz")):
        with np.load(file) as f:
            corner, said, doubt = f["corner"], f["turn"], f["doubt"]
        low, side = (int(file.stem) - lo[0]) // cell, said.shape[-1]
        while first < low:
            if len(waiting):
                done(min(low - first, len(waiting)))
            else:
                first = low
        high = min(low + side, len(turns)) - low
        waiting = np.concatenate([waiting, np.zeros((max(high - len(waiting), 0), *turns.shape[1:], 3), "f4")])
        layers = np.array(turns[low : low + high])
        for (y, x), turn, unsure in zip((corner - lo[1:]) // cell, said, doubt):
            there = slice(y, y + side), slice(x, x + side)
            counted = layers[(slice(None), *there)]
            here = tuple(slice(0, n) for n in counted.shape)
            off = counted - turn[here]
            on = np.isfinite(off)
            if on.sum() < 100:
                continue
            off = np.abs(off - np.median(off[on]))
            unsure = np.clip((unsure[1][here].astype("f4") - SURE) / (UNSURE - SURE), 0, 1)
            waiting[(slice(0, high), *there)] += np.where(on[..., None], np.stack([np.minimum(off, 2), unsure, np.ones_like(off)], -1), 0)
    done(len(waiting))
    both.flush()


def tallies(xyz, turn, places, normal, lap_turn):
    """For each place, how many of the lap's own points lie on the sheet and beside it, and how many of other laps lie on it."""
    from scipy.spatial import cKDTree

    far, i = cKDTree(places).query(xyz, distance_upper_bound=16)
    found = np.isfinite(far)
    found[found] = np.isfinite(lap_turn[i[found]])
    i, far, away = i[found], far[found], xyz[found] - places[i[found]]
    depth = np.abs((away * normal[i]).sum(1))
    near = far**2 - depth**2 < ASIDE**2
    own = np.abs(turn[found] - lap_turn[i]) < 0.5
    count = lambda which: np.bincount(i[which & near], minlength=len(places))
    return count(own & (depth < ON)), count(own & (depth > BESIDE[0]) & (depth < BESIDE[1])), count(~own & (depth < ON))


def signs(scroll, pages, lap, said, lo, cell):
    """What the confidence is made from, 0 to 1, at every other place of a lap; which of those places are on the page; and which were bridged."""
    from scipy.ndimage import gaussian_filter
    from turnfield.laps import points, tifxyz
    from turnfield.laps.mend import normals
    from turnfield.laps.scroll import folder

    where = folder(pages / "final", lap)
    sheet, more = tifxyz.read(where, scroll), np.load(where / "more.npz")
    use = np.isfinite(sheet[..., 0])
    normal = normals(np.where(use[..., None], np.nan_to_num(sheet), 0), use)[HALF]
    sheet, filled, turn, on = sheet[HALF], more["filled"][HALF], more["turn"][HALF], use[HALF]
    places = sheet[on]
    xyz, turns = points.between(pages / "clean", lap - 1.6, lap + 2.6)
    near = ((xyz > places.min(0) - 16) & (xyz < places.max(0) + 16)).all(1)
    counts = np.zeros((3, *on.shape))
    counts[:, on] = tallies(xyz[near][::2], turns[near][::2], places, normal[on], turn[on])
    blur, some = lambda q, spread: gaussian_filter(q.astype(float), spread), 2e-3
    spread_on = {s: blur(on, s) for s in (CLOSE, WIDE)}
    share = lambda q, spread: blur(q & on, spread) / np.maximum(spread_on[spread], 1e-3)
    out = dict(held=share(counts[0] > 0, CLOSE), whole=1 - share(filled, WIDE), cover=spread_on[WIDE])
    for spread, tail in ((CLOSE, ""), (WIDE, "_wide")):
        own, beside, other = (blur(c, spread) for c in counts)
        out["double" + tail], out["other" + tail] = beside / (own + beside + some), other / (own + other + some)
    at = np.floor((scroll.mirror(places)[:, ::-1] - np.array(lo)) / cell).astype(int)
    inside = ((at >= 0) & (at < said.shape[:3])).all(1)
    told = np.full((len(places), 2), np.nan)
    told[inside] = said[tuple(at[inside].T)]
    known = np.isfinite(told[:, 0])
    usual = np.median(told[known], 0) if known.any() else np.zeros(2)
    grid, weight = np.zeros((*on.shape, 2)), np.zeros(on.shape)
    grid[on], weight[on] = np.where(known[:, None], np.nan_to_num(told), 0), known
    for k, name in enumerate(("apart", "doubt")):
        for spread, tail in ((CLOSE, ""), (WIDE, "_wide")):
            out[name + tail] = (blur(grid[..., k], spread) + some * usual[k]) / (blur(weight, spread) + some)
    return out, on, filled


def chance(found, weights):
    """How likely a place is to be on the sheet its lap should be on."""
    x = weights["start"] + sum(weight * np.sqrt(np.clip(found[name], 0, 1)) for name, weight in weights["signs"].items())
    return 1 / (1 + np.exp(-x))


def rated(scroll, pages, said, lo, cell, weights, out, lap):
    import tifffile
    from turnfield.laps import tifxyz
    from turnfield.laps.scroll import folder

    found, on, filled = signs(scroll, pages, lap, np.load(said, mmap_mode="r"), lo, cell)
    use = tifxyz.images(folder(pages / "final", lap))[..., 2] > 0
    whole = lambda q: np.repeat(np.repeat(q, 2, 0), 2, 1)[: use.shape[0], : use.shape[1]]
    sure, bare = np.where(use, whole(chance(found, weights)), -1).astype("f4"), use & whole(filled | (found["held"] < FOLLOWED))
    to = folder(out, lap)
    to.mkdir(parents=True, exist_ok=True)
    tifffile.imwrite(to / "confidence.tif", sure, compression="zlib")
    tifffile.imwrite(to / "filled.tif", bare.astype("u1"), compression="zlib")
    share = lambda q: round(float(q[use].mean()), 3) if use.any() else 0.0
    return dict(lap=lap, confidence=share(sure), filled=share(bare), places=int(use.sum()))


def about(args):
    """The scroll as drawing knows it, and where everything is."""
    sys.path[:0] = [str(args.pipeline), str(args.pipeline / "parts")]
    from turnfield.laps.scroll import Scroll
    from turnfield.roll import Roll

    spec = json.loads((args.roll or args.out / "roll.json").read_text())
    scroll = Scroll(Roll.of(spec), spec["scan"].split("/")[0], spec["voxel_um"], spec["air_below"])
    told = json.loads((args.out / f"field-{args.name}.json").read_text())
    return scroll, args.out / f"pages-{args.name}", args.out / f"field-{args.name}.npy", told["lo"], told["cell"]


def main():
    ask = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ask.add_argument("pipeline", type=lambda p: Path(p).resolve()), ask.add_argument("out", type=lambda p: Path(p).resolve())
    ask.add_argument("--name", default="count"), ask.add_argument("--roll", type=Path, help="OUT/roll.json if left out"), ask.add_argument("--jobs", type=int, default=4)
    args = ask.parse_args()
    for name in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMBA_NUM_THREADS"):
        os.environ[name] = "1"  # several laps at once, a core each
    scroll, pages, field, lo, cell = about(args)
    begun, said = time.time(), pages / "heard.npy"
    shutil.rmtree(pages / "confidence", ignore_errors=True)  # pages may have been drawn again since
    heard(args.out / f"cells-{args.name}", field, lo, cell, said)
    print(f"{time.time() - begun:6.1f} s  what the network said, beside the count", flush=True)
    laps = sorted((int(path.parent.name[1:]) for path in (pages / "final").glob("w*/meta.json")), key=abs, reverse=True)  # the longest first
    work = partial(rated, scroll, pages, said, lo, cell, json.loads(WEIGHTS.read_text()), pages / "confidence")
    with ProcessPoolExecutor(args.jobs, mp_context=get_context("spawn")) as pool:
        done = sorted(pool.map(work, laps), key=lambda one: one["lap"])
    said.unlink()  # big, and quickly made again
    total = max(sum(one["places"] for one in done), 1)
    whole = {name: round(sum(one[name] * one["places"] for one in done) / total, 3) for name in ("confidence", "filled")}
    (pages / "confidence" / "confidence.json").write_text(json.dumps(dict(whole=whole, laps=done), indent=1))
    print(f"{time.time() - begun:6.1f} s  {len(done)} laps rated: {whole['confidence']:.2f} on average, {whole['filled']:.0%} filled in", flush=True)


if __name__ == "__main__":
    main()
