"""The count by cells: 1.0's way of counting from this network's reading. Every 8-voxel cell of papyrus gets a turn, and each patch takes the turn of the cell it lies in.

    python cells.py PIPELINE OUT --name NAME --readings FOLDER --air AIRGAPS [--pace FILE or NUMBER] [--jobs 8] [--memory GB]

FOLDER is readings by layer, ZZZZZ.npz, of blocks of any size: whole.py --cells writes them as it sweeps the scan (OUT/cells-NAME), and 1.0's own fit too.
OUT/patches and sizes.json must be there. Gives OUT/turns/NAME (whole.npy, joined.npy: what pages.py takes) and OUT/field-NAME.npz (the turn of every cell).
The processor only. It carries on after a stop: each of its steps is kept in OUT/counting-NAME.

The pace, what the network's turns are multiplied by, is never set by hand for a scroll:
- a network with a part that reads the sheets' spacing has it in its turns already: 1
- otherwise its own lap map, if that's clear, block by block as 1.0 does
- otherwise HELD_OUT, the pace that suits traced papyrus of PHerc. 343P, 139 and 172
--pace takes its place: a number, a json file with z and pace, `held` for the held-out one, or `map` for the lap map's own."""
import argparse
import json
import os
import shutil
import sys
import time
from functools import cached_property, partial
from pathlib import Path

import numpy as np

CELL, HELD_OUT = 8, 1.16
SHEET_WEIGHT = 10  # a followed face's hold on a piece, for each place of it there: 1.0's own


def by_layer(out, name):
    """The sweep's windows, tile by tile, brought together by height as 1.0's reader leaves them."""
    from concurrent.futures import ThreadPoolExecutor

    parts, into = out / f"cells-{name}" / "tiles", out / f"cells-{name}"
    if (into / "gathered.json").exists():
        return into
    rows = {}
    for f in sorted(parts.glob("*.npz")):
        with np.load(f) as d:
            for z in np.unique(d["corner"][:, 0]):
                rows.setdefault(int(z), []).append(f)
    if not rows:
        raise SystemExit(f"STOPPED: no windows in {parts}")

    def layer(z):
        got = {}
        for f in rows[z]:
            with np.load(f) as d:
                on = d["corner"][:, 0] == z
                for k in d.files:
                    got.setdefault(k, []).append(d[k][on])
        got = {k: np.concatenate(v) for k, v in got.items()}
        got["corner"] = got["corner"][:, 1:]
        half = into / f"part-{z}"
        with open(half, "wb") as f:
            np.savez(f, z=z, **got)
        half.replace(into / f"{z:05d}.npz")
        return len(got["corner"])

    with ThreadPoolExecutor(6) as pool:
        many = sum(pool.map(layer, rows))
    (into / "gathered.json").write_text(json.dumps(dict(layers=len(rows), windows=many)))
    shutil.rmtree(parts, ignore_errors=True)
    return into


def shapes(folder):
    """The heights read, the box round every block, and how many cells a block has a side."""
    files = {int(f.stem): f for f in sorted(folder.glob("[0-9]*.npz"))}
    corners = []
    for f in files.values():
        with np.load(f) as d:
            corners.append(d["corner"])
            side = d["grey"].shape[-1] if len(corners) == 1 else side
    corners = np.concatenate(corners)
    lo = [min(files), *corners.min(0).tolist()]
    if any((z - lo[0]) % CELL for z in files) or ((corners - lo[1:]) % CELL).any():
        raise SystemExit(f"STOPPED: the blocks in {folder} don't lie on one lattice of {CELL} voxels")
    return lo, [max(files) + side * CELL, *(corners.max(0) + side * CELL).tolist()], side


def slab(side, z, pace, *args):
    """count.one_slab for blocks of `side` cells, each height at its pace. In a process of its own or not."""
    from turnfield import count

    count.N, count.SIDE = side, side * CELL
    if os.environ.get("T2_PRICES") == "hand":
        import worth

        worth.by_hand(count)
    if z is not None:
        speed = cached_property(lambda readings: {k: np.full(len(np.load(f)["repeats"]), np.interp(int(f.stem) + side * CELL // 2, z, pace), "f4") for k, f in readings.files.items()})
        speed.__set_name__(count.Readings, "pace")
        count.Readings.pace = speed
    return getattr(count, "usual_slab", count.one_slab)(*args)


def named(turns, least=1000):
    """The count with its middle lap called 0, and None if it's so already. Cells whose laps don't run on from the rest belong to specks nothing joined: their turn means nothing, so they lose it."""
    on = np.isfinite(turns)
    lap = np.rint(turns[on]).astype("i8")
    first, many = lap.min(), np.bincount(lap - lap.min())
    low = high = int(many.argmax())
    while low and many[low - 1] >= least:
        low -= 1
    while high + 1 < len(many) and many[high + 1] >= least:
        high += 1
    loose = (lap < first + low) | (lap > first + high)
    middle = int(np.median(lap[~loose]))
    if not middle and not loose.any():
        return None
    print(f"laps {first + low} to {first + high} are now {first + low - middle} to {first + high - middle}; {loose.sum():,} of {len(lap):,} cells were loose specks", flush=True)
    out = np.array(turns)
    out[on] = np.where(loose, np.nan, turns[on] - middle)
    return out


def pace_of(asked, folder, spaced):
    """Heights and paces, or None for the lap map's own block by block. And how it was come by."""
    if asked == "held":
        return ([0], [HELD_OUT]), f"{HELD_OUT}, from traced papyrus of 343P, 139 and 172, found with an earlier network"
    if asked == "map":
        return None, "the network's own lap map, as asked"
    if asked and Path(asked).is_file():
        told = json.loads(Path(asked).read_text())
        return (told["z"], told["pace"]), f"by height, from {asked}"
    if asked:
        return ([0], [float(asked)]), f"{float(asked):.3f}, as asked"
    if spaced:
        return ([0], [1.0]), "the network's own reading of the spacing"
    total = 0
    for f in folder.glob("[0-9]*.npz"):
        with np.load(f) as d:
            total = total + (d["repeats"] / np.maximum(d["repeats"].mean(1, keepdims=True), 1e-12)).sum(0)
    clear = float(total.max() / total[[0, -1]].mean())
    if clear > 2:
        return None, f"the network's own lap map, which stands out {clear:.1f} times"
    return ([0], [HELD_OUT]), f"{HELD_OUT}, from traced papyrus of 343P, 139 and 172: this network reads no spacing, and its lap map is faint ({clear:.1f})"


def main():
    ask = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ask.add_argument("pipeline", type=lambda p: Path(p).resolve()), ask.add_argument("out", type=lambda p: Path(p).resolve())
    ask.add_argument("--name", required=True), ask.add_argument("--readings", type=lambda p: Path(p).resolve()), ask.add_argument("--air", type=lambda p: Path(p).resolve())
    ask.add_argument("--air-coming", action="store_true", help="--air is being made by faces.py now, so wait for its done.json")
    ask.add_argument("--pace"), ask.add_argument("--spaced", action="store_true", help="the network reads the sheets' spacing itself")
    ask.add_argument("--jobs", type=int, default=max(1, min(8, (os.cpu_count() or 4) // 2)))
    ask.add_argument("--hand-prices", action="store_true", help="what steps cost is set by the lap map's strength, not learnt")
    ask.add_argument("--keep-graph", action="store_true")
    args = ask.parse_args()
    if args.hand_prices:
        os.environ["T2_PRICES"] = "hand"
    os.environ.setdefault("OMP_NUM_THREADS", str(os.cpu_count()))
    sys.path[:0] = [str(Path(__file__).resolve().parent), str(args.pipeline), str(args.pipeline / "parts")]
    from whole import Clock

    clock, out, begun = Clock(args.out), args.out, time.time()
    box = json.loads((out / "box.json").read_text())
    folder = args.readings or out / f"cells-{args.name}"
    if not args.readings or (folder / "tiles").is_dir():
        clock.step("cells: windows by height", 1)
        folder = by_layer(out, args.name)
        clock.one(), clock.end()
    folder = folder / "readings" if (folder / "readings").is_dir() else folder
    from turnfield import count
    from turnfield.climb import middles
    from turnfield.roll import Roll
    from turnfield.solver import solve_and_drop
    from turnfield.steady import answer, steady
    from segments.count import beside, sheet_links

    lo, hi, side = shapes(folder)
    roll = Roll.of(dict(box["roll"], lo=lo, hi=hi))
    pace, how = pace_of(args.pace, folder, args.spaced)
    print(f"cells: {len(list(folder.glob('[0-9]*.npz')))} layers of blocks, {side} cells a side\npace: {how}", flush=True)
    kept = out / f"counting-{args.name}"
    kept.mkdir(parents=True, exist_ok=True)
    say = lambda line, **_: print(f"{time.strftime('%H:%M:%S')}   {line}", flush=True)
    far = lambda what: lambda done, of: None

    def save(path, write):
        half = path.with_name(f"part-{path.name}")
        write(half)
        half.replace(path)

    def stored(path, array):
        def write(half):
            with open(half, "wb") as f:
                np.save(f, array)
        save(path, write)

    graph, first, final = kept / "graph.npz", kept / "first.npy", out / f"field-{args.name}.npy"
    count.usual_slab, count.one_slab = count.one_slab, partial(slab, side, *(pace or (None, None)))
    if not final.exists():
        if (kept / "pace.json").exists() and (not pace or list(pace[1]) != [json.loads((kept / "pace.json").read_text())]):
            print("the first count made beside the reading was at another pace, so it's made again", flush=True)
            for f in (kept / "pace.json", graph, first):
                f.unlink(missing_ok=True)
        if not graph.exists():
            clock.step("cells: joining the blocks", 1)
            made = count.join(roll, folder, say=say, jobs=args.jobs)
            save(graph, made.save)
            clock.one(), clock.end()
        if not first.exists():
            clock.step("cells: first count", 1)
            x = count.Graph.load(graph).solve(keep=kept / "solving-first.npz", say=say)
            stored(first, x)
            clock.one(), clock.end()
        x = np.load(first)
        if args.air and args.air_coming and not (args.air / "done.json").exists():
            clock.step("cells: waiting for the faces from the embeddings", 1)
            while not (args.air / "done.json").exists():
                if (args.air / "failed").exists():
                    raise SystemExit("STOPPED: the faces from the embeddings failed, see above")
                time.sleep(1)
            clock.one(), clock.end()
        clock.step("cells: count with the air gaps", 1)
        turns = steady(count.Graph.load(graph, only=("piece", "base")).turns(x))
        made = count.Graph.load(graph)
        if args.air:
            links, n = sheet_links(made, turns, [args.air], roll.winding)
            say(f"{len(links):,} ties to {n:,} faces beside air")
            if not n:
                raise SystemExit(f"STOPPED: no faces beside air in {args.air}")
            size, price = made.size, np.clip(np.rint(links[:, 3] * SHEET_WEIGHT * count.UNITS), 1, 999_999)
            start, at = beside(links, n, x, middles(made.piece))
            more = links[:, 0], links[:, 1] + size, -links[:, 2], price, price
            steps = made.handed_over(more)
            del links, more, price
            x = solve_and_drop(size + n, steps, start, kept / "solving.npz", say, at, near=True)[:size]
            turns = steady(count.Graph.load(graph, only=("piece", "base")).turns(x))
        stored(final, turns)
        (out / f"field-{args.name}.json").write_text(json.dumps(dict(lo=lo, cell=CELL, pace=how, readings=folder.name)))
        clock.one(), clock.end()
    turns = np.load(final)
    better = named(turns)
    if better is not None:
        turns = better
        stored(final, turns)
    clock.step("cells: a turn for every patch, tiles", 1)
    sizes = {k: n for k, n in sorted(json.loads((out / "sizes.json").read_text()).items()) if n}
    whole = []
    for name, n in sizes.items():
        with np.load(out / "patches" / name) as d:
            at, angle = d["at"], d["angle"]
        inside = ((at >= lo) & (at < np.array(lo) + np.array(turns.shape) * CELL)).all(1)
        said = np.full(n, np.nan)
        said[inside] = answer(turns, np.array(lo), at[inside].astype(float))
        whole.append(said - roll.winding * angle)
    whole = np.concatenate(whole)
    joined = np.isfinite(whole)
    middle = float(np.angle(np.exp(2j * np.pi * whole[joined]).mean()) / 2 / np.pi)  # where in its lap papyrus mostly lies: laps are cut half a turn from there
    print(f"the middle of the sheets is at {middle:.2f} of a lap", flush=True)
    whole -= middle
    into = out / "turns" / args.name
    into.mkdir(parents=True, exist_ok=True)
    stored(into / "whole.npy", np.rint(np.where(joined, whole, 0)).astype("i4"))
    stored(into / "joined.npy", joined)
    (into / "field.json").write_text(json.dumps(dict(field=final.name, lo=[int(v) for v in lo], middle=middle)))  # so that every point can have a lap of its own
    clock.one(), clock.end()
    if not args.keep_graph:
        shutil.rmtree(kept, ignore_errors=True)
    print(f"{joined.mean():.1%} of patches have a turn; counted by cells in {time.time() - begun:.0f} s", flush=True)


if __name__ == "__main__":
    main()
