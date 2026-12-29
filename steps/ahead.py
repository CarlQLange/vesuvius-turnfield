"""The blocks of the count by cells joined while the scan is still being read, from the bottom of the scroll upwards.

    python ahead.py PIPELINE OUT --name NAME [--pace 1] [--jobs 4] [--threads 8]

sweep.py starts it, and says in OUT/cells-NAME/reached.json below which height every window is in. It leaves graph.npz in OUT/counting-NAME, the very one cells.py would have made, and cells.py solves it.
It used to solve each slab as well, for the first solve to start from. On all of PHerc. 1667 that fell far behind the reading, 150 s a slab against 40, so it doesn't.
If anything goes wrong here nothing is left behind, and cells.py does it all itself."""
import argparse
import json
import os
import shutil
import sys
import time
from collections import deque
from concurrent.futures import ProcessPoolExecutor
from functools import partial
from multiprocessing import get_context
from pathlib import Path

import numpy as np

WAIT, GIVE_UP = 0.5, 1200  # seconds


class Coming:
    """The sweep's windows, brought together by height once every one of a height is in."""

    def __init__(self, tiles, reached, into):
        self.tiles, self.reached, self.into, self.known, self.heights, self.made = tiles, reached, into, {}, {}, {}
        self.corners, self.side = [], None

    def look(self):
        """Below which height all is in, and whether that's everything."""
        try:
            told = json.loads(self.reached.read_text())
            old = time.time() - self.reached.stat().st_mtime
        except (OSError, ValueError):
            return -1, False
        for f in sorted(self.tiles.glob("*.npz")):
            if f.name not in self.known:
                with np.load(f) as d:
                    corner = d["corner"]
                    self.side = d["grey"].shape[-1]
                self.known[f.name] = f
                self.corners.append(corner)
                for z in np.unique(corner[:, 0]):
                    self.heights.setdefault(int(z), []).append(f)
        if told.get("stop") or not told["all"] and old > GIVE_UP:
            raise SystemExit("the reading has stopped, so this stops too")
        return told["below"], told["all"]

    def upto(self, height):
        """Waits until all windows that begin below a height are in. Gives {z: file} for them, or for all there are if the scroll ends lower."""
        while True:
            below, everything = self.look()
            if below >= height or everything:
                break
            time.sleep(WAIT)
        for z in sorted(self.heights):
            if z < height and z not in self.made:
                self.made[z] = self.layer(z)
        return dict(self.made), everything and not any(z >= height for z in self.heights)

    def layer(self, z):
        got = {}
        for f in sorted(self.heights[z]):
            with np.load(f) as d:
                on = d["corner"][:, 0] == z
                for k in d.files:
                    got.setdefault(k, []).append(d[k][on])
        got = {k: np.concatenate(v) for k, v in got.items()}
        got["corner"] = got["corner"][:, 1:]
        path = self.into / f"{z:05d}.npz"
        np.savez(path, z=z, **got)
        return path


def one_slab(side, pace, spec, files, planes, a, level):
    """count.one_slab from the layers it needs. files: {z: path}. planes: how many the scroll is known to have."""
    from turnfield import count
    from turnfield.roll import Roll

    count.N, count.SIDE = side, side * 8
    if os.environ.get("T2_PRICES") == "hand":
        import worth

        worth.by_hand(count)
    roll = Roll.of(spec)
    readings = object.__new__(count.Readings)
    readings.roll, readings.winding, readings.lo, readings.held = roll, roll.winding, np.array(roll.lo), {}
    readings.files = {(z - roll.lo[0]) // 8: f for z, f in sorted(files.items())}
    readings.shape = (planes, *((np.array(roll.hi) - readings.lo)[1:] // 8))
    readings.pace = {}
    for k, f in readings.files.items():
        with np.load(f) as d:
            readings.pace[k] = np.full(len(d["repeats"]), pace, "f4")
    count.READINGS = ("ahead", None), readings
    return count.one_slab(None, "ahead", None, a, level)


def slabs(coming, spec, pace, jobs):
    """count.join's slabs from the bottom up, each as soon as its windows are in."""
    from turnfield import count

    while not coming.heights or min(coming.heights) >= coming.look()[0]:
        if coming.look()[1] and not coming.heights:
            raise SystemExit("no windows at all")
        time.sleep(WAIT)
    first = min(coming.heights)
    spec, side = dict(spec, lo=[first, *spec["lo"][1:]]), coming.side
    work = partial(one_slab, side, pace, spec)

    def given(a):
        """What slab a needs, or None if the scroll ends below it."""
        files, over = coming.upto(first + (a + count.SLAB + 1) * 8)
        planes = (max(files) - first) // 8 + side
        if a >= planes:
            return None
        near = {z: f for z, f in files.items() if (z - first) // 8 + side > a}
        return near, planes if over else max(planes, a + count.SLAB + 1), a

    level, waiting, a, over = None, deque(), 0, False
    with ProcessPoolExecutor(jobs, mp_context=get_context("spawn")) as pool:
        made = pool.submit(work, *given(0), None).result()
        level = made[-1]
        while made is not None:
            yield a, made
            made = None
            while not over and (not waiting or len(waiting) < jobs and ready(coming, first + (waiting[-1][0] + 2 * count.SLAB + 1) * 8)):
                after = (waiting[-1][0] if waiting else a) + count.SLAB
                told = given(after)
                if told is None:
                    over = True
                else:
                    waiting.append((after, pool.submit(work, *told, level)))
            if waiting:
                a, job = waiting.popleft()
                made = job.result()


def ready(coming, height):
    below, everything = coming.look()
    return below >= height or everything


def made_ahead(coming, spec, pace, jobs, say):
    """The whole scroll's graph."""
    from turnfield import count

    pieces, bases, links, total, below, begun = [], [], [], 0, None, time.time()
    for a, (piece, base, bottom, top, votes, (p, q, k, cost), _) in slabs(coming, spec, pace, jobs):
        fresh = [((p + total).astype("i4"), (q + total).astype("i4"), k.astype("i4"), cost)]
        piece[piece >= 0] += total
        if below is not None:
            last_piece, last_whole, up = below
            on = (last_piece >= 0) & (piece[0] >= 0)
            p, q, k, cost = count.between(last_piece[on], piece[0][on], (last_whole - bottom)[on], up[:, :, on])
            fresh.append((p.astype("i4"), q.astype("i4"), k.astype("i4"), cost))
        below = piece[-1], top, votes
        total = max(total, int(piece.max()) + 1)
        pieces.append(piece.astype("i4")), bases.append(base)
        links += fresh
        say(f"joined up to plane {a + len(piece)}, {total:,} pieces, {time.time() - begun:.0f} s")
    links = [np.concatenate(v, -1) for v in zip(*links)]
    # Cut to the box round the windows there turned out to be, as cells.py has it.
    corners, was = np.concatenate(coming.corners), np.array([min(coming.heights), *spec["lo"][1:]])
    lo, hi = corners.min(0), corners.max(0) + coming.side * 8
    cut = tuple(slice(s, e) for s, e in zip((lo - was) // 8, (hi - was) // 8))[1:]
    piece, base = (np.concatenate([v[(slice(None), *cut)] for v in some]) for some in (pieces, bases))
    return count.Graph(piece, base.astype("f4"), *links, lo, float(np.median(links[3])))


def main():
    ask = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ask.add_argument("pipeline", type=lambda p: Path(p).resolve()), ask.add_argument("out", type=lambda p: Path(p).resolve())
    ask.add_argument("--name", required=True), ask.add_argument("--pace", type=float, default=1.0)
    ask.add_argument("--jobs", type=int, default=4), ask.add_argument("--threads", type=int, default=8)
    args = ask.parse_args()
    for name in ("OMP_NUM_THREADS", "NUMBA_NUM_THREADS"):
        os.environ[name] = str(min(args.threads, os.cpu_count() or 1))
    sys.path[:0] = [str(Path(__file__).resolve().parent), str(args.pipeline), str(args.pipeline / "parts")]
    from airs import quietly

    quietly()
    say = lambda line: print(f"{time.strftime('%H:%M:%S')}   {line}", flush=True)
    out, from_, kept = args.out, args.out / f"cells-{args.name}", args.out / f"counting-{args.name}"
    box = json.loads((out / "box.json").read_text())
    (start, many), size = box["TILES"], np.array([192, 384, 384])
    step = 8  # windows begin on cells
    lo = np.maximum((np.array(start) - 1) * size, 0) // step * step
    hi = (np.array(start) + many + 1) * size
    spec, into = dict(box["roll"], lo=lo.tolist(), hi=hi.tolist()), from_ / "ahead"
    shutil.rmtree(into, ignore_errors=True)
    into.mkdir(parents=True)
    kept.mkdir(parents=True, exist_ok=True)
    try:
        graph = made_ahead(Coming(from_ / "tiles", from_ / "reached.json", into), spec, args.pace, args.jobs, say)
        graph.save(kept / "part-ahead.npz")
        (kept / "pace.json").write_text(json.dumps(args.pace))
        (kept / "part-ahead.npz").replace(kept / "graph.npz")
        say("the blocks are joined")
    finally:
        shutil.rmtree(into, ignore_errors=True)


if __name__ == "__main__":
    main()
