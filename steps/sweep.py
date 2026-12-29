"""One sweep over the scan, in place of three: papyrus is found and cut into patches, linked, and read by the network, each as soon as what it needs is there.

whole.py calls `sweep`. The card has two jobs, finding papyrus (card.py) and the network, and all else goes to the processors beside it.
Every tile's patches, links and windows are files, as they are without it, so it carries on after a stop."""
import json
import os
import subprocess
import sys
import threading
import time
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from queue import Queue
from types import SimpleNamespace

import numpy as np

AHEAD, WINDOWS_AHEAD = 40, 24  # tiles whose scan, points or windows may be in memory at once
WAYS, TRY = ((4, True), (4, False), (2, True)), 16  # windows the network may read at once and whether by flat sums, and how many are read each way before the quickest is kept
EDGE = np.array([32, 4, 4])  # a tile is cut down to its papyrus in steps of these, so that cells stay where they were


def key(tile):
    return tuple(int(v) for v in tile)


def beside(tile, there, low, high):
    """Which of `there` lie within these steps of a tile."""
    return [u for step in np.ndindex(*[high - low + 1] * 3) if (u := tuple(t + s + low for t, s in zip(tile, step))) in there]


def fetched(scan, tile, past, floor):
    """The scan of a tile and some way past it, down to where it's more than nothing. None if there's no papyrus."""
    import loop

    lo = np.array(tile) * loop.SIDE
    if (lo >= scan.shape).any():
        return None
    corner, end = np.maximum(lo - past, 0), np.minimum(lo + loop.SIDE + past, scan.shape)
    box = scan.box(corner, end)
    if not (box > floor).any():
        return None
    a, b = [], []
    for axis, step in enumerate(EDGE):
        some = np.flatnonzero(box.any(axis=tuple(k for k in range(3) if k != axis)))
        a.append(max(some[0] - 24, 0) // step * step), b.append(min(-(-(some[-1] + 25) // step) * step, box.shape[axis]))
    return box[tuple(map(slice, a, b))].copy(), corner + a


def patched(out, tile, found, corner, shape):
    """The patches of a tile from the points the card found."""
    import whole

    whole.paths()
    import loop
    from patches import cut

    spec, roll, _ = whole.about()
    lo = np.array(tile) * loop.SIDE
    if found is None:
        found = [np.zeros((0, 7), "f4")] * 3
    made = cut(SimpleNamespace(shape=shape), corner, roll, lo, lo + loop.SIDE, spec["air"], spec["papyrus"], more=True, found=found)
    loop.saved(out / "patches" / loop.named(tile), **made)
    return len(made["at"])


def looked(out, tile, near):
    """What a tile's points see of the patches round them, by the tile each pair belongs to."""
    import whole

    whole.paths()
    import loop
    from links import seen

    def read(u):
        with np.load(out / "patches" / loop.named(u)) as f:
            return u, f["place"], f["out"][f["of"]], f["of"].astype("i8") + loop.number(u)

    rows = seen(tile, loop.SIDE, [read(u) for u in near])
    owner = rows[:, 0] >> 20
    return {int(o): rows[owner == o] for o in np.unique(owner)}


def linked(out, tile, rows):
    import whole

    whole.paths()
    import loop
    from links import merged

    loop.saved(out / "links" / loop.named(tile), **merged(rows))


class Sweep:
    """Who waits for whom. A job starts once its count of unfinished things is nought."""

    def __init__(self):
        self.waits, self.then, self.done, self.going, self.ready = {}, defaultdict(list), set(), 0, Queue()

    def add(self, name, needs, start, after=None):
        """start() gives a future. after(result) is run here when it's finished."""
        needs = [n for n in needs if n not in self.done]
        self.waits[name] = [len(needs), start, after]
        for n in needs:
            self.then[n].append(name)
        if not needs:
            self.begin(name)

    def begin(self, name):
        self.going += 1
        self.waits[name][1]().add_done_callback(lambda job: self.ready.put((name, job)))

    def finished(self, name, result=None):
        after = self.waits.pop(name)[2]
        if after:
            after(result)
        self.done.add(name)
        for other in self.then.pop(name, []):
            self.waits[other][0] -= 1
            if not self.waits[other][0]:
                self.begin(other)

    def run(self):
        while self.going:
            name, job = self.ready.get()
            self.going -= 1
            self.finished(name, job.result())
        if self.waits:
            raise SystemExit(f"STOPPED: {len(self.waits)} jobs never got what they wait for, such as {next(iter(self.waits))}")


def pace_known(source, asked):
    """The pace of the count by cells, if it's known before everything is read. None if it's by height, or comes from the lap map."""
    import torch

    if asked:
        try:
            return float(asked)
        except (TypeError, ValueError):
            return None
    return 1.0 if any(k.removeprefix("net.") == "spacing.0.weight" for k in torch.load(source, map_location="cpu", weights_only=True)) else None


class Ways:
    """Which way of reading is quickest on this card, found while the windows are being read: how many at once, and whether by flat sums (swift.flat). The first time of each isn't counted, as the card is then trying its ways of doing it."""

    def __init__(self, ways):
        self.ways, self.best = list(ways), None
        self.took, self.seen = defaultdict(lambda: [0, 0.0]), set()

    def now(self):
        if self.best is None:
            untried = [w for w in self.ways if self.took[w][0] < TRY]
            if untried:
                return untried[0]
            self.best = min(self.ways, key=self.each)
            print(f"windows are read {self.best[0]} at a time from here{', by flat sums' if self.best[1] else ''}: {self}", flush=True)
        return self.best

    def each(self, way):
        return self.took[way][1] / max(1, self.took[way][0])

    def add(self, way, seconds):
        if way in self.seen:
            self.took[way][0] += way[0]
            self.took[way][1] += seconds
        self.seen.add(way)

    def too_many(self, n):
        self.ways, self.best = [w for w in self.ways if w[0] < n] or [(1, True)], None

    def __str__(self):
        return ", ".join(f"{n} at once{' flat' if flat else ''} {self.each((n, flat)) * 1000:.0f} ms each ({many})" for (n, flat), (many, _) in sorted(self.took.items()) if many)


class Ahead:
    """The blocks of the count by cells joined, in a process of its own beside the reading: see ahead.py. If it fails, cells.py does its work afterwards."""

    def __init__(self, out, name, owners, tall, pace):
        self.told, self.left, self.tall, self.job = out / f"cells-{name}" / "reached.json", Counter(o[0] for o in owners), tall, None
        self.told.parent.mkdir(parents=True, exist_ok=True)
        self.tell(below=-1, all=False)
        threads = str(max(1, min(8, (os.cpu_count() or 1) // 2)))
        line = [sys.executable, "-u", Path(__file__).resolve().parent / "ahead.py", os.environ["T2_PIPE"], out, "--name", name, "--pace", pace, "--threads", threads]
        self.job = subprocess.Popen(list(map(str, line)), env=os.environ | dict(OMP_NUM_THREADS=threads, NUMBA_NUM_THREADS=threads))

    def tell(self, **what):
        """Windows won't replace a file while it's being read, so it's tried again."""
        half = self.told.with_suffix(".part")
        half.write_text(json.dumps(what))
        for _ in range(100):
            try:
                return half.replace(self.told)
            except PermissionError:
                time.sleep(0.05)

    def done(self, owner):
        self.left[owner[0]] -= 1
        if not self.left[owner[0]]:
            del self.left[owner[0]]
            if self.left:
                self.tell(below=int(min(self.left) * self.tall), all=False)

    def finish(self):
        self.tell(below=1 << 40, all=True)
        if self.job.wait():
            print("counting beside the reading failed, see above. It's done after the reading instead", flush=True)


def sweep(out, name, every, source, scale, workers, pool, clock, cutter="card", numbers=False, cells=False, pace=None, edges=None):
    """Patches, links and the network's windows for every tile. The links are judged once it's all read. cutter: "card", or "processor" for patches just as they were before.
    numbers: also keep every patch's embeddings, in numbers-NAME.
    cells: also keep every window on a lattice of 8 voxels, for cells.py.
    pace: what cells.py will be given. A plain number, or none where the network reads the spacing itself, lets the count begin beside the reading."""
    import loop
    import torch
    import whole
    import reader
    import windows
    from patches import PAST

    device = "cuda" if torch.cuda.is_available() else "cpu"
    torch.set_num_threads(2 if device == "cuda" else max(1, os.cpu_count() // 2))
    spec, _, scan = whole.about()
    floor = round(spec["air"] + (spec["papyrus"] - spec["air"]) / 3)
    path = lambda folder, t: out / folder / loop.named(np.array(t))
    has = lambda folder, t: path(folder, t).exists()
    seen = f"windows-{name}"
    every = [key(t) for t in every]
    sizes_file, begun, busy = out / "sizes.json", time.time(), defaultdict(float)
    sizes = json.loads(sizes_file.read_text()) if sizes_file.exists() else {}
    cut_by = out / "cut-by.json"
    if cut_by.exists() and json.loads(cut_by.read_text()) != cutter:
        raise SystemExit(f"STOPPED: the patches in {out} were cut on the {json.loads(cut_by.read_text())}, and the two kinds can't be mixed. Use another OUT, or --cutter")
    if not cut_by.exists() and any(has("patches", t) for t in every) and cutter == "card":
        raise SystemExit(f"STOPPED: the patches in {out} were cut on the processor, and the two kinds can't be mixed. Use another OUT, or --cutter processor")
    out.mkdir(parents=True, exist_ok=True)
    cut_by.write_text(json.dumps(cutter))

    fetching, cutting, reading, writing = (ThreadPoolExecutor(n) for n in (4, 1, 1, 4))
    card = threading.Lock()  # the two jobs on the card take turns
    kept = {}

    def timed(what, work, *given):
        start = time.time()
        answer = work(*given)
        busy[what] += time.time() - start
        return answer

    def on_card(what, work, *given):
        with card:
            return timed(what, work, *given)

    def found(box):
        if "card" not in kept:
            from card import Card

            kept["card"] = Card("cuda:0" if device == "cuda" else "cpu")
        return kept["card"].layers(box, spec["air"], spec["papyrus"])

    def cut(waiting, tile):
        got = waiting.result()
        if got is None:
            return None, np.zeros(3, "i8"), (1, 1, 1)
        box, corner = got
        return on_card("finding papyrus", found, box), corner, box.shape

    room = threading.Semaphore(AHEAD)

    def bring(tile):
        room.acquire()
        return timed("loading scan (4 at once)", fetched, scan, tile, PAST, floor)

    ways = Ways(WAYS if device == "cuda" else [(1, True)])
    slots = reader.Slots(reader.most(scale))
    last = [time.time()]

    def read(got, tile):
        rows, slot = got
        if "net" not in kept:
            kept["net"] = reader.Reader(source, device, cells, edges)
        else:
            busy["the network waiting for windows"] += time.time() - last[0]
        answers = []
        blocks = slots.blocks(slot, len(rows), rows[0][0])
        while len(answers) < len(rows):
            i, before, undecided = len(answers), busy["network"], ways.best is None
            lot, flat = ways.now()
            kept["net"].way(flat)
            if undecided and ways.best:
                kept["net"].cleared()
            try:
                answers += on_card("network", kept["net"], blocks[i : i + lot], rows[i : i + lot], numbers)
            except torch.OutOfMemoryError:
                if lot == 1:
                    raise
                ways.too_many(lot)
                print(f"the card's memory is short, so no more than {ways.ways[0][0]} windows are read at once from here", flush=True)
                kept["net"].cleared()
            else:
                ways.add((len(answers) - i, flat), busy["network"] - before)
        busy["windows"] += len(rows)
        last[0] = time.time()
        return rows, answers

    todo = Sweep()
    owned = defaultdict(list)

    def cut_done(tile):
        def after(n):
            if cutter == "card":
                room.release()
            sizes[loop.named(tile)] = n
            if n:
                there.add(tile)
        return after

    fresh = [t for t in every if not has("patches", t)]
    for t in set(every) - set(fresh):
        if loop.named(t) not in sizes:
            with np.load(path("patches", t)) as f:
                sizes[loop.named(t)] = len(f["at"])
        todo.done.add(("patches", t))
    there = {t for t in every if sizes.get(loop.named(t))}
    if cutter == "card":
        for t in fresh:
            got = cutting.submit(cut, fetching.submit(bring, t), t)
            todo.add(("points", t), [], lambda got=got: got, lambda result, t=t: kept.update({t: result}))
            todo.add(("patches", t), [("points", t)], lambda t=t: pool.submit(patched, out, t, *kept.pop(t)), cut_done(t))
    else:
        for t in fresh:
            todo.add(("patches", t), [], lambda t=t: pool.submit(whole.patches, out, np.array(t)), cut_done(t))

    # Which tiles hold papyrus isn't known until they're cut, so each of these looks when its turn comes.
    nothing = ThreadPoolExecutor(1)
    inside = set(every)
    round_ = {t: beside(t, inside, -1, 1) for t in every}

    def look(t):
        near = [u for u in round_[t] if u in there]
        return pool.submit(looked, out, t, near) if t in there and any(not has("links", u) for u in near) else nothing.submit(dict)

    def share(rows):
        for o, r in rows.items():
            owned[o].append(r)

    def link(t):
        rows = owned.pop(loop.number(t) >> 20, [])
        return pool.submit(linked, out, t, rows) if t in there and not has("links", t) else nothing.submit(int)

    for t in every:
        todo.add(("looked", t), [("patches", u) for u in round_[t]], lambda t=t: look(t), share)
    for t in every:
        todo.add(("links", t), [("looked", u) for u in round_[t]], lambda t=t: link(t))
    owners = sorted({tuple(a - b for a, b in zip(t, back)) for t in every for back in np.ndindex(*(windows.behind(scale) + 1)) if all(a >= b for a, b in zip(t, back))})

    def ahead_of(t, tiles):
        return [u for back in np.ndindex(*(windows.behind(scale) + 1)) if (u := tuple(a + b for a, b in zip(t, back))) in tiles]

    def prepare(t):
        if has(seen, t) or not ahead_of(t, there):
            return nothing.submit(lambda: None)
        slot = slots.take()
        kept[("slot", t)] = slot
        return pool.submit(reader.seen_through, out, t, there_now(t), scale, slot)

    def there_now(t):
        return set(ahead_of(t, there))

    def through(t):
        rows = kept.pop(("rows", t))
        if not rows:
            return nothing.submit(lambda: rows if rows is None else ([], []))
        return reading.submit(read, (rows, kept[("slot", t)]), t)

    def has_read(t):
        def after(answers):
            if ("slot", t) in kept:
                slots.free.append(kept.pop(("slot", t)))
            kept[("answers", t)] = answers
        return after

    def write(t):
        answers = kept.pop(("answers", t))
        return nothing.submit(int) if answers is None else writing.submit(reader.keep, out, name, np.array(t), *answers)

    pace = pace_known(source, pace) if cells and os.environ.get("T2_AHEAD", "1") != "0" else None
    begun_already = any((out / f).exists() for f in (f"counting-{name}/graph.npz", f"cells-{name}/gathered.json", f"field-{name}.npy"))
    ahead = Ahead(out, name, owners, loop.SIDE[0], pace) if pace and not begun_already else None

    marks = None
    if edges:
        if scale != 1:
            raise SystemExit("STOPPED: edges are marked at the scan's own size only")
        from edges import Told

        marks = Told(out / f"edges-{name}", owners, any((out / seen).glob("*.npz")))

    def one_more(t):
        clock.one()
        if marks:
            marks.done(t)
        if ahead:
            ahead.done(t)

    clock.step("one sweep: patches, links and the network, tiles", len(owners))
    for i, t in enumerate(owners):
        before = [("read", owners[i - WINDOWS_AHEAD])] if i >= WINDOWS_AHEAD else []
        todo.add(("rows", t), [*before, *(("patches", u) for u in ahead_of(t, inside))], lambda t=t: prepare(t), lambda rows, t=t: kept.update({("rows", t): rows}))
        todo.add(("read", t), [("rows", t)], lambda t=t: through(t), has_read(t))
        todo.add(("windows", t), [("read", t)], lambda t=t: write(t), lambda _, t=t: one_more(t))
    try:
        todo.run()
    except BaseException:
        if ahead:
            ahead.tell(below=-1, all=False, stop=True)
        raise
    finally:
        sizes_file.write_text(json.dumps(sizes))
        for some in (fetching, cutting, reading, writing, nothing):
            some.shutdown(wait=False, cancel_futures=True)
        slots.close()
    clock.end()
    print(f"{sum(sizes.values()):,} patches in {len(there)} tiles, {int(busy.pop('windows', 0)):,} windows read", flush=True)
    print("of those seconds:", ", ".join(f"{what} {seconds:.0f}" for what, seconds in busy.items()), f"of {time.time() - begun:.0f}", flush=True)
    if "net" in kept:
        print("in the network's:", ", ".join(f"{what} {seconds:.0f}" for what, seconds in kept["net"].told.items()), flush=True)
        print("inside the network itself:", ", ".join(f"{what} {seconds:.1f}" for what, seconds in kept["net"].parts.items()), flush=True)
        print(f"windows at once: {ways}", flush=True)
        if device == "cuda":
            print(f"times torch ran short and gave memory back first: {torch.cuda.memory_stats()['num_alloc_retries']}", flush=True)
            print(f"most of the card's memory held by torch: {torch.cuda.max_memory_reserved() / 1e9:.1f} GB, free now {torch.cuda.mem_get_info()[0] / 1e9:.1f} GB", flush=True)
    if ahead:
        clock.step("cells: the rest of the joining", 1)
        ahead.finish()
        clock.one(), clock.end()
    return [np.array(t) for t in every if t in there]
