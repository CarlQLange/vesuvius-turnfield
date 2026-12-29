"""Turnfield 2.0 from the raw scan to a lap for every patch of papyrus. pages.py draws the laps from there.

    python whole.py PIPELINE JUDGE OUT [--roll ROLL.json] [--tiles Z Y X NZ NY NX] [--name 2.0] [--weights FILE] [--workers N]

JUDGE is the folder of the network that judges links, with its weights. Without --tiles it does all of the roll.
Nothing of turnfield 1.0's network is in it. Kill it whenever you like: the same line carries on, a tile at a time.

1 patches: papyrus as points, and the points as small patches. 2 links: pairs of patches beside or facing each other.
3 judging: what each patch and link looks like, the small network's 128 numbers for every patch, and how many laps each link crosses.
4 counting: firmly tied patches become groups, and the solver gives every group its turn."""
import argparse
import json
import os
import shutil
import sys
import threading
import time
from collections import deque
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor
from functools import partial
from pathlib import Path

HERE = Path(__file__).resolve().parent
ASK = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
PAST, ROUND = 40, 48  # voxels read past a tile when cutting it, and of neighbouring patches the network sees round one
WIDE, FAR = 1.5, 54  # the network's habits are counted for every so many voxels off the sheet, and in how many steps


class Clock:
    """Says how far a step is, and keeps what each took."""

    def __init__(self, out):
        self.file, self.begun = out / "times.json", time.time()
        self.took = json.loads(self.file.read_text()) if self.file.exists() else {}

    def step(self, name, of):
        self.name, self.of, self.done, self.start, self.told = name, of, 0, time.time(), 0
        print(f"{time.strftime('%H:%M:%S')} {name}: {of} to do", flush=True)
        return self

    def one(self, more=1):
        self.done += more
        if time.time() - self.told > 15 or self.done == self.of:
            self.told = time.time()
            took = self.told - self.start
            print(f"{time.strftime('%H:%M:%S')}   {self.name}: {self.done} of {self.of}, {took:.0f} s, about {took / self.done * (self.of - self.done):.0f} s left", flush=True)

    def end(self):
        took = time.time() - self.start
        self.took[self.name] = round(self.took.get(self.name, 0) + took, 1)
        self.file.write_text(json.dumps(self.took, indent=1))
        print(f"{time.strftime('%H:%M:%S')} {self.name}: {took:.0f} s", flush=True)


def only(roll):
    """The heights a run may read: the roll's own. The scan is never read past them, not even for a margin."""
    spec = json.loads(Path(roll).read_text())
    return f"{spec['scan'].rstrip('/').split('/')[-1]},{spec['lo'][0]},{spec['hi'][0]}"


def set_up(pipeline, judge, roll, tiles, keep):
    """Paths and the environment, for this process and those it starts."""
    os.environ.update(T2_PIPE=str(pipeline), T2_JUDGE=str(judge), T2_ROLL=str(roll), TILES=json.dumps(tiles), TURNFIELD_ONLY=only(roll), TURNFIELD_KEEP=str(keep), PIPE=str(pipeline), JOB=str(judge), T2=str(HERE), OMP_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1", MKL_NUM_THREADS="1", NUMBA_NUM_THREADS="1")
    paths()


def paths():
    where = [str(HERE), os.environ["T2_JUDGE"], os.environ["T2_PIPE"], os.path.join(os.environ["T2_PIPE"], "parts")]
    sys.path[:] = [*where, *(p for p in sys.path if p not in where)]


def about():
    from turnfield.roll import Roll
    from turnfield.scan import Scan

    spec = json.loads(Path(os.environ["T2_ROLL"]).read_text())
    roll = Roll.of(spec)
    return spec, roll, Scan(roll.scan, workers=8)


def patches(out, tile):
    paths()
    import loop
    from patches import cut

    spec, roll, scan = about()
    lo = tile * loop.SIDE
    if (lo >= scan.shape).any():
        return 0
    corner, end = loop.np.maximum(lo - PAST, 0), loop.np.minimum(lo + loop.SIDE + PAST, scan.shape)
    box = scan.box(corner, end)
    made = cut(box, corner, roll, lo, lo + loop.SIDE, spec["air"], spec["papyrus"], more=True)
    loop.saved(out / "patches" / loop.named(tile), **made)
    return len(made["at"])


def round_(tile, there):
    """The tile and those round it that hold any papyrus."""
    return [u for u in there if (abs(u - tile) <= 1).all()]


def region(out, tile, near):
    """The patches of a tile and those just past its edge, by their numbers."""
    import loop
    import numpy as np

    lo, rows = tile * loop.SIDE, []
    for u in near:
        with np.load(out / "patches" / loop.named(u)) as d:
            at = d["at"]
        rows.append(loop.number(u) + np.flatnonzero(((at >= lo - ROUND) & (at < lo + loop.SIDE + ROUND)).all(1)))
    return rows


def described(out, tile, near):
    """What the network reads of a tile's patches and links, less the learned numbers."""
    paths()
    import cut as shapes
    import loop
    import numpy as np

    to = out / "described" / loop.named(tile)
    if to.exists():
        return
    spec, roll, scan = about()
    lo = tile * loop.SIDE
    low, high = lo - ROUND, lo + loop.SIDE + ROUND
    P, C, layer, name, links, n = [], [], [], [], [], 0
    for u, rows in zip(near, region(out, tile, near)):
        with np.load(out / "patches" / loop.named(u)) as d:
            here = np.zeros(len(d["at"]), bool)
            here[rows - loop.number(u)] = True
            of = np.where(here, np.cumsum(here) - 1 + n, -1)[d["of"]]
            on = of >= 0
            P.append(np.c_[d["place"][on][:, ::-1], d["own"][on]].astype("f4")), C.append(of[on]), layer.append(d["layer"][here])
        name.append(rows)
        n += len(rows)
        with np.load(out / "links" / loop.named(u)) as l:
            links.append([l[k] for k in ("a", "b", "kind", "many")])
    P, C, layer, name = map(np.concatenate, (P, C, layer, name))
    A, B, K, W = (np.concatenate(v) for v in zip(*links))
    a, b = (np.minimum(np.searchsorted(name, v), n - 1) for v in (A, B))
    on = (name[a] == A) & (name[b] == B)
    a, b, A, B, K, W = (v[on] for v in (a, b, A, B, K, W))
    corner, end = np.maximum(low - PAST, 0), np.minimum(high + PAST, scan.shape)
    P[:, :3] -= corner[::-1]
    air = spec["air"]
    _, _, g = shapes.described(scan.box(corner, end), P, C, n, layer, (a, b, K, W), air, round(air + (spec["papyrus"] - air) / 3))
    loop.saved(to, **{k: v.astype("f2") if v.dtype == np.float32 and k != "xyz" else v for k, v in g.items()}, corner=corner, names=name, turned=g["edges"][:, 0] != a, mine=(A >> 20) == (loop.number(tile) >> 20), a=A, b=B)


def gathered(out, tile, near, learned):
    """All the network reads of a tile: its own numbers, and, if it takes them, the learned ones of the tiles round it."""
    import loop
    import numpy as np

    with np.load(out / "described" / loop.named(tile)) as f:
        d = {k: f[k] for k in f.files if k not in ("corner", "xyz", "normal")}
    names, n = d.pop("names"), len(d["node"])
    if not learned:
        return d
    numbers, keys, turns = np.full((n, 128), np.nan, "f4"), [], []
    for u in near:
        with np.load(out / "learned" / loop.named(u)) as l:
            here = np.flatnonzero((names >> 20) == (loop.number(u) >> 20))
            numbers[here] = l["numbers"][names[here] - loop.number(u)]
            a, b = (np.minimum(np.searchsorted(names, l[k]), n - 1) for k in ("a", "b"))
            on = (names[a] == l["a"]) & (names[b] == l["b"])
            keys.append(a[on] * n + b[on]), turns.append(l["turn"][on].astype("f8"))
    key, which = np.unique(np.concatenate(keys), return_inverse=True)
    mean = np.bincount(which, np.concatenate(turns)) / np.maximum(np.bincount(which), 1)
    back = d["turned"]
    a, b = np.searchsorted(names, d["a"]), np.searchsorted(names, d["b"])
    found = np.minimum(np.searchsorted(key, a * n + b), max(len(key) - 1, 0))
    turn = np.where(key[found] == a * n + b, mean[found], np.nan) if len(key) else np.full(len(a), np.nan)
    return d | dict(learned=numbers, turn=(turn * np.where(back, -1, 1)).astype("f4"))


def judged(out, name, tile, d, p):
    """How many laps each of the tile's links crosses, as chances."""
    import loop
    import numpy as np

    mine, back = d["mine"], d["turned"]
    p = p[mine]
    say, back = np.c_[np.zeros(len(p)), p[:, :4], p[:, 4]], back[mine]  # past two laps counts as can't tell. Links were turned outward: turn those answers back
    q = p[back]
    say[back] = np.c_[q[:, 3], q[:, 2], q[:, 1], q[:, 0], np.zeros(len(q)), q[:, 4]]
    loop.saved(out / f"judged-{name}" / loop.named(tile), a=d["a"][mine], b=d["b"][mine], say=np.rint(say * 255).astype("u1"))


def links_of(out, name, tile, near):
    """The patches of a tile and those round it, and its judged links as rows of them."""
    import loop
    import numpy as np

    at, off, angle, names = [], [], [], []
    for u in near:
        with np.load(out / "patches" / loop.named(u)) as d:
            at.append(d["at"]), off.append(d["out"]), angle.append(d["angle"]), names.append(loop.number(u) + np.arange(len(d["at"])))
    at, off, angle, names = map(np.concatenate, (at, off, angle, names))
    with np.load(out / f"judged-{name}" / loop.named(tile)) as l:
        a, b, say = np.searchsorted(names, l["a"]), np.searchsorted(names, l["b"]), l["say"]
    return at, off, angle, names, a, b, say


def outward(at, off, a, b, say):
    """Each link's answers with b outside a, the step off the sheet they belong to (-1 for along the sheet), and whether b was outside already."""
    import numpy as np

    far = ((at[b] - at[a]) * off[a]).sum(1) / 127
    p = np.maximum(say.astype("f8"), 0.5)
    p = np.where((far > 0)[:, None], p[:, :5], p[:, 4::-1])
    return p / p.sum(1, keepdims=True), np.where(abs(far) > 2.5, np.minimum(abs(far) / WIDE, FAR - 1), -1).astype(int), far > 0


def habits(out, name, tile, near):
    """What the network says in this tile, summed by how far b lies off a's sheet, and over how many links."""
    paths()
    import numpy as np

    at, off, _, _, a, b, say = links_of(out, name, tile, near)
    p, step, _ = outward(at, off, a, b, say)
    on = step >= 0
    return np.stack([np.bincount(step[on], p[on, k], FAR) for k in range(5)], 1), np.bincount(step[on], minlength=FAR)


def seen(at, off, a, b, say, habit):
    """The answers with the network's habit at that distance divided out: a link that saw nothing then says nothing."""
    import numpy as np

    p, step, forward = outward(at, off, a, b, say)
    on = step >= 0
    p = p[on] / habit[step[on]]
    p *= (255 - say[on, 5].astype("f8"))[:, None] / p.sum(1, keepdims=True)
    say = say.copy()
    say[on, :5] = np.rint(np.where(forward[on][:, None], p, p[:, ::-1]))
    return say


def embedded(out, name, tile, names):
    """The embeddings of some patches, from --numbers' files. Each file holds the patches of the windows that begin in one tile, so a tile's may lie in those before it."""
    import loop
    import numpy as np
    from reader import numbers_of

    got = None
    for back in np.ndindex(4, 4, 4):
        file = out / f"numbers-{name}" / loop.named(np.array(tile) + 1 - np.array(back))
        if not file.exists():
            continue
        patch, numbers = numbers_of(file)
        row = np.minimum(np.searchsorted(names, patch), len(names) - 1)
        on = names[row] == patch
        got = np.full((len(names), numbers.shape[1]), np.nan, "f4") if got is None else got
        got[row[on]] = numbers[on]
    if got is None:
        raise SystemExit(f"STOPPED: no embeddings for tile {tile}. The reading needs --numbers")
    return got


def grouped(out, name, tile, near, across, most, habit, judged, reach, prices=None):
    """The tile's firmly tied patches as groups, the links between its groups, and those that leave the tile."""
    paths()
    import loop
    import numpy as np
    from smaller import smaller

    spec, roll, _ = about()
    first = loop.number(tile)
    at, off, angle, names, a, b, say = links_of(out, judged, tile, near)
    if habit is not None:
        say = seen(at, off, a, b, say, habit)
    if reach:
        on = abs(((at[b] - at[a]) * off[a]).sum(1)) / 127 <= reach
        a, b, say = a[on], b[on], say[on]
    d = dict(at=at, out=off, angle=angle)
    with np.load(out / f"judged-{judged}" / loop.named(tile)) as l:
        step = l["step"] if "step" in l.files else None
    if prices:
        import prices as learnt

        p, q, k, up, down = learnt.priced(learnt.load(prices), embedded(out, judged, tile, names), at, off / 127, a, b, angle, roll.winding)
    elif step is None:
        p, q, k, up, down = loop.priced(d, (a, b, say), roll.winding, across)
    else:
        p, q, k, up, down = loop.stepped(d, a, b, step[on] if reach else step, roll.winding, across)
    p, q = names[p], names[q]
    n = int(((names >> 20) == (first >> 20)).sum())
    inside = ((p >> 20) == (first >> 20)) & ((q >> 20) == (first >> 20))
    group, beyond, links = smaller(n, p[inside] - first, q[inside] - first, k[inside], up[inside], down[inside], most, 1500 if step is None and not prices else 900)
    middle = at[(names >> 20) == (first >> 20)][np.unique(group, return_index=True)[1]] if n else np.zeros((0, 3), "f4")
    leaving = {f"far_{key}": v[~inside] for key, v in zip("pqkud", (p, q, k, up, down))}
    loop.small(out / f"groups-{name}" / loop.named(tile), group=group.astype("i4"), beyond=beyond.astype("i4"), at=middle, **{key: v.astype("i4") for key, v in zip("pqkud", links)}, **leaving)


def began(args, reach):
    """The first count's name, when a second follows from it."""
    name = f"{args.name}-{reach:g}" if reach else args.name
    return f"{name}-first" if args.levels else name


def group_all(out, name, judged, there, args, reach, habit, pool, clock):
    import loop

    left = [t for t in there if not (out / f"groups-{name}" / loop.named(t)).exists()]
    if left:
        clock.step(f"counting {name}: grouping, tiles", len(left))
        for done in [pool.submit(grouped, out, name, t, round_(t, there), args.across, args.most, habit, judged, reach, args.prices and args.prices.resolve()) for t in left]:
            done.result()
            clock.one()
        clock.end()


def judge_all(out, name, there, args, pool, clock):
    """Tiles are described by many processes, then embedded and judged here on the card. What the network read is deleted as soon as nobody needs it."""
    import loop
    import numpy as np
    import torch
    from learned import MARGIN, Numbers

    done = lambda folder, t: (out / folder / loop.named(t)).exists()
    key = lambda t: tuple(int(v) for v in t)
    near = {key(t): round_(t, there) for t in there}
    left = [t for t in there if not done(f"judged-{name}", t)]
    kept = torch.load(args.weights, weights_only=False, map_location="cpu")
    learned = kept.get("learned", False)  # whether it takes the embeddings
    wanted = {key(u) for t in left for u in near[key(t)]} if learned else set()
    reading = [t for t in there if key(t) in wanted and not done("learned", t)] if learned else left
    device = "cuda" if torch.cuda.is_available() else "cpu"
    torch.set_num_threads(max(1, args.workers // 2) if device == "cpu" else 4)
    read = Numbers(str(args.judge / "numbers.pt"), device) if learned else None
    import net
    import train

    network = net.Patches(*kept["shape"][:2], d=kept.get("d", 64))
    network.load_state_dict(kept["model"])
    network.eval().to(device)
    scale, hand = {k: v.to(device) for k, v in kept["scale"].items()}, kept.get("hand", "all")
    _, _, scan = about()

    def fetched(t):
        lo = t * loop.SIDE - MARGIN
        hi = lo + loop.SIDE + 2 * MARGIN
        a, b = np.maximum(lo, 0), np.minimum(hi, scan.shape)
        block = np.zeros(hi - lo, "u1")
        block[tuple(map(slice, a - lo, b - lo))] = scan.box(a, b)
        return block

    clock.step("describing, embedding and judging, tiles", len(left))
    waiting, coming, ahead = deque(), iter(reading), ThreadPoolExecutor(4)
    todo, going = {key(t): t for t in left}, deque()  # going: tiles whose numbers are being gathered, then those being written

    def ask():
        t = next(coming, None)
        if t is not None:
            waiting.append((t, pool.submit(described, out, t, near[key(t)]), ahead.submit(fetched, t) if learned else None))

    def network_says(d):
        with torch.no_grad():
            return network(train.graph(d, scale, device, hand=hand)).float().softmax(1).cpu().numpy()

    def finish(t, d, p):
        judged(out, name, t, d, p)
        (out / "described" / loop.named(t)).unlink()

    def start():
        """Tiles with everything round them embedded are gathered, a few at a time."""
        for k, t in todo.items():
            if len(going) >= 6 or (unread and k[0] > min(u[0] for u in unread) + 1):
                return
            if k not in started and k not in unread and not (learned and any(key(u) in unread for u in near[k])):
                started.add(k)
                if not done("described", t):
                    described(out, t, near[k])
                going.append((t, side.submit(gathered, out, t, near[k], learned)))

    def ready(all_of_it=False):
        start()
        while going and (all_of_it or len(going) >= 4 or going[0][1].done()):
            t, coming_in = going.popleft()
            d = coming_in.result()
            writing.append((t, side.submit(finish, t, d, network_says(d))))
            start()
        while writing and (all_of_it or writing[0][1].done() or len(writing) > 6):
            t, written = writing.popleft()
            written.result()
            del todo[key(t)]
            for u in near[key(t)]:
                if not any(key(v) in todo for v in near[key(u)]):
                    (out / "learned" / loop.named(u)).unlink(missing_ok=True)
            clock.one()

    side, started, writing = ThreadPoolExecutor(4), set(), deque()
    unread = {key(t) for t in reading}  # tiles not yet described, and embedded if that's wanted
    for _ in range(2 * args.workers):
        ask()
    while waiting:
        t, one, two = waiting.popleft()
        one.result()
        if learned:
            embedded(out, t, two.result(), read)
        unread.discard(key(t))
        ask()
        ready()
    ready(all_of_it=True)
    clock.end()


def count(out, name, there, clock, air=None):
    """Every group's turn from the solver, and from that a whole turn for every patch, in the order of the tiles."""
    import loop
    import numpy as np
    from smaller import together
    from turnfield.solver import groups, solve

    clock.step(f"counting {name}: putting tiles together", len(there))
    tiles = {}
    for t in there:
        with np.load(out / f"groups-{name}" / loop.named(t)) as f:
            tiles[loop.number(t) >> 20] = {k: f[k] for k in f.files}
        clock.one()
    first, n = {}, 0
    for k, v in tiles.items():
        first[k], n = n, n + len(v["at"])
    within = [np.concatenate([tiles[k][c] + (first[k] if c in "pq" else 0) for k in tiles]) for c in "pqkud"]
    far = [np.concatenate([tiles[k][f"far_{c}"] for k in tiles]) for c in "pqkud"]
    ends = []
    for side in far[:2]:
        g, more = np.empty(len(side), "i8"), np.empty(len(side), "i4")
        order = np.argsort(side >> 20, kind="stable")
        ks, starts = np.unique((side >> 20)[order], return_index=True)
        for k, i in zip(ks.tolist(), np.split(order, starts[1:])):
            row = side[i] & ((1 << 20) - 1)
            g[i], more[i] = tiles[k]["group"][row] + first[k], tiles[k]["beyond"][row]
        ends.append((g, more))
    (p, over_p), (q, over_q) = ends
    across = together(p, q, far[2] - over_q + over_p, far[3], far[4])
    links = [np.concatenate([a, b]).astype("i4") for a, b in zip(within, across)]
    at = np.concatenate([v["at"] for v in tiles.values()])
    parts = [(v["group"], v["beyond"]) for v in tiles.values()]
    if air:
        from air import links as ties

        ks = np.array(list(tiles))
        order, begin = np.argsort(ks), np.r_[0, np.cumsum([len(g) for g, _ in parts])]
        group, beyond = np.concatenate([g + first[k] for (g, _), k in zip(parts, tiles)]), np.concatenate([m for _, m in parts])

        def where(patch):
            row = begin[order[np.searchsorted(ks[order], patch >> 20)]] + (patch & ((1 << 20) - 1))
            return group[row], beyond[row]

        more, centre = ties(out, air, where, first, at, n)
        links = [np.concatenate([a, (np.clip(b, -999999, 999999) if c in "ud" else b).astype("i4")]) for a, b, c in zip(links, more, "pqkud")]
        assert (links[0] != links[1]).all() and links[1].max() < n + len(centre), "a tie points at the wrong piece"
        print(f"{len(more[0]):,} ties to {len(centre):,} pieces of sheet beside air", flush=True)
        at, n = np.concatenate([at, centre]), n + len(centre)
        del more, group, beyond
    del tiles, within, far, ends, across
    clock.end()
    print(f"{sum(len(g) for g, _ in parts):,} patches in {n:,} groups, {len(links[0]):,} steps between them", flush=True)
    clock.step(f"counting {name}: solving", 1)
    lone = groups(n, *links[:2])
    main = lone == np.bincount(lone).argmax()
    x = solve(n, *links, np.zeros(n, "i4"), say=lambda line: print("  ", line, flush=True), at=((at - at.min(0)) / loop.CELL).astype("i4"), near=True)
    clock.one()
    whole, joined = [], []
    for (g, more), start in zip(parts, first.values()):
        whole.append(x[g + start] + more), joined.append(main[g + start])
    loop.kept(out, name, np.concatenate(whole), np.concatenate(joined))
    clock.end()
    print(f"{np.concatenate(joined).mean():.1%} of patches hang together", flush=True)


def used(out, args):
    """Prints and keeps what a count is made from. Stops if the same name was begun from something else."""
    from windows import about as made_from, layers_wanted
    from turnfield.roll import Roll

    now, file = made_from(args.count_from, args.scale), out / f"used-{args.name}.json"
    print("counting from:", *(f"  {k}: {v}" for k, v in now.items()), sep="\n", flush=True)
    if now["kind"] == "1.0's readings":
        want = layers_wanted(Roll.of(json.loads(args.roll.read_text())), args.count_from.resolve())
        side, box = 192, json.loads((out / "box.json").read_text())["TILES"]
        want = [z for z in want if box[0][0] * side - 160 < z < (box[0][0] + box[1][0]) * side]
        missing = [z for z in want if not (args.count_from / f"{z:05d}.npz").exists()]
        print(f"  layers found: {len(want) - len(missing)} of {len(want)} expected", flush=True)
        if missing:
            raise SystemExit(f"STOPPED: 1.0's readings lack the layers at {missing[:5]}")
    same = {k: v for k, v in now.items() if k not in ("source", "trained")}
    if file.exists() and {k: v for k, v in json.loads(file.read_text()).items() if k in same} != json.loads(json.dumps(same)):
        raise SystemExit(f"STOPPED: {args.name} was begun from something else, see {file}. Use another --name")
    file.write_text(json.dumps(now, indent=1))


def air_ready(args, clock, spec, there):
    """The air gaps' files, once they're all there."""
    import loop
    from air import files, lacking

    if args.air_coming and not (args.air / "done.json").exists():
        clock.step("waiting for the air gaps", 1)
        while not (args.air / "done.json").exists():
            if (args.air / "failed").exists():
                raise SystemExit("STOPPED: the air gaps failed, see their log")
            time.sleep(1)
        clock.one()
        clock.end()
    slabs = files(args.air)
    print(f"air gaps: {args.air}, {len(slabs)} slabs from {slabs[0].stem if slabs else '-'} to {slabs[-1].stem if slabs else '-'}, {sum(f.stat().st_size for f in slabs) / 1e6:.0f} MB", flush=True)
    low, high = max(min(t[0] for t in there) * loop.SIDE[0], spec["lo"][0]), min((max(t[0] for t in there) + 1) * loop.SIDE[0], spec["hi"][0])
    if not slabs or (gone := lacking(args.air, low, high)):
        raise SystemExit(f"STOPPED: the air gaps lack slabs {gone if slabs else '(all of them)'}")
    return slabs


def pace_asked(args):
    """--pace, with `held` as the number pace.py found for these weights, or a fixed one if it hasn't been run."""
    if args.pace != "held":
        return args.pace
    kept = args.count_from.with_suffix(".pace.json")
    pace, found = (json.loads(kept.read_text())["pace"], kept.name) if kept.exists() else (1.16, "a fixed pace, as these weights have no pace of their own")
    print(f"pace: {pace}, from {found}: traced papyrus of 343P, 139 and 172", flush=True)
    return pace


def by_cells(args, clock, spec, there):
    """The count by cells, in a process of its own with every processor."""
    import subprocess

    import torch

    growing = None
    if args.learned_air:
        args.air = (args.out / "airgaps-learned").resolve()
        if not (args.air / "done.json").exists():
            growing = subprocess.Popen(list(map(str, [sys.executable, "-u", HERE / "faces.py", HERE.parent, args.out, args.name, args.learned_air, args.air, "--weights", args.count_from, "--workers", max(1, args.workers - 4)])))
    elif args.air:
        air_ready(args, clock, spec, there)
    spaced = any(k.removeprefix("net.") == "spacing.0.weight" for k in torch.load(args.count_from, map_location="cpu", weights_only=True))
    own = {k: v for k, v in os.environ.items() if k not in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMBA_NUM_THREADS")}
    pace = args.pace_from or pace_asked(args)
    line = [sys.executable, "-u", HERE / "cells.py", args.pipeline, args.out, "--name", args.name, "--jobs", max(1, min(args.workers, 12)), *(["--air", args.air] if args.air else []), *(["--air-coming"] if args.learned_air else []), *(["--pace", pace] if pace else []), *(["--spaced"] if spaced else [])]
    try:
        if subprocess.run(list(map(str, line)), env=own).returncode:
            raise SystemExit("STOPPED: the count by cells failed, see above")
    finally:
        if growing and growing.poll() is None:
            growing.terminate()


def main():
    ASK.add_argument("pipeline", type=Path)
    ASK.add_argument("judge", type=Path)
    ASK.add_argument("out", type=Path)
    ASK.add_argument("--roll", type=Path, help="the pipeline's rolls/PHerc1667.json if left out")
    ASK.add_argument("--tiles", type=int, nargs=6, help="the first tile, and how many each way")
    ASK.add_argument("--name", default="2.0")
    ASK.add_argument("--weights", type=Path)
    ASK.add_argument("--scan", type=Path, help="where the scan is kept, if it's here already")
    ASK.add_argument("--workers", type=int, default=max(1, (os.cpu_count() or 4) - 2))
    ASK.add_argument("--across", type=float, help="the weight of links between sheets beside those along one: .3 with --count-from (picked on PHerc. 139), or .1")
    ASK.add_argument("--most", type=int, default=30, help="patches in a group at most")
    ASK.add_argument("--as-said", action="store_true", help="take the network's answers as they are, for one trained to leave its habits out")
    ASK.add_argument("--count-from", type=Path, help="leave the transformer out: take the laps from a network's own turn count. Its weights, or a folder of turnfield 1.0's finished readings")
    ASK.add_argument("--air", type=Path, help="follow.airgaps' folder: pieces of sheet followed beside air, each tied to the patches it runs through")
    ASK.add_argument("--edges", type=lambda p: Path(p).resolve(), help="edges.pt: also mark where papyrus meets air, from the embeddings, in OUT/edges-NAME (edges.py)")
    ASK.add_argument("--learned-air", type=lambda p: Path(p).resolve(), help="with --cells and --numbers: heads.pt, to read the air gaps from the embeddings (faces.py) while cells.py makes its first count")
    ASK.add_argument("--air-coming", action="store_true", help="--air is being made by airs.py now, so wait for its done.json")
    ASK.add_argument("--scale", type=float, default=1.0, help="with --count-from weights: the scan is made this many times larger before the network sees it")
    ASK.add_argument("--prices", type=Path, help="weights for prices.py, which prices every link from the two patches' embeddings, in place of the count's steps. Needs --numbers")
    ASK.add_argument("--own-pace", action="store_true", help="with --count-from: take the network's turns as they are, without slowing or quickening each window by how its lap map repeats")
    ASK.add_argument("--pace", help="with --count-from: multiply every one of the network's turns by this. Without it, a clear lap map tells the pace, and a faint one is set by --beside")
    ASK.add_argument("--pace-from", type=Path, help="with --count-from: the pace worked out elsewhere, by height (a json file with z and pace) or by patch (a folder of npz files, a tile each, with pace)")
    ASK.add_argument("--beside", type=Path, help="with --count-from: turnfield 1.0's readings of this roll. A network whose lap map is too faint is brought to their pace, which needs no key")
    ASK.add_argument("--levels", type=int, default=0, help="with --count-from: how many times to set each height's pace from the count just made, and count again")
    ASK.add_argument("--cut-only", action="store_true", help="stop once patches and links are made, which needs no card and no weights")
    ASK.add_argument("--reach", type=float, nargs="+", default=[0], help="leave out links longer than this many voxels off the sheet; 0 keeps them all. Several make a count each, NAME for 0 and NAME-13 for 13")
    ASK.add_argument("--judged", help="count again from the judged links of this name; --name if left out")
    ASK.add_argument("--sweep", action="store_true", help="with --count-from weights: patches, links and the network in one go over the scan")
    ASK.add_argument("--every", type=int, help="voxels from the start of one of the network's windows to the next, 144 if left out. Fewer windows are quicker, but fewer links lie within one")
    ASK.add_argument("--cutter", choices=["card", "processor"], default="card", help="with --sweep: where papyrus is found. The two give slightly different patches, so an OUT holds one kind")
    ASK.add_argument("--cells", action="store_true", help="with --sweep: count by cells (cells.py), from the same reading")
    ASK.add_argument("--hand-prices", action="store_true", help="with --cells: what steps cost is set by the lap map's strength, not learnt (worth.py)")
    ASK.add_argument("--numbers", action="store_true", help="with --sweep: also keep every patch's embeddings, a byte a number, in numbers-NAME")
    args = ASK.parse_args()
    if args.hand_prices:
        os.environ["T2_PRICES"] = "hand"
    if args.sweep and (not args.count_from or args.count_from.is_dir()):
        raise SystemExit("--sweep needs --count-from with a network's weights")
    if args.cells and (not args.sweep or args.scale != 1):
        raise SystemExit("--cells needs --sweep, and the scan at its own size")
    if args.learned_air and (args.air or not args.cells or not args.numbers):
        raise SystemExit("--learned-air needs --cells and --numbers, and takes the place of --air")
    args.judged = args.judged or args.name
    args.across = args.across or (0.3 if args.count_from else 0.1)
    if args.every:
        os.environ["T2_EVERY"] = str(args.every)
    from windows import readings_in  # after that, as it takes the step from there

    args.count_from = readings_in(args.count_from) if args.count_from and args.count_from.is_dir() else args.count_from
    args.beside = readings_in(args.beside) if args.beside else None
    args.pipeline, args.judge, args.out = (p.resolve() for p in (args.pipeline, args.judge, args.out))
    args.roll, args.weights = (args.roll or args.pipeline / "rolls/PHerc1667.json").resolve(), (args.weights or args.judge / "v6-both.pt").resolve()
    args.out.mkdir(parents=True, exist_ok=True)
    spec = json.loads(args.roll.read_text())
    side = (192, 384, 384)
    tiles = args.tiles or [*(a // s for a, s in zip(spec["lo"], side)), *(-(-b // s) - a // s for a, b, s in zip(spec["lo"], spec["hi"], side))]
    set_up(args.pipeline, args.judge, args.roll, [tiles[:3], tiles[3:]], (args.scan or args.out / "scan").resolve())
    (args.out / "box.json").write_text(json.dumps(dict(TILES=[tiles[:3], tiles[3:]], roll=spec)))
    import loop
    import numpy as np

    clock, out, every = Clock(args.out), args.out, loop.tiles()
    has = lambda folder, t: (out / folder / loop.named(t)).exists()
    with ProcessPoolExecutor(args.workers) as pool:
        if args.sweep:
            from sweep import sweep

            used(out, args)
            sweep(out, args.judged, every, args.count_from.resolve(), args.scale, args.workers, pool, clock, args.cutter, args.numbers, args.cells, args.pace_from or pace_asked(args), args.edges)
        left = [t for t in every if not has("patches", t)]
        if left:
            clock.step("patches, tiles", len(left))
            for done in [pool.submit(patches, out, t) for t in left]:
                done.result()
                clock.one()
            clock.end()
        sizes = out / "sizes.json"
        if left or not sizes.exists():
            sizes.write_text(json.dumps({loop.named(t): len(np.load(out / "patches" / loop.named(t))["at"]) for t in every if has("patches", t)}))
        sizes = json.loads(sizes.read_text())
        there = [t for t in every if sizes.get(loop.named(t))]
        print(f"{sum(sizes.values()):,} patches in {len(there)} tiles", flush=True)
        if any(not has("links", t) for t in there):
            clock.step("links", 1)
            loop.link(out, args.workers, there)
            clock.one()
            clock.end()
        if len(left := [t for t in there if not has("links", t)]):
            raise SystemExit(f"STOPPED: {len(left)} tiles have papyrus and no links")
        if args.cells:
            by_cells(args, clock, spec, there)
            return
        if args.cut_only:
            print("patches and links are done", flush=True)
            return
        if args.count_from:
            from windows import read_all

            used(out, args)
            read_all(out, args.judged, there, args.count_from.resolve(), args.scale, args.pace_from or (float(pace_asked(args)) if args.pace else None) or (1 if args.own_pace else None), args.workers, pool, clock, args.beside)
        elif any(not has(f"judged-{args.judged}", t) for t in there):
            judge_all(out, args.judged, there, args, pool, clock)
        habit = None
        if not args.as_said and any(not has(f"groups-{began(args, reach)}", t) for reach in args.reach for t in there):
            many, of = map(sum, zip(*pool.map(partial(habits, out, args.judged), there, [round_(t, there) for t in there])))
            habit = np.maximum((many + [0.2, 2, 2, 2, 0.7]) / (of[:, None] + 6.9), 0.02)
        for reach in args.reach:
            group_all(out, began(args, reach), args.judged, there, args, reach, habit, pool, clock)
        if args.air:
            from air import tie

            slabs = air_ready(args, clock, spec, there)
            left = [f for f in slabs if not (out / "air" / f.name).exists()]
            if left:
                clock.step("patches beside air, slabs", len(left))
                near = [[t for t in there if (t[0] + 1) * loop.SIDE[0] > int(f.stem) - 16 and t[0] * loop.SIDE[0] < int(f.stem) + 600] for f in left]
                for done in [pool.submit(tie, out, f, near_) for f, near_ in zip(left, near)]:
                    done.result()
                    clock.one()
                clock.end()
    one_each = os.environ.pop("OMP_NUM_THREADS")
    finished = lambda n: (out / "turns" / n / "joined.npy").exists()
    for reach in args.reach:
        name, now, judged = f"{args.name}-{reach:g}" if reach else args.name, began(args, reach), args.judged
        if not finished(now) and not finished(name):
            count(out, now, there, clock, args.air)
        for turn in range(1, args.levels + 1):  # each height's pace from the count just made, and the count again
            if finished(name):
                break
            from windows import relevel

            fresh, new = f"{args.judged}-level{turn}", name if turn == args.levels else f"{name}-first{turn + 1}"
            os.environ["OMP_NUM_THREADS"] = one_each
            with ProcessPoolExecutor(args.workers) as pool:
                clock.step("each height's pace from the count", 1)
                factor = relevel(out, judged, fresh, out / "turns" / now, there, dict(sorted(sizes.items())), spec["winding"], pool)
                clock.one()
                clock.end()
                print("each height's steps times:", ", ".join(f"z {z * side[0]}: {v:.3f}" for z, v in list(factor.items())[:: max(1, len(factor) // 12)]), flush=True)
                group_all(out, new, fresh, there, args, reach, None, pool, clock)
            os.environ.pop("OMP_NUM_THREADS")
            if not finished(new):
                count(out, new, there, clock, args.air)
            judged, now = fresh, new
    print(json.dumps(clock.took, indent=1))


if __name__ == "__main__":
    main()
