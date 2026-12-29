"""From judged links to a score, on one box of PHerc. 1667, in a minute or so.

    python loop.py PIPELINE BOX make                    cut the box's patches and links, once. Carries on where it stopped
    python loop.py PIPELINE BOX try JUDGED_FOLDER ...   count from each folder of judged links and score them side by side

BOX holds patches/, links/ and today.npy, turnfield 1.0 on the same box. A judged folder has a file a
tile with `say`, rows as in links/. It may bring its own `a` and `b` instead, and then uses those. `ruler` is a stand-in that only knows
how far apart two patches are: a network worth having beats it."""
import argparse
import json
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor, as_completed
from pathlib import Path

import numpy as np

SIDE = np.array([192, 384, 384])
CORNER, TILES = (np.array(v) for v in json.loads(os.environ.get("TILES", "[[41, 2, 3], [3, 3, 3]]")))  # the most crushed papyrus with an answer key, unless told
WHOLE = np.maximum([48, 12, 12], CORNER + TILES + 1)  # tiles in all of the scroll, for numbering them. No smaller than PHerc. 1667's, whose patches were numbered so
FAR, BESIDE, OFF, CELL = 45, 3, 2.5, 8  # voxels. A link that steps further off the sheet than OFF is one between sheets
PRICE = 1000  # of a chance e times smaller
ACROSS = 0.1  # what a link between sheets weighs beside one along a sheet: neighbouring ones make the same mistakes, so they aren't that many votes


def tiles():
    return [CORNER + step for step in np.ndindex(*TILES)]


def named(tile):
    return "-".join(f"{v:03d}" for v in tile) + ".npz"


def number(tile):
    return int(np.ravel_multi_index(tuple(tile), tuple(WHOLE))) << 20


def tile_of(code):
    return np.array(np.unravel_index(code, tuple(WHOLE)))


def saved(path, **made):
    path.parent.mkdir(parents=True, exist_ok=True)
    half = path.with_name(f"part-{path.name}")
    np.savez(half, **made)
    half.replace(path)


def small(path, **arrays):
    """Packed, as a whole scroll's links are 6 GB otherwise. Moved into place once whole."""
    path.parent.mkdir(parents=True, exist_ok=True)
    part = path.with_suffix(".part.npz")
    np.savez_compressed(part, **arrays)
    os.replace(part, path)


def short(turns):
    return turns - np.rint(turns)


def patches_of(pipeline, box, tile):
    from patches import PAST, cut

    from turnfield.roll import Roll
    from turnfield.scan import Scan

    spec = json.loads((pipeline / "rolls/PHerc1667.json").read_text())
    roll = Roll.of(spec)
    scan = Scan(roll.scan, workers=8)
    lo = tile * SIDE
    corner, end = np.maximum(lo - PAST, 0), np.minimum(lo + SIDE + PAST, scan.shape)
    saved(box / "patches" / named(tile), **cut(scan.box(corner, end), corner, roll, lo, lo + SIDE, spec["air"], spec["papyrus"]))


def gathered(box):
    """Every patch and point of the box, with patches numbered from 0, and their true numbers."""
    parts = [dict(np.load(box / "patches" / named(t))) for t in tiles()]
    sizes = np.array([len(p["at"]) for p in parts])
    first = np.r_[0, np.cumsum(sizes)]
    whole = {k: np.concatenate([p[k] for p in parts]) for k in ("at", "out", "angle", "points", "layer", "place")}
    whole["of"] = np.concatenate([p["of"] + f for p, f in zip(parts, first)])
    whole["number"] = np.concatenate([number(t) + np.arange(n) for t, n in zip(tiles(), sizes)])
    return whole, first


def link(box, jobs=None, grid=None):
    """Pairs beside each other along a sheet, and pairs facing each other with nothing in between. A tile and those round it at a time."""
    from links import merged, seen

    def read(tile):
        with np.load(box / "patches" / named(tile)) as f:
            return tile, f["place"], f["out"][f["of"]], f["of"].astype("i8") + number(tile)

    grid, begun = tiles() if grid is None else grid, time.time()
    row = {number(t) >> 20: i for i, t in enumerate(grid)}
    beside = [[j for j, t in enumerate(grid) if np.abs(t - g).max() <= 1] for g in grid]
    left, owned, patches, made = [len(b) for b in beside], [[] for _ in grid], {}, 0
    with ThreadPoolExecutor(jobs or os.cpu_count()) as pool:
        waiting = {}
        for i, near in enumerate(beside):
            patches |= {j: pool.submit(read, grid[j]) for j in near if j not in patches}
            waiting[pool.submit(lambda i, near: seen(grid[i], SIDE, [p.result() for p in near]), i, [patches[j] for j in near])] = i
        for done, answer in enumerate(as_completed(list(waiting)), 1):
            i, rows = waiting.pop(answer), answer.result()
            owner = rows[:, 0] >> 20
            for o in np.unique(owner):
                owned[row[o]].append(rows[owner == o])
            for j in beside[i]:  # a tile whose neighbours have all been seen is finished with
                left[j] -= 1
                if not left[j]:
                    links = merged(owned[j])
                    made += len(links["a"])
                    saved(box / "links" / named(grid[j]), **links)
                    owned[j] = patches[j] = None
            print(f"links: {done} of {len(grid)} tiles, about {(time.time() - begun) / done * (len(grid) - done):.0f} s left", flush=True)
    print(f"{made:,} links")


def ruler(d, a, b, kind):
    """What the gap alone says. Beside each other: the same sheet. Facing: by how far off the sheet b lies and which layers the two are of.

    gaps.npz holds the shares turnfield 1.0 gives such pairs in the lower half of the box, so it's no blind test."""
    chance = np.load(Path(__file__).parent / "gaps.npz")["chance"]
    step = ((d["at"][b] - d["at"][a]) * d["out"][a]).sum(1) / 127
    inner, outer = np.where(step > 0, a, b), np.where(step > 0, b, a)
    say = chance[d["layer"][inner], d["layer"][outer], np.minimum(np.abs(step) / 2, chance.shape[2] - 1).astype(int)]
    say = np.where((step > 0)[:, None], say, say[:, ::-1])
    say[kind & 1 > 0] = [0, 0.001, 0.998, 0.001, 0]
    return np.rint(np.c_[say, np.zeros(len(a))] * 255).astype("u1")


def steps(a, b, say, turn_over, weight=1):
    """What the solver takes: p, q, k and the price a turn over or under k.

    A price has to rise ever more steeply, so 'nought or two, but not one' becomes 'nought to two alike'."""
    chance = np.maximum(say.astype("f8"), 0.5)
    chance /= chance.sum(1, keepdims=True)
    cost = -np.log(chance[:, :5] + chance[:, 5:] / 5) * PRICE
    cost = hull(cost)
    rise = np.diff(cost, axis=1)
    best = cost.argmin(1)
    out = []
    for j in range(5):
        here = best == j
        more = np.zeros((len(a), 2))
        if j < 4:
            more[here, 0] = rise[here, j]
        if j > 0:
            more[here, 1] = -rise[here, j - 1]
        if 0 < j < 4:
            bend = rise[:, j] - rise[:, j - 1]
            more[best < j, 0], more[best > j, 1] = bend[best < j], bend[best > j]
        if j == 0:
            more[here, 1] = PRICE
        if j == 4:
            more[here, 0] = PRICE
        more *= weight
        use = np.rint(more).max(1) >= 1
        out.append((a[use], b[use], (j - 2 + turn_over)[use], *np.rint(more[use].T)))
    p, q, k, up, down = (np.concatenate(v) for v in zip(*out))
    return [p.astype("i4"), q.astype("i4"), k.astype("i4"), np.maximum(up, 1).astype("i4"), np.maximum(down, 1).astype("i4")]


def hull(cost):
    """The dearest prices that bend only upwards and are nowhere above these."""
    out = cost.copy()
    for i in range(5):
        for j in range(i + 2, 5):
            for m in range(i + 1, j):
                out[:, m] = np.minimum(out[:, m], (cost[:, i] * (j - m) + cost[:, j] * (m - i)) / (j - i))
    return out


def priced(d, links, winding, across):
    """What the solver takes, from judged links between patches of d."""
    a, b, say = links
    if (a == b).any():
        raise ValueError(f"{(a == b).sum()} links join a patch to itself")
    over = turned_over(d, a, b, winding)
    step = np.abs(((d["at"][b] - d["at"][a]) * d["out"][a]).sum(1)) / 127
    between = step > OFF
    parts = [steps(a[m], b[m], say[m], over[m], weight) for m, weight in ((~between, 1), (between, across)) if m.any()]
    return [np.concatenate(v) for v in zip(*parts)] if parts else [np.zeros(0, "i4")] * 5


FIRM, SHORT = 1500, 8  # what a link is worth, and how far off the sheet one between sheets has to go to count in full


def stepped(d, a, b, step, winding, across):
    """The same, straight from the turns a network counts from a to b. What a step costs either way follows its fraction, so one of half a turn
    pulls neither way. Every link counts the same: the short ones between sheets look surest, but lean towards no lap at all, so they hardly count."""
    if (a == b).any():
        raise ValueError(f"{(a == b).sum()} links join a patch to itself")
    off = np.abs(((d["at"][b] - d["at"][a]) * d["out"][a]).sum(1)) / 127
    worth = np.where(off <= OFF, FIRM, FIRM * across * np.where(off < SHORT, 0.05, 1))
    x = step.astype("f8") + turned_over(d, a, b, winding)
    low = np.floor(x)
    price = np.concatenate([(1 - (x - low)) * worth, (x - low) * worth])
    on = price >= 1
    p, q, k = np.concatenate([a, a])[on], np.concatenate([b, b])[on], np.concatenate([low, low + 1])[on].astype("i4")
    return p, q, k, price[on], price[on]


def turned_over(d, a, b, winding):
    """Whole turns to add where a link crosses the line angles start from."""
    return np.rint(winding * (short(d["angle"][b] - d["angle"][a]) - (d["angle"][b] - d["angle"][a]))).astype("i4")


def counted(d, links, winding, across):
    from turnfield.solver import groups, solve

    a, b, say = links
    over = turned_over(d, a, b, winding)
    p, q, k, up, down = priced(d, links, winding, across)
    n = len(d["at"])
    lone = groups(n, p, q)
    where = ((d["at"] - d["at"].min(0)) / CELL).astype("i4")
    x = solve(n, p, q, k, up, down, np.zeros(n, "i4"), say=lambda line: print("  ", line, flush=True), at=where, near=True)  # near: the solver does better without small cubes first
    off = x[b] - x[a] - over  # laps the count puts between them
    return x, lone == np.bincount(lone).argmax(), off


def kept(box, name, whole, joined):
    """A count for the drawing: a whole turn for each patch, in the box's order, and which patches hang together."""
    folder = box / "turns" / name
    folder.mkdir(parents=True, exist_ok=True)
    np.save(folder / "whole.npy", whole.astype("i4"))
    np.save(folder / "joined.npy", joined)


def tried(pipeline, box, folders, across):
    from turnfield.roll import Roll

    sys.path.insert(0, str(pipeline / "keys/crushed"))
    import crushscore as score

    begun = time.time()
    clock = lambda what: print(f"{time.time() - begun:5.0f} s  {what}", flush=True)
    roll = Roll.load(pipeline / "rolls/PHerc1667.json")
    d, _ = gathered(box)
    order = np.argsort(d["number"])
    find = lambda v: order[np.searchsorted(d["number"], v, sorter=order)]
    cy, cx = roll.middle(d["place"][:, 0])
    angle = np.arctan2(d["place"][:, 1] - cy, d["place"][:, 2] - cx) / (2 * np.pi)
    angle = d["angle"][d["of"]] + short(angle - d["angle"][d["of"]])
    ours = [np.load(box / "links" / named(t)) for t in tiles()]
    clock(f"{len(d['at']):,} patches read")
    answers = {}
    on_patches = lambda x, joined: score.surface(d["place"][joined[d["of"]]], (roll.winding * angle + x[d["of"]])[joined[d["of"]]])[0]
    for folder in folders:
        if (Path(folder) / "whole.npy").exists():  # counted already, by whole.py
            answers[Path(folder).name] = on_patches(np.load(Path(folder) / "whole.npy"), np.load(Path(folder) / "joined.npy"))
            continue
        a, b, say = [], [], []
        for tile, mine in zip(tiles(), ours):
            if folder == "ruler":
                a.append(find(mine["a"])), b.append(find(mine["b"]))
                say.append(ruler(d, a[-1], b[-1], mine["kind"]))
                continue
            theirs = np.load(Path(folder) / named(tile))
            rows = theirs if "a" in theirs.files else mine
            a.append(find(rows["a"])), b.append(find(rows["b"])), say.append(theirs["say"])
        a, b, say = (np.concatenate(v) for v in (a, b, say))
        clock(f"{Path(folder).name}: counting from {len(a):,} links")
        x, joined, off = counted(d, (a, b, say), roll.winding, across)
        likeliest, sure = say[:, :5].argmax(1) - 2, say[:, :5].max(1) > say[:, 5]
        clock(f"counted. {joined.mean():.0%} of patches hang together, and it goes against {(off != likeliest)[sure].mean():.1%} of links")
        kept(box, Path(folder).name, x, joined)
        answers[Path(folder).name] = on_patches(x, joined)
    lo = CORNER * SIDE
    grid, *_ = score.field([(np.load(box / "today-lo.npy"), np.load(box / "today.npy"))])
    there = grid(d["place"].astype(float)) - roll.winding * angle
    known, n = np.isfinite(there), len(d["at"])
    there -= np.angle(np.exp(2j * np.pi * there[known]).mean()) / 2 / np.pi  # 1.0's count sits a fraction of a turn off whole laps
    whole = np.rint(np.bincount(d["of"][known], there[known], n) / np.maximum(np.bincount(d["of"][known], minlength=n), 1))
    kept(box, "today", whole, np.bincount(d["of"][known], minlength=n) > 0)
    answers["today's, on these patches"] = score.surface(d["place"][known], (roll.winding * angle + whole[d["of"]])[known])[0]  # the most that perfect links could do
    answers["turnfield 1.0"] = grid
    with np.load(pipeline / "keys/crushed/places-1667.npz") as f:
        places = dict(f)
    inside = score.covered(places, lo, lo + TILES * SIDE)
    keep = {}
    for name, answer in answers.items():
        keep[name] = score.ask(answer, places)
    with np.load(pipeline / "keys/crushed/others-1667.npz") as f:
        for name in ("scrollturns", "Forrest (WSM v3)"):
            keep[name] = {e: f[f"{name}|{e}"] for e in ("a", "b", "at")}
    for said in keep.values():  # only the box counts, also for which way turns run and where they start
        in_box = np.isin(np.arange(len(places["at"])), places["pairs"][inside[1]])
        said["at"][~in_box] = np.nan
    table = {name: score.figures(said, places, inside) for name, said in keep.items()}
    for part in ("crushed", "rest"):
        some = next(iter(table.values()))[part]
        print(f"\n{part}: {some['pieces']} pieces of 5 mm, {some['pairs']} pairs two turns apart\n{'':26s}{'same sheet':>12s}{'two apart':>12s}{'lost':>8s}{'gained':>8s}{'silent':>8s}")
        for name, row in table.items():
            print(f"{name:26s}{row[part]['same_sheet']:12.3f}{row[part]['two_apart']:12.3f}" + "".join(f"{row[part][k]:8.3f}" for k in ("lost", "gained", "silent")))
    (box / "scores.json").write_text(json.dumps(table, indent=1))
    clock("done")


def main():
    ask = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ask.add_argument("pipeline", type=Path)
    ask.add_argument("box", type=Path)
    ask.add_argument("do", choices=["make", "try"])
    ask.add_argument("folders", nargs="*", default=["ruler"])
    ask.add_argument("--today", type=Path, help="make: a whole count's turns.npy to cut today.npy from")
    ask.add_argument("--across", type=float, default=ACROSS, help="try: the weight of links between sheets")
    args = ask.parse_args()
    sys.path[:0] = [str(Path(__file__).parent), str(args.pipeline), str(args.pipeline / "parts")]
    if args.do == "try":
        return tried(args.pipeline, args.box, args.folders, args.across)
    begun, left = time.time(), [t for t in tiles() if not (args.box / "patches" / named(t)).exists()]
    with ProcessPoolExecutor(min(12, os.cpu_count())) as pool:
        for i, _ in enumerate(pool.map(patches_of, *zip(*[(args.pipeline, args.box, t) for t in left])) if left else (), 1):
            print(f"patches: {i} of {len(left)} tiles, about {(time.time() - begun) / i * (len(left) - i):.0f} s left", flush=True)
    link(args.box)
    if args.today:
        roll = json.loads((args.pipeline / "rolls/PHerc1667.json").read_text())
        lo = (CORNER * SIDE - np.array(roll["lo"])) // 8 - 2
        turns = np.load(args.today, mmap_mode="r")
        np.save(args.box / "today.npy", turns[tuple(slice(max(a, 0), a + n + 4) for a, n in zip(lo, TILES * SIDE // 8))])
        np.save(args.box / "today-lo.npy", np.array(roll["lo"]) + 8 * np.maximum(lo, 0))
    print(f"made in {time.time() - begun:.0f} s")


if __name__ == "__main__":
    main()
