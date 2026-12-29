"""Count: every place its turn. join makes small pieces and priced steps, plain numbers them, held does it again with sheets and joins."""

import numpy as np

from core import maker

GRAPH = ["parts/turnfield/count.py", "parts/turnfield/climb.py", "parts/turnfield/lattice.py", "parts/turnfield/solver.py", "parts/turnfield/native"]
STEADY = ["parts/turnfield/steady.py", "parts/turnfield/ties.py"]


@maker("count.join", uses=GRAPH, guess=240, threads=8, memory=18, least=6)
def join(job, readings):
    from turnfield.count import join as joined

    made = joined(job.roll, readings / "readings", say=lambda line, **_: job.tell(line), jobs=job.at_once(2, beside=4), far=job.stage("joining readings, slabs", 0, 0.12))
    job.write("graph.npz", made.save)  # before the solve, which empties it
    first = made.solve(keep=job.out / "solving.npz", say=job.tell, far=job.stage("solving", 0.12, 1))
    job.write("first.npy", lambda p: save(p, first))


def save(path, array):
    with open(path, "wb") as f:
        np.save(f, array)


@maker("count.plain", uses=GRAPH + STEADY, guess=80, threads=12, memory=8)
def plain(job, graph, directions, seed=0):
    """turnfield's own follower votes on the pieces, then all are numbered."""
    from turnfield.count import Graph
    from turnfield.steady import steady
    from turnfield.ties import tied

    made = Graph.load(graph / "graph.npz")
    first = np.load(graph / "first.npy")
    made = tied(job.roll, made, first, directions / "directions.npy", seed)
    job.write("graph.npz", made.save)  # before the solve, which empties it
    job.tell("sheets followed")
    job.far(1, 1, "", (0, 0.1))
    x = made.solve(first, keep=job.out / "solving.npz", say=job.tell, far=job.stage("solving", 0.1, 0.55))
    job.tell("counted")
    job.write("x.npy", lambda p: save(p, x))
    turns = Graph.load(job.out / "graph.npz", only=("piece", "base")).turns(x)
    job.write("turns.npy", lambda p: save(p, steady(turns, job.stage("smoothing, layers", 0.55, 1))))


def readable(turns, lo, rows, winding, near=0.3):
    """Whole turns each place of a sheet sits off its sheet's commonest turn, where it can be told."""
    from turnfield.steady import answer

    said, face = answer(turns, lo, rows["at"].astype(float)) - winding * rows["turn"], rows["face"]
    known, n = np.isfinite(said), face.max() + 1
    wave = lambda f: np.bincount(face[known], f(2 * np.pi * said[known]), n)
    off = said - (np.arctan2(wave(np.sin), wave(np.cos)) / 2 / np.pi)[face]
    whole = np.rint(off)
    good = known & (np.abs(off - whole) < near)
    w = np.nan_to_num(whole).astype("i8")
    low, wide = w[good].min(), np.ptp(w[good]) + 1
    pairs, count = np.unique(face[good] * wide + w[good] - low, return_counts=True)
    order = np.lexsort((count, pairs // wide))
    f = (pairs // wide)[order]
    last = np.flatnonzero(np.r_[f[1:] != f[:-1], True])
    commonest = np.zeros(n, "i8")
    commonest[f[last]] = (pairs % wide + low)[order][last]
    return good, w - commonest[face]


def sheet_links(graph, turns, folders, winding):
    """Steps from the count's pieces to the sheets that pass through them: piece, sheet, whole turns, places."""
    links, before = [np.zeros((0, 4), "i8")], 0
    for file in (f for folder in folders for f in sorted((folder / "sheets").glob("*.npz"))):
        with np.load(file) as d:
            rows = {k: d[k] for k in ("face", "at", "turn")}
        cell = np.floor((rows["at"] - graph.lo) / 8).astype(int)
        inside = ((cell >= 0) & (cell < turns.shape)).all(1)
        inside[inside] = graph.piece[tuple(cell[inside].T)] >= 0
        rows, cell = {k: v[inside] for k, v in rows.items()}, cell[inside]
        if not len(cell):
            continue
        rows["face"] = np.unique(rows["face"], return_inverse=True)[1]
        good, off = readable(turns, graph.lo, rows, winding)
        at, face, off = tuple(cell[good].T), rows["face"][good], off[good]
        whole = np.rint(np.nan_to_num(turns[at] - graph.base[at])).astype("i8") - off
        use = np.isfinite(turns[at])
        low, faces = whole[use].min(initial=0), int(rows["face"].max()) + 1
        wide = whole[use].max(initial=0) - low + 1
        packed, places = np.unique((graph.piece[at].astype("i8") * faces + face)[use] * wide + whole[use] - low, return_counts=True)
        links.append(np.c_[packed // wide // faces, packed // wide % faces + before, packed % wide + low, places])
        before += int(rows["face"].max()) + 1
    return np.concatenate(links), before


def beside(links, n, x, at):
    """Where to begin: pieces as they are, each sheet at the turn most of its places say, in the middle of its pieces."""
    piece, sheet, whole, places = links.T
    says = x[piece] - whole
    order = np.lexsort((says, sheet))
    behind = np.cumsum(places[order])
    ends = np.searchsorted(sheet[order], np.arange(n + 1))
    before = np.r_[0, behind][ends]
    middle = np.searchsorted(behind, (before[:-1] + before[1:]) / 2)
    turn = np.where(np.diff(ends) > 0, says[order][np.minimum(middle, len(order) - 1)], 0) if n and len(order) else np.zeros(n, x.dtype)
    many = np.maximum(np.diff(before), 1)
    centre = np.stack([np.bincount(sheet, places * at[piece, i], n) / many for i in range(3)], 1).astype(at.dtype)
    return np.r_[x, turn], np.concatenate([at, centre])


def join_links(graph, turns, folders, winding, near=0.3):
    """Steps between two pieces, from pairs of places said to lie so many sheets apart: a, b, whole turns, sureness. And how many pairs there were."""
    from turnfield.steady import answer

    links, told = [np.zeros((0, 4))], 0
    for file in (f for folder in folders for f in sorted((folder / "joins").glob("*.npz"))):
        with np.load(file) as d:
            a, b, apart, passed, sure = (d[k] for k in ("a", "b", "apart", "passed", "sure"))
        told += len(a)
        cells = [np.floor((v - graph.lo) / 8).astype(int) for v in (a, b)]
        good = np.all([((c >= 0) & (c < turns.shape)).all(1) for c in cells], 0)
        i, j = (tuple(c[good].T) for c in cells)
        wrong = answer(turns, graph.lo, b[good]) - answer(turns, graph.lo, a[good]) - winding * passed[good] - apart[good]
        p, q = graph.piece[i], graph.piece[j]
        use = np.isfinite(wrong) & (np.abs(wrong - np.rint(wrong)) < near) & (p >= 0) & (q >= 0) & (p != q)
        k = np.rint(turns[j] - turns[i] - np.rint(wrong) - graph.base[j] + graph.base[i])
        links.append(np.c_[p, q, k, sure[good]][use])
    return np.concatenate(links), told


@maker("count.held", uses=GRAPH + ["parts/turnfield/steady.py"], guess=80, threads=12, memory=8)
def held(job, before, sheets=(), joins=(), start=None, sheet_weight=10, join_weight=300):
    """The count again, with every followed sheet as one more unknown that all the pieces it passes through are tied to.

    start: an earlier count of the same pieces by this step, to begin from. The answer has the same price without it, only later."""
    from turnfield.climb import middles
    from turnfield.count import UNITS, Graph
    from turnfield.solver import solve_and_drop
    from turnfield.steady import steady

    made, turns, x = Graph.load(before / "graph.npz"), np.load(before / "turns.npy", mmap_mode="r"), np.load(before / "x.npy")
    links, n = sheet_links(made, turns, sheets, job.roll.winding)
    extra, told = join_links(made, turns, joins, job.roll.winding)
    p, q, k = extra[:, :3].astype("i8").T
    agree = lambda x: f"{np.mean(x[q] - x[p] == k):.1%}" if told and len(k) else "none"
    job.tell(f"{len(links)} links to {n} sheets, {len(extra)} of {told} joins between pieces, {agree(x)} of them as counted")
    size, cost = made.size, np.r_[links[:, 3] * sheet_weight, extra[:, 3] * join_weight] * made.usual
    price = np.clip(np.rint(cost * UNITS / made.usual), 1, 999_999)
    more = np.r_[links[:, 0], p], np.r_[links[:, 1] + size, q], np.r_[-links[:, 2], k], price, price
    if start:
        x = made.wholes(np.load(start / "raw.npy", mmap_mode="r"))
    begin, at = beside(links, n, x, middles(made.piece))
    steps = made.handed_over(more)
    del links, extra, more, cost, price
    x = solve_and_drop(size + n, steps, begin, job.out / "solving.npz", job.tell, at, near=True, far=job.stage("solving", 0.07, 0.8))[:size]
    job.tell(f"counted, {agree(x)} of the joins kept")
    turns = Graph.load(before / "graph.npz", only=("piece", "base")).turns(x)
    job.write("raw.npy", lambda path: save(path, turns))  # as solved, before the smoothing
    job.write("turns.npy", lambda path: save(path, steady(turns, job.stage("smoothing, layers", 0.8, 1))))
