"""Overlapping readings into one numbering.

Readings of a place share a fraction of a turn. Between neighbouring places they vote on the whole turns left over.
Sure steps join places into small pieces, and all the pieces are then numbered together.
"""

from collections import deque
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass
from functools import cached_property
from multiprocessing import get_context
from pathlib import Path

import numba as nb
import numpy as np
from numcodecs import blosc

from .climb import middles
from .lattice import CELL, MULTIPLES, SIDE
from .solver import along_strongest, disagreement, groups, in_order, solve_and_drop

N, SLAB, CLUMP, SURE = SIDE // CELL, 30, 3, 0.5
LOT = 1 << 22  # steps worked on at once, where doing all of them would hold many copies
COUNT_SAYS, FAR, FLOOR, POWER = 0.2, 0.3, 0.01, 2
UNITS = 4000


def ends(axis):
    """Places that have a next one along the axis, and those next ones."""
    pick = lambda cut: tuple(cut if a == axis else slice(None) for a in range(3))
    return pick(slice(None, -1)), pick(slice(1, None))


def best_multiple(strength):
    """Where the lap map repeats most strongly, between the multiples tried."""
    i = np.clip(strength.argmax(-1), 1, len(MULTIPLES) - 2)
    before, top, after = (np.take_along_axis(strength, (i + d)[..., None], -1)[..., 0] for d in (-1, 0, 1))
    return MULTIPLES[0] * 4 ** (i / 32 + (before - after) / (2 * (before + after - 2 * top) - 1e-9) / 32)


@dataclass
class Graph:
    """Pieces and the priced steps between them. A place's turn is `base` plus its piece's whole number."""

    piece: np.ndarray
    base: np.ndarray
    a: np.ndarray
    b: np.ndarray
    k: np.ndarray
    cost: np.ndarray  # of a turn more than k, and of a turn less
    lo: np.ndarray
    usual: float  # the middle price of a step

    @property
    def size(self):
        return int(self.piece.max()) + 1

    def save(self, path):
        """Whole numbers small, and all of it packed by several threads: numpy's own way takes one of them most of a minute for a whole scroll."""
        small, packed = dict(a="i4", b="i4", k="i2"), {}
        for name, value in vars(self).items():
            value = np.asarray(value)
            value = value.astype(small.get(name, value.dtype))
            flat, step = np.ascontiguousarray(value).reshape(-1), 2**28 // value.itemsize
            for n, start in enumerate(range(0, len(flat), step)):
                packed[f"{name}.{n}"] = np.frombuffer(blosc.compress(flat[start : start + step], b"zstd", 1, blosc.SHUFFLE), "u1")
            packed[f"{name}.is"] = np.array([value.dtype.str, *map(str, value.shape)])
        np.savez(path, **packed)

    @classmethod
    def load(cls, path, only=None):
        """only: the parts wanted, if not all. The others are left out."""

        def whole(name):
            if name in saved:  # as numpy keeps it
                return saved[name][()]
            kind, *shape = saved[f"{name}.is"]
            value, start = np.empty([int(v) for v in shape], kind), 0
            for n in range(sum(f.startswith(f"{name}.") for f in saved.files) - 1):
                part = np.frombuffer(blosc.decompress(saved[f"{name}.{n}"]), kind)
                value.reshape(-1)[start : start + len(part)] = part
                start += len(part)
            return value.astype("i4") if name == "k" else value[()]

        with np.load(path) as saved:
            return cls(**{name: whole(name) if only is None or name in only else None for name in cls.__dataclass_fields__})

    def turns(self, x):
        out = np.empty(self.piece.shape, "f4")
        for piece, base, into in zip(self.piece, self.base, out):
            into[:] = np.where(piece >= 0, base + x[np.maximum(piece, 0)], np.nan)
        return out

    def wholes(self, turns):
        """The pieces' whole numbers, back from turns."""
        on, x = self.piece >= 0, np.zeros(self.size, "i8")
        x[self.piece[on]] = np.rint(turns[on] - self.base[on])
        return x

    def prices(self):
        """Of a turn more than k and of a turn less, as the solver takes them."""
        out = np.empty(self.cost.shape, "i4")
        for way, said in zip(self.cost, out):
            for i in range(0, len(way), LOT):
                said[i : i + LOT] = np.clip(np.rint(way[i : i + LOT] * UNITS / self.usual), 1, 999999)
        return out

    def handed_over(self, more=None):
        """The steps as the solver takes them: a, b, k and both prices, with `more` at the end of each. The graph lets go of everything it holds."""
        up, down = self.prices()
        self.cost = self.piece = self.base = None
        steps = [self.a, self.b, self.k, up, down]
        self.a = self.b = self.k = up = down = None
        for i in range(5):
            steps[i] = np.asarray(steps[i], "i4") if more is None else np.concatenate([steps[i], more[i]], dtype="i4", casting="unsafe")
        return steps

    def solve(self, start=None, keep=None, say=None, far=None):
        """start: an answer to much the same graph, if there is one. The graph is empty afterwards: a whole scroll's is too big to hold beside the solver, so save it first."""
        near, size, at = start is not None, self.size, middles(self.piece)
        start = np.zeros(size, "i4") if start is None else start
        return solve_and_drop(size, self.handed_over(), start, keep, say, at, near, far)

    def disagreement(self, x):
        return float(disagreement(x, self.a, self.b, self.k, *self.cost))


@nb.njit(cache=True, nogil=True)
def add_shares(shared, angle, turn, doubt, on, pull):
    """What a block says of the shared fraction at each place."""
    for z, y, x in np.ndindex(turn.shape):
        if on[z, y, x]:
            unsure = 0.0
            for way in range(2):
                for axis in range(3):
                    unsure += doubt[way, axis, z, y, x]
            a = 2 * np.pi * (turn[z, y, x] + angle[z, y, x])
            shared[z, y, x] += pull[z, y, x] * complex(np.cos(a), np.sin(a)) / (0.1 + unsure / 6)


@nb.njit(cache=True, nogil=True)
def add_votes(votes, count, angle, part, turn, doubt, on):
    """A block's votes for a step of -2 to 2 turns from each place to the next along every axis."""
    for axis in range(3):
        for z, y, x in np.ndindex(turn.shape[0] - (axis == 0), turn.shape[1] - (axis == 1), turn.shape[2] - (axis == 2)):
            i, j = (z, y, x), (z + (axis == 0), y + (axis == 1), x + (axis == 2))
            if not (on[i] and on[j]):
                continue
            step = turn[j] + angle[j] - turn[i] - angle[i] - np.rint(angle[j] - angle[i]) - (part[j] - part[i])
            if not abs(step) < 2:  # or no fraction
                continue
            below = int(np.floor(step))
            over = step - below
            for way in range(2):
                trust = 1 / (FLOOR + (doubt[way, axis][i] + doubt[way, axis][j]) / 2) ** POWER
                votes[way, axis, below + 2][i] += (1 - over) * trust
                if over > 0:
                    votes[way, axis, below + 3][i] += over * trust
            count[axis][i] += 1


class Readings:
    def __init__(self, roll, folder, winding=None):
        self.roll, self.winding = roll, winding or roll.winding
        self.lo = np.array(roll.lo)
        layers = {int(f.stem): f for f in sorted(Path(folder).glob("?????.npz"))}
        self.files = {(z - roll.lo[0]) // CELL: f for z, f in layers.items() if roll.lo[0] <= z <= roll.hi[0] - SIDE}
        self.shape = (max(self.files) + N, *((np.array(roll.hi) - self.lo)[1:] // CELL))
        self.held = {}

    @cached_property
    def pace(self):
        """How much faster than it says each block should count: halfway between its own answer and the whole roll's."""
        strength = {}
        for k, f in self.files.items():
            with np.load(f) as d:
                strength[k] = d["repeats"] / d["repeats"].mean(1, keepdims=True)
        together = float(best_multiple(sum(s.sum(0) for s in strength.values())))
        return {k: (np.clip(best_multiple(s), 0.6, 1.7) * together) ** 0.5 for k, s in strength.items()}

    def layer(self, k):
        if k not in self.held:
            with np.load(self.files[k]) as d:
                self.held[k] = {name: d[name] for name in ("turn", "doubt", "grey", "lap")} | {"at": (d["corner"] - self.lo[1:]) // CELL}
        return self.held[k]

    def angle(self, a, b):
        z, y, x = (self.lo[i] + CELL * (np.arange(*r) + 0.5) for i, r in enumerate(((a, b), (self.shape[1],), (self.shape[2],))))
        return self.roll.angle(z[:, None, None], y[None, :, None], x[None, None]).astype("f4")

    def blocks(self, a, b):
        """Every reading that touches planes a to b, cut to them: where, turn, doubt both ways, papyrus, and its pull on the shared fraction."""
        for k in [k for k in self.held if k + N <= a]:
            del self.held[k]
        for k in self.files:
            if k + N <= a or k >= b:
                continue
            d, i, j = self.layer(k), max(a, k), min(b, k + N)
            cut = slice(i - k, j - k)
            for n, (y, x) in enumerate(d["at"]):
                on = d["grey"][n][cut] > 0
                if not on.any():
                    continue
                pace, turn = self.pace[k][n], d["turn"][n].astype("f4")
                slope = np.stack(np.gradient(turn))
                slope = (slope / (np.linalg.norm(slope, axis=0) + 1e-6))[:, cut]
                far, miss, extra = 0.8 * np.exp(d["doubt"][n][:, cut].astype("f4"))
                far, out, back = far * FAR, np.maximum(slope, 0), np.maximum(-slope, 0)
                doubt = np.stack([far + miss * out + extra * back, far + extra * out + miss * back])
                c, s = d["lap"][n]
                pull = COUNT_SAYS + (c + 1j * s)[cut] * np.exp(2j * np.pi * (1 - pace) * turn[cut])
                yield (slice(i - a, j - a), slice(y, y + N), slice(x, x + N)), pace * turn[cut], doubt, on, pull.astype("c8")

    def slab(self, a, b):
        """The shared fraction, and votes for a step of -2 to 2 turns from each place to the next, one plane beyond b."""
        angle = self.winding * self.angle(a, min(b + 1, self.shape[0]))
        shape = angle.shape
        shared = np.zeros(shape, "c8")
        blocks = list(self.blocks(a, a + shape[0]))
        for q, turn, doubt, on, pull in blocks:
            add_shares(shared[q], angle[q], turn, doubt, on, pull)
        fraction = np.where(shared == 0, np.nan, np.angle(shared) / (2 * np.pi)).astype("f4")
        votes, count = np.zeros((2, 3, 5, *shape), "f4"), np.zeros((3, *shape), "f4")
        for q, turn, doubt, on, _ in blocks:
            add_votes(votes[(..., *q)], count[(..., *q)], angle[q], fraction[q], turn, doubt, on)
        return fraction, votes / np.maximum(count, 1)[:, None]


def merged(a, b, k, cost):
    """Steps between the same two pieces by the same amount become one."""
    flip = a > b
    a, b, k, cost = np.where(flip, b, a), np.where(flip, a, b), np.where(flip, -k, k), np.where(flip, cost[::-1], cost)
    order = np.lexsort((k, b, a))
    a, b, k, cost = a[order], b[order], k[order], cost[:, order]
    new = np.r_[True, (a[1:] != a[:-1]) | (b[1:] != b[:-1]) | (k[1:] != k[:-1])]
    return a[new], b[new], k[new], np.add.reduceat(cost, np.flatnonzero(new), 1)


def between(piece_a, piece_b, offset, votes):
    """Every vote that crosses from one piece to another, merged."""
    found = [(votes[:, k].sum(0) > 1e-3) & (piece_a != piece_b) for k in range(5)]
    parts = [(piece_a[g], piece_b[g], k - 2 + offset[g], votes[:, k][:, g]) for k, g in enumerate(found)]
    a, b, k, cost = (np.concatenate(p, -1) for p in zip(*parts))
    return merged(a, b, k, cost) if len(a) else (a, b, k, cost)


def slab_pieces(fraction, votes, planes, level):
    on = np.isfinite(fraction[:planes])
    index = np.full(fraction.shape, -1, "i4")
    index[:planes][on] = np.arange(on.sum(), dtype="i4")
    n = int(on.sum())
    z, y, x = (np.arange(s) // CLUMP for s in fraction.shape)
    clump = z[:, None, None] * 1000000 + y[None, :, None] * 1000 + x[None, None]
    steps = []
    for axis in range(3):
        i, j = ends(axis)
        real = (index[i] >= 0) & (index[j] >= 0)
        steps.append((index[i][real], index[j][real], votes[(slice(None), axis, slice(None)) + i][:, :, real], (clump[i] == clump[j])[real]))
    p, q, v, same = (np.concatenate(s, -1) for s in zip(*steps))
    least = v.min(0)
    top, trust = least.argmax(0), least.max(0)
    level = level or float(np.median(trust[trust > 0]))
    sure = same & (trust > SURE * level) & (trust > 0.8 * least.sum(0))
    piece = groups(n, p[sure], q[sure])
    whole = along_strongest(n, p[sure], q[sure], (top - 2)[sure], trust[sure], piece)
    links = between(piece[p], piece[q], whole[p] - whole[q], v)
    pieces, wholes = np.full(on.shape, -1, "i8"), np.zeros(on.shape, "i4")
    pieces[on], wholes[on] = piece, whole
    return pieces, wholes, links, level


def one_slab(roll, folder, winding, a, level):
    """The pieces of one slab, and what the slab above it needs to know."""
    global READINGS
    if READINGS is None or READINGS[0] != (str(folder), winding):
        READINGS = (str(folder), winding), Readings(roll, folder, winding)
    readings = READINGS[1]
    b = min(a + SLAB, readings.shape[0])
    fraction, votes = readings.slab(a, b)
    piece, whole, links, level = slab_pieces(fraction, votes, b - a, level)
    return piece, (fraction[: b - a] + whole).astype("f4"), whole[0], whole[-1], votes[:, 0, :, b - a - 1], links, level


READINGS = None  # a process's own, kept from slab to slab


def join(roll, folder, winding=None, say=print, jobs=4, far=lambda done, of: None):
    """The graph of a whole roll, made slab by slab, `jobs` at a time. Each takes a processor and 1.5 to 2 GB on a roll of 26 mm."""
    readings = Readings(roll, folder, winding)
    pieces, bases, links, total, below = [], [], [], 0, None
    first, *others = range(0, readings.shape[0], SLAB)
    made = one_slab(roll, folder, winding, first, None)
    level, coming, left = made[-1], deque(), deque(others)  # its middle price serves the rest
    with ProcessPoolExecutor(max(1, min(jobs, len(others))), mp_context=get_context("spawn")) as pool:
        for a in (first, *others):
            while left and len(coming) <= jobs:  # no further ahead, as finished slabs wait in memory
                coming.append(pool.submit(one_slab, roll, folder, winding, left.popleft(), level))
            piece, base, bottom, top, votes, (p, q, k, cost), _ = made or coming.popleft().result()
            made = None
            links.append(((p + total).astype("i4"), (q + total).astype("i4"), k.astype("i4"), cost))
            piece[piece >= 0] += total
            if below is not None:
                last_piece, last_whole, up = below
                real = (last_piece >= 0) & (piece[0] >= 0)
                p, q, k, cost = between(last_piece[real], piece[0][real], (last_whole - bottom)[real], up[:, :, real])
                links.append((p.astype("i4"), q.astype("i4"), k.astype("i4"), cost))
            below = piece[-1], top, votes
            total = max(total, int(piece.max()) + 1)
            pieces.append(piece.astype("i4"))
            bases.append(base)
            say(f"planes {a} to {a + len(piece)}: {total} pieces so far", flush=True)
            far(len(pieces), len(others) + 1)
    links = [list(v) for v in zip(*links)]
    a, b, k, cost = (np.concatenate(links.pop(0), -1) for _ in range(4))
    return Graph(np.concatenate(pieces), np.concatenate(bases).astype("f4"), a, b, k, cost, readings.lo, float(np.median(cost)))
