"""Follow sheets by the air beside them.

Every place where papyrus meets air is found, and neighbouring bits of that boundary are joined into long pieces, each meant to be
one side of one sheet. A piece may not pass the same angle twice: one that does has jumped to another sheet, so that join is refused.

    pieces = follow(scan, corner, axis, air=51, papyrus=120)

It stands alone: numpy, numba and a C++ compiler, no graphics card, and nothing from the rest of turnfield. Copy the folder and it works."""

from functools import partial
from types import SimpleNamespace

import numba as nb
import numpy as np

from .tiles import finished, join, patches

__all__ = ["follow"]
CELL = 8


def follow(scan, corner, axis, air, papyrus, threads=4, least=8, spread=0.4, say=lambda line: None, stage=lambda what, a, b: lambda done, of: None):
    """The pieces in a box of scan, thinned to one row for each piece in each cube of 8 voxels.

    scan: uint8, z y x. corner: where the box starts. axis: rows of z, x, y down the middle of the roll. air, papyrus: their greys.
    Gives piece (its number), at (z y x in the whole scan) and turn (round the axis, unbroken along a piece).
    A cube with fewer than `least` bits of a piece is left out, and so is one where the piece's turn spans `spread` or more.
    say is told what was found. stage gets a stage's name and the stretch of the whole it covers, and gives what to tell how many tiles are done."""
    axis = np.asarray(axis, float)
    found = patches(scan, corner, axis, threads=threads, air=air, pap=papyrus, hold=True, far=stage("tiles searched", 0, 0.45))
    say(f"{len(found.n)} patches")
    joined = join(found)
    say(f"{joined.nface} pieces")
    return thinned(corner, axis, scan.shape[0], partial(finished, found, joined, far=stage("tiles finished", 0.5, 1)), least, spread)


@nb.njit(nogil=True, cache=True)
def counted(f, corner, middle):
    """The bits of one tile added up by piece and cube: keys in order, and for each how many, turn, z, y, x, least and most turn."""
    size = 1 << 16
    slots, keys, rows, n = np.full(size, -1), np.empty(size // 2, np.int64), np.empty((size // 2, 7)), 0
    at = np.empty(3)
    for r in f:
        if r["face"] < 0:
            continue
        z, y, x = r["z"], r["y"], r["x"]
        for i, v in enumerate((z, y, x)):
            at[i] = v + corner[i] + 0.5 - 4 * np.float32(np.float32(r["n"][i]) / np.float32(127))
        turn = r["turn"] + np.arctan2(y + corner[1] - middle[z, 0], x + corner[2] - middle[z, 1]) / (2 * np.pi)
        key = np.int64(r["face"])
        for v in at:
            key = (key << 12) + np.int64(v // CELL)
        spot = ((key * 0x9E3779B97F4A7C1) >> 20) & (size - 1)
        while slots[spot] >= 0 and keys[slots[spot]] != key:
            spot = (spot + 1) & (size - 1)
        k = slots[spot]
        if k < 0:
            k = slots[spot] = n
            keys[n], rows[n, :5], rows[n, 5], rows[n, 6] = key, 0, turn, turn
            n += 1
            if n == len(keys):  # half full: twice the room, and everything finds its slot again
                size *= 2
                keys, rows, slots = np.concatenate((keys, np.empty_like(keys))), np.concatenate((rows, np.empty_like(rows))), np.full(size, -1)
                for j in range(n):
                    spot = ((keys[j] * 0x9E3779B97F4A7C1) >> 20) & (size - 1)
                    while slots[spot] >= 0:
                        spot = (spot + 1) & (size - 1)
                    slots[spot] = j
        row = rows[k]
        row[0] += 1
        row[1] += turn
        for i in range(3):
            row[2 + i] += at[i]
        row[5], row[6] = min(row[5], turn), max(row[6], turn)
    order = np.argsort(keys[:n])
    return keys[:n][order], rows[:n][order]


def thinned(corner, axis, deep, tiles, least, spread):
    """tiles: a function that hands each tile's bits to the function it's given, several at once."""
    z = np.arange(deep) + float(corner[0])
    middle = np.stack([np.interp(z, axis[:, 0], axis[:, 2]), np.interp(z, axis[:, 0], axis[:, 1])], 1)
    found = list(tiles(lambda f: counted(f, np.array(corner, np.int64), middle)))
    if not found:
        return SimpleNamespace(piece=np.zeros(0, "i4"), at=np.zeros((0, 3), "f4"), turn=np.zeros(0, "f4"))
    keys, rows = (np.concatenate(v) for v in zip(*found))
    key, i = np.unique(keys, return_inverse=True)
    n, turn, *at = (np.bincount(i, v, len(key)) for v in rows.T[:5])
    low, high = np.full(len(key), 9e9), np.full(len(key), -9e9)
    np.minimum.at(low, i, rows[:, 5])
    np.maximum.at(high, i, rows[:, 6])
    keep = (n >= least) & (high - low < spread)
    return SimpleNamespace(piece=(key >> 36).astype("i4")[keep], at=(np.stack(at, 1) / n[:, None]).astype("f4")[keep], turn=(turn / n).astype("f4")[keep])
