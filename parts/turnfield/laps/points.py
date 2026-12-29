"""Numbered points, kept slab by slab in order of turn, so that a lap reads only its own."""

from pathlib import Path

import numpy as np


def save(folder, slab, xyz, turn):
    np.save(Path(folder) / f"{slab}.xyz.npy", xyz)
    np.save(Path(folder) / f"{slab}.s.npy", turn)


def between(folder, first, last):
    """x y z and turn of every point from one turn to another."""
    xyz, turn = [], []
    for file in sorted(Path(folder).glob("*.s.npy")):
        turns = np.load(file, mmap_mode="r")
        a, b = np.searchsorted(turns, np.array([first, last], turns.dtype))  # in the file's own type, or all of it is read and turned into another
        xyz.append(np.load(file.with_name(file.name.replace(".s.npy", ".xyz.npy")), mmap_mode="r")[a:b].astype(float))
        turn.append(turns[a:b].astype(float))
    return np.concatenate(xyz), np.concatenate(turn)


def heights(folder):
    """The lowest and highest slice with points."""
    files = sorted(Path(folder).glob("*.xyz.npy"), key=lambda file: int(file.name.split(".")[0]))
    levels = [level for level in (np.load(file, mmap_mode="r")[:, 2] for file in files) if len(level)]
    return [levels[0].astype(float).min(), levels[-1].astype(float).max()]
