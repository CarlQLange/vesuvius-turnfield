"""Sizes the reading and the count share. On their own, so that counting needn't load torch."""

import numpy as np

SIDE, CELL, STEP = 160, 8, 80
MULTIPLES = 0.5 * 4 ** (np.arange(33) / 32)


def starts(lo, hi, step=STEP):
    """Where the blocks start along one axis, with a last one flush with the end."""
    at = list(range(lo, hi - SIDE + 1, step))
    return at + [hi - SIDE] if at[-1] < hi - SIDE else at
