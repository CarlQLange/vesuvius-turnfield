"""The way a roll winds, from the scan alone: walk along the sheets once round the middle, and see whether you come back further out or further in."""

import numba as nb
import numpy as np
from scipy.ndimage import gaussian_filter

from .directions import CELL, air_in, lines, products, strongest
from .scan import Scan

WIDE, TALL, MARGIN, STEP = 1536, 32, 32, 2.0  # voxels
SURE, LOOPS = 0.1, 400  # how far from half the share going outwards must be, and of how many closed loops


@nb.njit(parallel=True, fastmath=True)
def once_round(starts, ways, middle, sense):
    """From each y, x one turn round the middle along the sheets. How much further out it ends, for the angle from x to y growing; not a number if it got lost."""
    out = np.full(len(starts), np.nan)
    for i in nb.prange(len(starts)):
        y, x = starts[i]
        y0, x0 = y - middle[0], x - middle[1]
        first = far = np.hypot(y0, x0)
        angle, passed, lost = np.arctan2(y0, x0), 0.0, 0
        hy, hx = sense * x0 / first, -sense * y0 / first
        for _ in range(int(20 * first / STEP)):
            b, c = int(np.floor(y / CELL - 0.5)), int(np.floor(x / CELL - 0.5))
            if b < 0 or c < 0 or b + 1 >= ways.shape[0] or c + 1 >= ways.shape[1] or far < 30 or lost > 20:
                break
            ty = tx = 0.0
            for u in (0, 1):
                for v in (0, 1):
                    p, q = ways[b + u, c + v, 1], ways[b + u, c + v, 2]
                    size = np.sqrt(p * p + q * q)
                    if size < 0.5:
                        continue
                    share = (1 - abs(y / CELL - 0.5 - b - u)) * (1 - abs(x / CELL - 0.5 - c - v)) / size
                    if p * hx - q * hy < 0:
                        share = -share
                    ty, tx = ty - share * q, tx + share * p
            size = np.hypot(ty, tx)
            if size > 0.5 and (ty * hy + tx * hx) / size > 0.7:
                hy, hx, lost = ty / size, tx / size, 0
            else:
                lost += 1
            y, x = y + STEP * hy, x + STEP * hx
            far = np.hypot(y - middle[0], x - middle[1])
            now = np.arctan2(y - middle[0], x - middle[1])
            passed += (now - angle + np.pi) % (2 * np.pi) - np.pi
            angle = now
            if abs(passed) >= 2 * np.pi:
                out[i] = (far - first) * np.sign(passed)
                break
    return out


def outward(roll, z, tries=8000):
    """What walks at one height gained. The scan is taken as wide as it takes, whatever the roll's box."""
    centre = np.array([float(v) for v in roll.middle(z)])
    scan = Scan(roll.scan)
    lo = np.maximum(centre - WIDE // 2, 0).astype(int) // CELL * CELL
    hi = np.minimum(centre + WIDE // 2, scan.shape[1:]).astype(int) // CELL * CELL
    low = max(int(z) - TALL // 2 - MARGIN, 0) // CELL * CELL
    planes = scan.box((low, *lo), (low + TALL + 2 * MARGIN, *hi))
    ways = strongest(np.stack([gaussian_filter(j, 2, truncate=3) for j in products(planes, air_in(planes), *lines())]))
    rng = np.random.default_rng(0)
    turn, far = rng.uniform(0, 2 * np.pi, tries), rng.uniform(60, min(hi - lo) / 2, tries)
    starts = centre - lo + far[:, None] * np.c_[np.sin(turn), np.cos(turn)]
    return np.concatenate([once_round(starts, ways[len(ways) // 2].astype("f4"), centre - lo, sense) for sense in (1.0, -1.0)])


def find_winding(roll, say=print, heights=5):
    """+1 if the count grows as the angle from x to y grows, -1 if it falls, 0 if this can't tell. And the share of walks that went outwards."""
    gained = []
    for z in np.linspace(roll.lo[0], roll.hi[0], heights + 2)[1:-1]:
        d = outward(roll, z)
        gained.append(d[np.isfinite(d)])
        say(f"height {z:.0f}: {len(gained[-1])} walks got round, {np.mean(gained[-1] > 0) if len(gained[-1]) else 0:.0%} outwards", flush=True)
    gained = np.concatenate(gained)
    share = float(np.mean(gained > 0)) if len(gained) else 0.5
    return (int(np.sign(share - 0.5)) if len(gained) >= LOOPS and abs(share - 0.5) >= SURE else 0), share
