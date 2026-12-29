"""The middle line of a roll from its scan: the place that sheets on every side of it face."""

import numpy as np
from scipy.ndimage import gaussian_filter
from scipy.signal import fftconvolve

from .scan import Scan

REACH, SHRINK, LOT = 1460, 4, 128  # how far a sheet votes, in voxels of the working level


def shrunk(a, n=SHRINK):
    h, w = (s // n * n for s in a.shape)
    return a[:h, :w].reshape(h // n, n, w // n, n).mean((1, 3))


def facing(planes):
    """Twice the angle the sheets face, as cosine and sine, short where they face no one way."""
    on = planes > 0
    flat = np.where(on, planes, np.percentile(planes[on][::50], 20)).astype("f4").mean(0)
    inside = gaussian_filter(on.all(0).astype("f4"), 1.5) > 0.95
    dy, dx = (gaussian_filter(flat, 1, order=o) for o in ((1, 0), (0, 1)))
    pooled = lambda v: gaussian_filter(shrunk(v * inside), 1)
    size = pooled(dy**2 + dx**2) + 1
    return pooled(dx**2 - dy**2) / size, pooled(2 * dx * dy) / size


def votes(planes, voxel):
    """How well sheets all round each place face it, near ones counting most."""
    c, s = facing(planes)
    n = REACH // (voxel * SHRINK)
    y, x = np.mgrid[-n : n + 1, -n : n + 1]
    far, way = np.hypot(y, x), np.arctan2(y, x)
    near = np.where((far <= n) & (far > 2), 1 / np.maximum(far, 3), 0)
    near /= near.sum()
    return fftconvolve(c, near * np.cos(2 * way), "same") + fftconvolve(s, near * np.sin(2 * way), "same")


def best(score, many=24, apart=8):
    """The places that score best, none within `apart` pixels of a better one: y, x and how far short of the best each falls."""
    score, found = score.copy(), []
    for _ in range(many):
        y, x = np.unravel_index(score.argmax(), score.shape)
        found.append((y, x, score[y, x]))
        score[max(y - apart, 0) : y + apart + 1, max(x - apart, 0) : x + apart + 1] = -np.inf
    y, x, s = np.array(found).T
    return np.c_[y, x], 1 - s / s[0]


def joined(heights, places, short, stiff=0.1):
    """One place a height, scoring well and not leaping about: a middle line can't jump across the roll and back."""
    total, came = short[0], []
    for k in range(1, len(heights)):
        leap = np.linalg.norm(places[k][:, None] - places[k - 1][None], axis=2) / (heights[k] - heights[k - 1])
        cost = total + stiff * leap
        came.append(cost.argmin(1))
        total = short[k] + cost.min(1)
    line = [int(total.argmin())]
    for back in reversed(came):
        line.append(int(back[line[-1]]))
    return np.array([p[i] for p, i in zip(places, reversed(line))])


def find_axis(place, lo, hi, every=6):
    """Rows of z, x, y. Reads one level coarser than the working level."""
    folder, level = place.rstrip("/").rsplit("/", 1)
    scan, heights, places, short = Scan(f"{folder}/{int(level) + 1}"), [], [], []
    for k in range(lo // (2 * LOT), (hi - 1) // (2 * LOT) + 1, every):
        middle = k * LOT + LOT // 2
        planes = scan.box((middle - 2, 0, 0), (middle + 2, *scan.shape[1:]))
        if (planes > 0).mean() < 0.01:
            continue
        spots, less = best(votes(planes, 2))
        heights.append(2 * middle)
        places.append((spots + 0.5) * SHRINK * 2)
        short.append(less)
    if not heights:
        return np.zeros((0, 3))
    y, x = joined(heights, places, short).T
    return np.c_[heights, x, y]
