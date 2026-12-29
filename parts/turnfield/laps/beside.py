"""Which points lie near which: points sorted into boxes, so that a place looks only in the few boxes round it."""

import numpy as np

from .plate import fast

MIX = (73856093, 19349663, 83492791)


@fast
def boxed(points, side):
    """Points in order of the box they're in, and where each box's begin. Boxes share a list of slots: two in one slot only costs time."""
    slots = 1
    while slots < len(points) // 4 + 1:
        slots *= 2
    slot, starts = np.empty(len(points), np.int64), np.zeros(slots + 1, np.int64)
    for i in range(len(points)):
        x, y, z = int(np.floor(points[i, 0] / side)), int(np.floor(points[i, 1] / side)), int(np.floor(points[i, 2] / side))
        slot[i] = (x * MIX[0] ^ y * MIX[1] ^ z * MIX[2]) & (slots - 1)
        starts[slot[i] + 1] += 1
    starts = np.cumsum(starts)
    to, order, held = starts.copy(), np.empty(len(points), np.int64), np.empty((len(points), 3), np.float32)
    for i in range(len(points)):
        k = to[slot[i]]
        to[slot[i]] += 1
        order[k] = i
        held[k, 0], held[k, 1], held[k, 2] = points[i, 0], points[i, 1], points[i, 2]
    return starts, order, held


@fast
def search(starts, order, held, side, places, within, any):
    """The point nearest each place, or -1, and how far. within: how far to look, for each place. any: the first point found will do."""
    mask = len(starts) - 2
    out, far = np.full(len(places), -1, np.int64), np.full(len(places), np.inf, np.float32)
    last = -1
    for i in range(len(places)):
        x, y, z, r = places[i, 0], places[i, 1], places[i, 2], within[i]
        if not r > 0:
            continue
        best, found = np.float32(r * r), -1
        if last >= 0:  # places come in rows, so what was near the last one is a good first try
            d = (held[last, 0] - x) ** 2 + (held[last, 1] - y) ** 2 + (held[last, 2] - z) ** 2
            if d < best:
                best, found, r = d, last, np.sqrt(d)
                if any:
                    out[i], far[i] = order[found], r
                    continue
        for a in range(int(np.floor((x - r) / side)), int(np.floor((x + r) / side)) + 1):
            for b in range(int(np.floor((y - r) / side)), int(np.floor((y + r) / side)) + 1):
                for c in range(int(np.floor((z - r) / side)), int(np.floor((z + r) / side)) + 1):
                    p, q, s = max(a * side - x, x - (a + 1) * side, 0), max(b * side - y, y - (b + 1) * side, 0), max(c * side - z, z - (c + 1) * side, 0)
                    if p * p + q * q + s * s >= best:
                        continue
                    k = (a * MIX[0] ^ b * MIX[1] ^ c * MIX[2]) & mask
                    for e in range(starts[k], starts[k + 1]):
                        d = (held[e, 0] - x) ** 2 + (held[e, 1] - y) ** 2 + (held[e, 2] - z) ** 2
                        if d < best:
                            best, found = d, e
                    if any and found >= 0:
                        break
                if any and found >= 0:
                    break
            if any and found >= 0:
                break
        if found >= 0:
            out[i], far[i], last = order[found], np.sqrt(best), found
    return out, far


class Beside:
    """Points (n x 3) to look among. side: how wide a box is; about the distance most will be found at is quickest."""

    def __init__(self, points, side):
        self.side = float(side)
        self.boxes = boxed(np.ascontiguousarray(points, np.float32), self.side)

    def nearest(self, places, within, any=False):
        """For each place the nearest point's index and distance, or -1 and infinity. `within` is one number or one for each place."""
        within = np.broadcast_to(np.asarray(within, np.float32), len(places))
        return search(*self.boxes, self.side, np.ascontiguousarray(places, np.float32), np.ascontiguousarray(within), any)

    def near(self, places, within):
        """Whether any point is that near each place."""
        return self.nearest(places, within, any=True)[0] >= 0
