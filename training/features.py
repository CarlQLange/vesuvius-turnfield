"""Which way is outward across a block's sheets."""
import numba
import numpy as np

SIDE, CELL = 160, 8


@numba.njit(cache=True, nogil=True)
def slopes(planes, every=8):
    """Products of the brightness slopes (zz, yy, xx, zy, zx, yx), summed over the papyrus of each 8-voxel cell of the layer."""
    depth, height, width = planes.shape
    sums = np.zeros((6, height // CELL, width // CELL))
    for z in range(every // 2, depth - 1, every):
        for y in range(1, height - 1):
            for x in range(1, width - 1):
                if not planes[z, y, x]:
                    continue
                a, b = np.int64(planes[z - 1, y, x]), np.int64(planes[z + 1, y, x])
                c, d = np.int64(planes[z, y - 1, x]), np.int64(planes[z, y + 1, x])
                e, f = np.int64(planes[z, y, x - 1]), np.int64(planes[z, y, x + 1])
                if a and b and c and d and e and f:
                    gz, gy, gx, i, j = b - a, d - c, f - e, y // CELL, x // CELL
                    sums[0, i, j] += gz * gz
                    sums[1, i, j] += gy * gy
                    sums[2, i, j] += gx * gx
                    sums[3, i, j] += gz * gy
                    sums[4, i, j] += gz * gx
                    sums[5, i, j] += gy * gx
    return sums


def facing(blocks, centres, roll, plain=0.35, rounds=30):
    """The way across each block's sheets, outward. As the pipeline does it, but asking only the other blocks given."""
    away = np.stack([c[1:] - np.array(roll.middle(c[0])) for c in centres])
    away /= np.linalg.norm(away, axis=1, keepdims=True) + 1e-9
    zz, yy, xx, zy, zx, yx = np.array([slopes(b).sum((1, 2)) for b in blocks]).T
    way = np.linalg.eigh(np.stack([zz, zy, zx, zy, yy, yx, zx, yx, xx], -1).reshape(-1, 3, 3))[1][..., 2]
    clear = (way[:, 1:] * away).sum(1)
    sign = np.where(clear < 0, -1.0, 1.0)
    unsure = np.flatnonzero(np.abs(clear) < plain)
    near = [np.flatnonzero((np.abs(centres - centres[i]).max(1) <= SIDE) & (np.arange(len(centres)) != i)) for i in unsure]
    for _ in range(rounds):
        pull = np.array([way[i] @ (sign[j, None] * way[j]).sum(0) for i, j in zip(unsure, near)])
        sign[unsure] = np.where(pull + clear[unsure] < 0, -1.0, 1.0)
    return sign[:, None] * way
