"""Small repairs to a sheet drawn on its flat page: holes bridged, the way it faces, a light smoothing."""

import cv2
import numpy as np
import scipy.sparse as sp
from scipy.ndimage import label
from scipy.sparse.linalg import splu

from .plate import fast

STEP = 4.0  # voxels between neighbours on the page


def bridged(sheet, on, holes):
    """The sheet with its holes filled as a thin plate would fill them, from the nodes round them."""
    beside = cv2.dilate(holes.astype("u1"), np.ones((5, 5), "u1")) > 0  # no further node bends with a hole
    known = on & beside
    I, k = -np.ones(on.shape, np.int32), int(holes.sum())
    I[holes] = np.arange(k)
    I[known] = np.arange(k, k + known.sum())
    rows, columns, values, count = [], [], [], 0

    def bends(nodes, weights):
        nonlocal count
        least, most = np.minimum.reduce(nodes), np.minimum.reduce([np.where(node < 0, k, node) for node in nodes])
        whole = (least >= 0) & (most < k)
        n = int(whole.sum())
        rows.extend([np.arange(count, count + n)] * len(nodes))
        columns.extend(node[whole] for node in nodes)
        values.extend(np.full(n, weight) for weight in weights)
        count += n

    bends((I[:-2], I[1:-1], I[2:]), (1.0, -2.0, 1.0))
    bends((I[:, :-2], I[:, 1:-1], I[:, 2:]), (1.0, -2.0, 1.0))
    bends((I[:-1, :-1], I[1:, :-1], I[:-1, 1:], I[1:, 1:]), (1.4, -1.4, -1.4, 1.4))
    D = sp.csc_matrix((np.concatenate(values), (np.concatenate(rows), np.concatenate(columns))), (count, k + int(known.sum())))
    free, fixed = D[:, :k], D[:, k:]
    factor = splu((free.T @ free + 1e-8 * sp.eye(k)).tocsc(), permc_spec="MMD_AT_PLUS_A", options=dict(SymmetricMode=True), diag_pivot_thresh=0.0)
    middle = sheet[on].mean(0)
    out = sheet.copy()
    out[holes] = factor.solve(-(free.T @ (fixed @ (sheet[known] - middle)))) + middle
    return out


def spanned(sheet, on, holes, most=2.0, tries=4):
    """Bridges the holes, then drops bridges stretched past `most` times the page's own spacing:
    a hole open to the edge lets the plate swing far off the roll. Returns the sheet and the holes that stay bridged."""
    for attempt in range(tries):
        if not holes.any():
            break
        filled, use, stretched = bridged(sheet, on, holes), on | holes, np.zeros(on.shape, bool)
        for axis in (0, 1):
            a, b = (tuple(slice(*ends) if i == axis else slice(None) for i in (0, 1)) for ends in ((None, -1), (1, None)))
            far = use[a] & use[b] & (np.linalg.norm(filled[a] - filled[b], axis=-1) > most * STEP)
            stretched[a] |= far
            stretched[b] |= far
        stretched &= holes
        if attempt == tries - 1 or not stretched.any():
            sheet = filled
            holes &= ~stretched
            break
        holes &= ~cv2.dilate(stretched.astype("u1"), np.ones((5, 5), "u1")).astype(bool)
        patch, _ = label(holes)
        holes &= np.isin(patch, np.unique(patch[cv2.dilate(on.astype("u1"), np.ones((3, 3), "u1")) > 0]))
    return sheet, holes


def blurred(image, spread):
    """A Gaussian blur, out to four times its spread, mirrored at the edges."""
    side = 2 * int(4 * spread + 0.5) + 1
    return cv2.GaussianBlur(image, (side, side), spread, borderType=cv2.BORDER_REFLECT).reshape(image.shape)


@fast
def across(soft):
    """The unit direction square to a sheet at each node."""
    n, m = soft.shape[:2]
    out = np.empty((n, m, 3), np.float32)
    for i in range(n):
        a, b = max(i - 1, 0), min(i + 1, n - 1)
        for j in range(m):
            c, d = max(j - 1, 0), min(j + 1, m - 1)
            ux, uy, uz = soft[b, j, 0] - soft[a, j, 0], soft[b, j, 1] - soft[a, j, 1], soft[b, j, 2] - soft[a, j, 2]
            vx, vy, vz = soft[i, d, 0] - soft[i, c, 0], soft[i, d, 1] - soft[i, c, 1], soft[i, d, 2] - soft[i, c, 2]
            x, y, z = uy * vz - uz * vy, uz * vx - ux * vz, ux * vy - uy * vx
            e = 1 / max(np.sqrt(x * x + y * y + z * z), np.float32(1e-9))
            out[i, j, 0], out[i, j, 1], out[i, j, 2] = x * e, y * e, z * e
    return out


def normals(sheet, use, spread=7.5):
    """Which way the sheet faces at every node, from the sheet blurred."""
    soft = blurred(np.where(use[..., None], sheet - sheet[use].mean(0), 0).astype("f4"), spread)
    return across(soft / np.maximum(blurred(use.astype("f4"), spread), 1e-3)[..., None])


def evened(sheet, use, spread, times=1):
    """A light smoothing over `spread` nodes. Once is a plain Gaussian, which pulls a sheet off its papyrus at sharp bends;
    repeating it on what it took away keeps the bends."""
    covered, middle, on = np.maximum(blurred(use.astype("f4"), spread), 1e-6)[..., None], sheet[use].mean(0), use[..., None]
    rough = np.where(on, sheet - middle, 0).astype("f4")
    smooth = np.zeros_like(rough)
    for _ in range(times):
        smooth += blurred(np.where(on, rough - smooth, np.float32(0)), spread) / covered
    return smooth.astype(float) + middle
