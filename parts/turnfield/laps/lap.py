"""One lap of the roll, from its numbered points to a flat sheet settled on the papyrus.

The sheet is fitted, laid out and tidied in overlapping bands that share one grid, then blended, so memory goes with
one lap and stays level however tall the scroll is."""

import json
import time

import cv2
import numpy as np
from scipy.ndimage import distance_transform_edt, gaussian_filter, label, map_coordinates

from . import points, tifxyz
from .fitting import bands, innermost, refitted
from .plate import fitted
from .page import laid_out, on_the_page, upright
from .grey import Grey
from .mend import STEP, evened, normals, spanned
from .scroll import folder
from .settle import settled

NODE = 10.0  # voxels between nodes of the grid the sheet is fitted on
PAST = 20.0  # voxels the sheet is fitted past its highest and lowest points, so that the page has papyrus right to its edge
REACH = 24.0  # the page is kept this far from the nearest traced point, in voxels
BRIDGE = 125.0  # holes are bridged where papyrus is this near on all sides
SMOOTH_MM, TIMES = 0.15, 4
FEWEST = 2000  # points a lap needs before a sheet is fitted to it


def drawn(scroll, xyz, turn, first, last, chosen=False):
    """Points to an even grid on the flat page, STEP voxels apart: the sheet's x y z, which nodes have papyrus near, and the turn there."""
    cx, cy = scroll.middle(xyz[:, 2])
    radius = np.hypot(xyz[:, 0] - cx, xyz[:, 1] - cy)
    low, high = xyz[:, 2].min() - PAST, xyz[:, 2].max() + PAST
    n, m = int((last - first) * 2 * np.pi * np.median(radius) / NODE) + 1, int((high - low) / NODE) + 1
    a, b = (turn - first) / (last - first) * (n - 1), (xyz[:, 2] - low) / (high - low) * (m - 1)
    radii = fitted(a, b, radius, n, m, (0.3, 0.05))
    angle = np.arctan2(xyz[:, 1] - cy, xyz[:, 0] - cx) / 2 / np.pi
    start = np.angle(np.exp(2j * np.pi * (angle + turn)).mean()) / 2 / np.pi
    heights = np.linspace(low, high, m)
    cx, cy = scroll.middle(heights)
    round_ = 2 * np.pi * (start - np.linspace(first, last, n))[:, None]
    sheet = np.stack([cx + radii * np.cos(round_), cy + radii * np.sin(round_), np.broadcast_to(heights, radii.shape)], -1)

    leaning = np.cross(np.gradient(sheet, axis=0), np.gradient(sheet, axis=1))[..., :2] * (sheet[..., :2] - np.stack([cx, cy], -1))
    outwards = np.sign(np.median(leaning.sum(-1)))  # 1 if the sheet's normal points away from the middle of the roll

    sheet, a, b, off, near = refitted(sheet, xyz, a, b, (1.0, 1.0))
    for _ in range(2):
        stray = np.zeros(len(off), bool) if chosen else ~innermost(outwards * off, a, b, *sheet.shape[:2])
        sheet, a, b, off, near = refitted(sheet, xyz, a, b, (0.3, 0.05), skip=stray)
    near &= ~stray
    close = near & (abs(off) < 4)
    n = len(sheet)
    have = np.zeros((n, m), bool)
    have[np.round(a[close]).astype(int), np.round(b[close]).astype(int)] = 1
    far = distance_transform_edt(~have) * NODE

    flat, stretch, torn = laid_out(sheet)
    usual = np.percentile(stretch[far <= REACH], [50, 95]).round(3).tolist()
    far = np.where(cv2.dilate(torn.astype("u1"), np.ones((3, 3), "u1")) > 0, 99.0, far)
    along = np.argsort(a[near])
    turns = np.interp(np.arange(n), a[near][along][::50], np.maximum.accumulate(gaussian_filter(turn[near][along].astype(float), 200))[::50])
    layers = np.concatenate([sheet, far[..., None], np.broadcast_to(turns[:, None], (n, m))[..., None]], -1)
    page = on_the_page(layers, upright(flat), STEP)
    about = dict(points=len(xyz), stray=round(float(stray.mean()), 3), points_within_4=round(float(close.mean()), 3), stretch=usual)
    return page[..., :3], page[..., 3] <= REACH, page[..., 4], about


def mended(sheet, on, grey):
    """Holes bridged and the depth settled along the papyrus layers: the sheet, its nodes, and which of them are bridges."""
    reach = BRIDGE / STEP
    pad = int(reach) + 2
    near = distance_transform_edt(~np.pad(on, pad)) <= reach
    holes = (distance_transform_edt(near) > reach)[pad:-pad, pad:-pad] & ~on
    piece, n = label(on | holes)
    use = ((np.bincount(piece.ravel()) > 400) & (np.arange(n + 1) > 0))[piece]
    on, holes = on & use, holes & use
    sheet, holes = spanned(np.where(on[..., None], np.nan_to_num(sheet), 0.0), on, holes)
    use = on | holes
    normal = normals(sheet, use)
    half = (slice(None, None, 2),) * 2
    depth = settled(grey, sheet[half].astype("f4"), normal[half].astype("f4"), use[half], on[half])
    depth = map_coordinates(depth, np.meshgrid(np.arange(on.shape[0]) / 2, np.arange(on.shape[1]) / 2, indexing="ij"), order=1, mode="nearest")
    return sheet + depth[..., None] * normal, use, holes


def tidied(scroll, sheet, on, grey, band=800, shared=80):
    """`mended` in strips of the page, blended, then smoothed. Returns the sheet, its nodes, and which of them are bridges."""
    total, weights, bridges = np.zeros(sheet.shape), np.zeros(on.shape), np.zeros(on.shape, bool)
    for start, end, weight in bands(len(on), band, shared):
        if on[start:end].sum() < 500:
            continue
        strip, use, holes = mended(sheet[start:end], on[start:end], grey)
        weight = weight[:, None] * use
        total[start:end] += strip * weight[..., None]
        weights[start:end] += weight
        bridges[start:end] |= holes
    use = weights > 1e-6
    rough = np.where(use[..., None], total / np.maximum(weights, 1e-9)[..., None], 0.0)
    bridges &= use
    smooth = evened(rough, use, SMOOTH_MM * 1000 / scroll.voxel_um / STEP, TIMES)
    smooth[~use] = np.nan
    return smooth, use, bridges


def draw(scroll, numbered, laps, lap, say=print, chosen=False):
    """Writes one lap as tifxyz, with the turn at each node and which nodes are bridges in more.npz, and numbers.json last. chosen: the points are already those of the lap's page, so no ply is picked here."""
    began = time.time()
    first, last = scroll.reach(lap)
    xyz, turns = points.between(numbered, first, last)
    if len(xyz) < FEWEST:
        return say(f"lap {lap} left out: only {len(xyz)} points of papyrus were traced on it", flush=True)
    sheet, on, turn, about = drawn(scroll, xyz, turns, first, last, chosen)
    fitted = time.time()
    side = scroll.roll.winding  # as seen from inside the roll
    sheet, on, turn = sheet[:, ::side].copy(), on[:, ::side].copy(), turn[:, ::side].copy()
    sheet, use, bridges = tidied(scroll, sheet, on, Grey(scroll))
    if not use.any():
        return say(f"lap {lap} left out: no piece of it is big enough to keep", flush=True)
    out = folder(laps, lap)
    tifxyz.write(out, scroll, sheet, STEP, f"{scroll.name}_w{lap:+03d}", use, voxel_um=scroll.voxel_um / scroll.finest, scan=scroll.scan_name)
    np.savez_compressed(out / "more.npz", turn=np.where(use, turn, np.nan).astype("f4"), filled=bridges)
    numbers = dict(
        lap=lap,
        smoothing_rounds=TIMES,
        **about,
        filled=round(float(bridges.sum() / use.sum()), 3),
        size_mm=[round(nodes * STEP * scroll.voxel_um / 1000, 1) for nodes in sheet.shape[1::-1]],
        covered=round(float(use.mean()), 3),
        area_cm2=round(float(use.sum() * (STEP * scroll.voxel_um / 1e4) ** 2), 1),
        seconds=[round(fitted - began), round(time.time() - fitted)],
    )
    (out / "numbers.json").write_text(json.dumps(numbers))
    say(f"lap {lap} drawn: {numbers['area_cm2']} cm2, {about['points_within_4']:.0%} of its points within 4 voxels", flush=True)
