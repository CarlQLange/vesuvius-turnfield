"""What the papyrus looks like along each lap: the scan's grey on the drawn surface, one picture a lap, and all of them on one sheet."""

import json
from pathlib import Path

import cv2
import numpy as np
import tifffile

from .laps import tifxyz
from .laps.grey import Grey
from .laps.mend import across

ACROSS = 1024  # a picture is sampled in tiles of this many pixels
EDGE = 2  # points of the surface beyond a tile
SHEET = 3000  # pixels across the sheet of all laps


def finer(images, shape):
    return cv2.resize(images, shape[::-1], interpolation=cv2.INTER_LINEAR)


def picture(folder, scroll, grey, deep):
    """The mean grey over `deep` voxels either side of the sheet, a pixel to a voxel. Nought where there's no sheet. Made a tile at a time, as a lap can be a scroll tall."""
    sheet = tifxyz.read(folder, scroll).astype("f4")
    step = round(1 / json.loads((Path(folder) / "meta.json").read_text())["scale"][0] / scroll.finest)
    there = np.isfinite(sheet[..., 0])
    out = across(sheet[::-1])[::-1]
    good = (there & np.isfinite(out).all(-1)).astype("f4")
    sheet, out = np.where(there[..., None], sheet, 0), np.where(good[..., None] > 0, out, 0)
    found, tile = np.zeros([n * step for n in there.shape], "f4"), max(ACROSS // step, 1)
    for corner in np.ndindex(*(-(-n // tile) for n in there.shape)):
        lo = [c * tile for c in corner]
        hi = [min(a + tile, n) for a, n in zip(lo, there.shape)]
        wide = tuple(slice(max(a - EDGE, 0), b + EDGE) for a, b in zip(lo, hi))  # so a tile's rim comes out as if there were no tiles
        if not good[wide].any():
            continue
        inner = tuple(slice((a - w.start) * step, (b - w.start) * step) for a, b, w in zip(lo, hi, wide))
        larger = lambda v: finer(v[wide], tuple(n * step for n in good[wide].shape))[inner]
        on = larger(good) > 0.999
        if on.any():
            here = found[lo[0] * step : hi[0] * step, lo[1] * step : hi[1] * step]
            here[on] = grey.through(larger(sheet)[on], larger(out)[on], -deep, deep).mean(1, dtype="f4")
    return found


def shown(found):
    """Stretched from the darkest hundredth to the brightest, as nobody wants to look at the scan's own greys."""
    on = found > 0
    if not on.any():
        return found.astype("u1")
    low, high = np.percentile(found[on][:: max(1, on.sum() // 1_000_000)], [1, 99])
    return np.where(on, np.clip((found - low) / max(high - low, 1) * 254 + 1, 1, 255), 0).astype("u1")


def tinted(found, sure):
    """The picture in colour, from red where the confidence is nought, through amber at a half, to plain grey at one."""
    sure = cv2.resize(sure.astype("f4"), found.shape[::-1], interpolation=cv2.INTER_LINEAR)
    share = np.stack([np.interp(sure, (0, 0.5, 1), c) for c in ((0.3, 0.3, 1), (0.3, 0.75, 1), (1, 1, 1))], -1)  # blue, green, red
    return (found[..., None] * share).astype("u1")


def row(name, found, columns):
    """A lap's strip of the sheet of all laps, under its name."""
    out = np.zeros((found.shape[0] + 30, columns, found.shape[2]), "u1")
    out[30:, : found.shape[1]] = found[:, :columns]
    cv2.putText(out, name, (4, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255,) * found.shape[2], 1, cv2.LINE_AA)
    return out


def widest(names, scroll, laps):
    """How many pixels across the widest lap's picture is."""
    across = lambda folder: tifffile.TiffFile(folder / "z.tif").pages[0].shape[1] * round(1 / json.loads((folder / "meta.json").read_text())["scale"][0] / scroll.finest)
    return max(across(Path(laps) / name) for name in names)


def draw(name, scroll, laps, out, deep, most, sure=None):
    """Writes a lap's picture. Returns its strips for the sheets of all laps, plain and coloured by confidence. most: the widest lap's pixels."""
    file = Path(out) / f"{name}.png"
    if file.exists():
        found = cv2.imread(str(file), cv2.IMREAD_GRAYSCALE)
    else:
        found, half = shown(picture(Path(laps) / name, scroll, Grey(scroll), deep)), file.with_suffix(".part.png")
        cv2.imwrite(str(half), found)
        half.replace(file)
    scale = min(1, SHEET / most)
    found, columns = cv2.resize(found, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA), max(min(most, SHEET), 60)
    coloured = tinted(found, tifffile.imread(Path(sure) / name / "confidence.tif").clip(0, 1)) if sure else None
    return row(name, found[..., None], columns), None if coloured is None else row(name, coloured, columns)


def together(rows, file):
    """Every lap under the one before it, from the middle of the roll outwards, all at one scale."""
    cv2.imwrite(str(file), np.concatenate(rows), [cv2.IMWRITE_PNG_COMPRESSION, 1])
