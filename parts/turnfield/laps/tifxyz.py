"""Surfaces in the organisers' tifxyz form: x, y and z as float32 images, -1 where there is no surface."""

import json
from pathlib import Path

import numpy as np
import tifffile


def write(folder, scroll, sheet, spacing, name, mask, **more):
    """A sheet (rows x columns x 3, on the working side) whose neighbours are `spacing` voxels apart."""
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    sheet = scroll.there(sheet)
    on = np.isfinite(sheet).all(-1) & mask
    save(folder, np.where(on[..., None], sheet, -1).astype(np.float32))
    box = [sheet[on].min(0).tolist(), sheet[on].max(0).tolist()]
    meta = dict(format="tifxyz", type="seg", uuid=name, scale=[1 / (spacing * scroll.finest)] * 2, bbox=box, **more)
    (folder / "meta.json").write_text(json.dumps(meta, indent=1))


def save(folder, images):
    for image, c in zip(np.moveaxis(images, -1, 0), "xyz"):
        tifffile.imwrite(Path(folder) / f"{c}.tif", image, compression="zlib")


def images(folder):
    """x, y and z just as they were written, rows x columns x 3."""
    return np.stack([tifffile.imread(Path(folder) / f"{c}.tif") for c in "xyz"], -1)


def read(folder, scroll):
    """A sheet on the working side, not a number where there is none."""
    sheet = images(folder)
    return scroll.here(np.where(sheet[..., 2:] > 0, sheet, np.nan))
