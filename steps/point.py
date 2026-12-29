"""An example for docs/embeddings.md: the network's numbers at every second voxel of one block of papyrus.

    python steps/point.py"""
import sys
from pathlib import Path

import numpy as np
import torch

HERE = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(HERE / "parts"), str(HERE / "steps")]
from points import fitting, record
from turnfield.scan import Scan

corner, side = np.array([6040, 1880, 2040]), 160  # z, y, x in the scan's voxels
middle = np.array([1932, 1796])  # of the roll, y and x at this height, from roll.json
scan = Scan("PHerc1667/volumes/20251217075048-2.399um-0.2m-78keV-masked.zarr/2")
block = torch.from_numpy(scan.box(corner, corner + side).astype("f4"))
some = block > 0
block = torch.where(some, (block - block[some].mean()) / (block[some].std() + 1), -2.0)

out = corner[1:] + side / 2 - middle
out = np.r_[0, out / np.hypot(*out)]  # the way outward, z, y, x
line = (torch.arange(side) + 0.5 - side / 2) / 80
ramp = line[:, None, None] * out[0] + line[None, :, None] * out[1] + line[None, None] * out[2]

net = fitting(torch.load(HERE / "network.pt", map_location="cpu", weights_only=True)).eval()
with torch.inference_mode():
    point = record(net, block[None, None], ramp.float()[None, None])[0]
print("numbers", *point[:192].shape, " across", *point[192:195].shape, " voxels", *point[195:].shape)
