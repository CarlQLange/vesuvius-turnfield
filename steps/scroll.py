"""A roll file for a scroll nobody has set up yet: its box, its middle line, its greys and the way it winds, all from the scan."""

import json
import re
import sys
from pathlib import Path

import numpy as np
from scipy.ndimage import gaussian_filter1d
from scipy.signal import find_peaks


HERE = Path(__file__).resolve().parent
CELL, SIDE = 8, 160


def bounds(scan, below, above):
    """The box round everything in the scan, from a level 8 times coarser, on whole lattice steps."""
    from turnfield.scan import Scan

    folder, level = scan.rstrip("/").rsplit("/", 1)
    small = Scan(f"{folder}/{int(level) + 3}")
    depth, height, width = small.shape
    first, last = (below or 0) // 8, min(depth, -(-above // 8) if above else depth)
    seen = [np.zeros(n, bool) for n in small.shape]
    for z in range(first, last, 128):
        on = small.box((z, 0, 0), (min(z + 128, last), height, width)) > 0
        for axis, others in enumerate(((1, 2), (0, 2), (0, 1))):
            seen[axis][z : z + len(on)] |= on.any(others) if axis == 0 else False
            if axis:
                seen[axis] |= on.any(others)
    lo, hi = (np.array(end) for end in zip(*((8 * i[0], 8 * (i[-1] + 1)) for i in map(np.flatnonzero, seen))))
    lo[0], hi[0] = max(lo[0], below or 0), min(hi[0], above or hi[0])
    lo = lo // CELL * CELL
    hi = np.maximum(hi, lo + SIDE)
    return lo.tolist(), (lo + (hi - lo) // CELL * CELL).tolist()


def greys(scan, lo, hi):
    """The two peaks of the scan's histogram, air and papyrus, from three thin slices across the roll."""
    from turnfield.scan import Scan

    count, scan = np.zeros(256), Scan(scan)
    for z in np.linspace(lo[0], hi[0] - 4, 5)[1:-1].astype(int):
        count += np.bincount(scan.box((z, *lo[1:]), (z + 4, *hi[1:])).ravel(), minlength=256)
    smooth = gaussian_filter1d(count[1:-1], 3)
    peaks, about = find_peaks(smooth, prominence=smooth.max() * 0.01)
    if len(peaks) < 2:
        sys.exit(f"the histogram has no two peaks, so give --air and --papyrus (peaks at {(peaks + 1).tolist()})")
    return sorted(float(p + 1) for p in peaks[np.argsort(about["prominences"])[-2:]])


def voxel(scan):
    """Micrometres at this level, from the scan's name and how many times it has been halved."""
    said = re.search(r"-([\d.]+)um", scan)
    return round(float(said[1]) * 2 ** int(scan.rstrip("/").rsplit("/", 1)[1]), 3) if said else sys.exit("the scan's name doesn't give its voxel size, so give --voxel-um")


def new(path, scan, below=None, above=None, box=None, winding=None, air=None, papyrus=None, voxel_um=None):
    from turnfield.middle import find_axis
    from turnfield.roll import Roll

    lo, hi = box or bounds(scan, below, above)
    print(f"box {lo} to {hi}", flush=True)
    axis = find_axis(scan, max(lo[0] - 256, 0), hi[0] + 256, every=1).round(1).tolist()
    print(f"middle line at {len(axis)} heights", flush=True)
    if air is None or papyrus is None:
        found = greys(scan, lo, hi)
        air, papyrus = found[0] if air is None else air, found[1] if papyrus is None else papyrus
    print(f"air {air:.0f}, papyrus {papyrus:.0f}", flush=True)
    roll = dict(scan=scan, lo=lo, hi=hi, axis=axis, winding=0, voxel_um=voxel_um or voxel(scan), air=air, papyrus=papyrus, air_below=(air + papyrus) / 2)
    if not winding:
        from turnfield.winding import find_winding

        winding, share = find_winding(Roll.of(roll))
        if not winding:
            sys.exit(f"can't tell which way it winds: {share:.0%} of walks went outwards. Give --winding 1 if the count grows as the angle from x to y grows, or -1")
        print(f"winds {winding:+d}: {share:.0%} of walks along the sheets ended further out", flush=True)
    path.parent.mkdir(exist_ok=True)
    path.write_text(json.dumps(roll | dict(winding=winding)))
    print(path)
