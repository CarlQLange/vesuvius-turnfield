"""What drawing the laps has to know about one scroll: the roll that was counted, and what differs from scan to scan."""

from dataclasses import dataclass
from functools import cached_property
from pathlib import Path

import numpy as np

from ..roll import Roll
from ..scan import Scan

SLAB, SHARED = 256, 40  # slices in a slab of tracing, and in what it shares with the next


@dataclass(frozen=True)
class Scroll:
    roll: Roll
    name: str  # written into the surfaces
    voxel_um: float  # at the level that was counted
    air_below: float  # grey level under which a place is air
    rim: float = 0  # points this close to the masked outside are the container's wall
    offset: int = 0  # whole turns taken off the count to name the laps
    wide_from: int = 10**6  # laps from this one out are drawn a little past their ends, as few points are left there
    kept: Path | None = None  # where pieces of scan stay once fetched, if anywhere
    cut: tuple = ()  # (name, lo, hi) of the slabs, if they aren't cut from the roll's box

    def __post_init__(self):
        if self.roll.winding not in (1, -1):
            raise ValueError("the roll file must say which way the roll winds: winding 1 or -1")

    @cached_property
    def slabs(self):
        """The overlapping boxes the scan is traced in, by name, from the bottom up."""
        if self.cut:
            return {str(name): (lo, hi) for name, lo, hi in sorted(self.cut, key=lambda slab: slab[1][0])}
        (z0, y0, x0), (z1, y1, x1) = self.roll.lo, self.roll.hi
        return {str(z): ([z, y0, x0], [min(z + SLAB, z1), y1, x1]) for z in range(z0, z1 - SHARED, SLAB - SHARED)}

    @cached_property
    def place(self):
        return Scan(self.roll.scan).place.rstrip("/")

    @property
    def level(self):
        return int(self.place.rsplit("/", 1)[1])

    @property
    def coarser(self):
        """The scan with voxels four times the size."""
        return f"{self.place.rsplit('/', 1)[0]}/{self.level + 2}"

    @property
    def scan_name(self):
        return Path(self.place).parent.name.split("-")[0]

    @property
    def finest(self):
        """How many voxels of the finest level lie along one of ours. Files are in voxels of the finest level."""
        return 2**self.level

    @property
    def shift(self):
        return (self.finest - 1) / 2

    @property
    def width(self):
        return max(hi[2] for _, hi in self.slabs.values())

    def mirror(self, places):
        """x y z to the working side and back again.

        Everything is drawn as if the count falls as the angle from x to y grows.
        A roll wound the other way is worked on in a mirror, x for width - x, and turned back when it is written."""
        if self.roll.winding == -1:
            return places
        places = np.array(places)
        places[..., 0] = self.width - places[..., 0]
        return places

    def here(self, written):
        """A file's x y z to the working side. Bare places stay below zero, or not a number."""
        places = (written - self.shift) / self.finest
        return np.where(places[..., 2:] > 0, self.mirror(places), places)

    def there(self, places):
        return self.mirror(places) * self.finest + self.shift

    @cached_property
    def axis(self):
        """Rows of z, x, y along the middle of the roll, on the working side."""
        return np.array([(z, self.width - x if self.roll.winding == 1 else x, y) for z, x, y in self.roll.axis.tolist()], float)

    def middle(self, z):
        """x and y of the axis at height z, on the working side."""
        return np.interp(z, self.axis[:, 0], self.axis[:, 1]), np.interp(z, self.axis[:, 0], self.axis[:, 2])

    def reach(self, lap):
        """The turns a lap is drawn from."""
        edge = 0.06 if lap >= self.wide_from else 0.01
        return lap - edge, lap + 1 + edge


def folder(laps, lap):
    return Path(laps) / f"w{lap:+03d}"
