"""What has to be known about a roll before it is read, kept in one small file."""

import json
from dataclasses import dataclass, replace
from pathlib import Path

import numpy as np


@dataclass(frozen=True)
class Roll:
    scan: str  # a level of about 9.6 um
    lo: tuple  # z, y, x
    hi: tuple
    axis: np.ndarray  # rows of z, x, y along the middle of the roll
    winding: int  # +1 if the count grows as the angle from x to y grows, -1 if it falls, 0 if not known
    cuts: tuple = ()  # the sections to solve, bottom to top, if they were chosen by hand

    @classmethod
    def load(cls, path):
        return cls.of(json.loads(Path(path).read_text()))

    @classmethod
    def of(cls, spec):
        cuts = tuple(cls.of({**spec, "sections": [], **cut}) for cut in spec.get("sections", []))
        lo, hi = (cls.hull(cuts) if cuts else (spec["lo"], spec["hi"]))
        return cls(spec["scan"] if "scan" in spec else spec["vol"], tuple(lo), tuple(hi), np.array(spec["axis"], float), int(spec.get("winding", 0)), cuts)

    @staticmethod
    def hull(rolls):
        return np.min([r.lo for r in rolls], 0).tolist(), np.max([r.hi for r in rolls], 0).tolist()

    def wound(self, winding):
        return replace(self, winding=winding, cuts=tuple(c.wound(winding) for c in self.cuts))

    def between(self, low, high):
        """The part from one height to another."""
        return replace(self, lo=(low, *self.lo[1:]), hi=(high, *self.hi[1:]))

    def middle(self, z):
        """y and x of the axis at height z."""
        return np.interp(z, self.axis[:, 0], self.axis[:, 2]), np.interp(z, self.axis[:, 0], self.axis[:, 1])

    def angle(self, z, y, x):
        """In turns."""
        cy, cx = self.middle(z)
        return np.arctan2(y - cy, x - cx) / (2 * np.pi)
