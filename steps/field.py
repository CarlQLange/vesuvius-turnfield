"""A lap for every point, straight from the count by cells. A patch can be as long as a sheet's drift through its lap, so one lap for all of it is wrong at its ends."""
import json
from threading import Lock

import numpy as np


class Field:
    """turns: the folder cells.py left. Its field.json names the count beside OUT/turns."""

    def __init__(self, turns, winding):
        told = json.loads((turns / "field.json").read_text())
        self.turns, self.lo, self.middle, self.winding, self.lock = np.load(turns.resolve().parent.parent / told["field"], mmap_mode="r"), np.array(told["lo"]), told["middle"], winding, Lock()

    @classmethod
    def of(cls, turns, winding):
        """None for a count by patches."""
        return cls(turns, winding) if (turns / "field.json").exists() else None

    def whole(self, place, angle, otherwise):
        """The lap of points at place (z y x) whose unwound angle is known. Where the field says nothing, the patch's own."""
        from turnfield.steady import answer

        with self.lock:  # answer() has every processor to itself
            said = answer(self.turns, self.lo, place.astype(float)) - self.winding * angle - self.middle
        return np.where(np.isfinite(said), np.rint(np.nan_to_num(said)), otherwise).astype("i4")

    def drift(self, place, angle):
        """The count at places (z y x) with the angle taken off, not rounded: a lap, and how far through it."""
        from turnfield.steady import answer

        with self.lock:
            return answer(self.turns, self.lo, place.astype(float)) - self.winding * angle.astype(float) - self.middle
