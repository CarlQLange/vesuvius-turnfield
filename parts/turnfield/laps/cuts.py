"""Cuts from drawn laps what shouldn't be there: papyrus drawn twice, sheet over air, sheet on another lap, loose scraps.

more.npz says which nodes went, and why: `gave_way`, `air` and `scrap`."""

import json
import shutil

import numpy as np
from scipy.ndimage import binary_dilation, label, uniform_filter
from scipy.spatial import cKDTree

from . import points, tifxyz
from .beside import Beside
from .grey import Grey, tiles
from .mend import STEP, normals
from .scroll import folder

NEAR, LEAST = 4.0, 6  # voxels within which two laps are on the same papyrus, and the fewest nodes worth settling
BOX = 16.0  # voxels along the side of the boxes points are sorted into to look for the nearest
FAR = 10.0  # voxels from a lap's own points past which its sheet is doubted
PATCH, CRUMB = 680, 400  # nodes: 1 mm2 at 9.6 um, and what is too small to keep by itself
MOST, SLACK, SMALL = 1.6, 25, 20000  # how far out of place a loose piece may be, and the nodes past which it stays anyway


def sizes(mask, structure=None):
    """The number of nodes in each node's patch. Nought off the mask."""
    patch, _ = label(mask, structure)
    count = np.bincount(patch.ravel())
    count[0] = 0
    return count[patch]


def contested(scroll, numbered, drawn, lap):
    """What laps `lap` - 1 and `lap` each give up where they lie within NEAR voxels of each other, and a note of it.

    A patch goes to the lap that owns more of the traced points there."""
    read = lambda k: (tifxyz.read(folder(drawn, k), scroll), np.load(folder(drawn, k) / "more.npz")["turn"])
    (inner, inner_turn), (outer, outer_turn) = read(lap - 1), read(lap)
    on_inner, on_outer = inner[..., 0] > 0, outer[..., 0] > 0
    inner_gives, outer_gives = np.zeros(on_inner.shape, bool), np.zeros(on_outer.shape, bool)
    nearest, distance = Beside(inner[on_inner], BOX).nearest(outer[on_outer], NEAR + 1)
    found = nearest >= 0
    another = np.zeros(len(distance), bool)
    another[found] = abs(outer_turn[on_outer][found] - inner_turn[on_inner][nearest[found]]) > 0.5
    hit = np.zeros(on_outer.shape, bool)
    hit[on_outer] = (distance < NEAR) & another
    patch, n = label(binary_dilation(hit, iterations=2))
    size = np.bincount(patch[hit], minlength=n + 1)
    big, lost = np.flatnonzero(size >= LEAST), [0, 0]
    if len(big):
        xyz, turn = points.between(numbered, lap - 1.08, lap + 1.08)
        beside = Beside(outer[hit], BOX).near(xyz, 5.01)
        xyz, turn = xyz[beside], turn.astype("f4")[beside]
        traced = cKDTree(xyz)
        where = np.flatnonzero(hit.ravel())
        where = where[np.argsort(patch.ravel()[where], kind="stable")]
        ends, seen, tree = np.cumsum(size[1:]), np.flatnonzero(on_inner.ravel()), None
        for j in big:
            nodes = where[ends[j - 1] - size[j] : ends[j - 1]]
            places, here = outer.reshape(-1, 3)[nodes], outer_turn.ravel()[nodes].mean()
            by = np.unique(np.concatenate(traced.query_ball_point(places, 5.0)).astype(int))
            if (abs(turn[by] - here) < 0.4).sum() >= (abs(turn[by] - here + 1) < 0.4).sum():
                tree = tree or cKDTree(inner[on_inner])
                under = seen[np.unique(np.concatenate(tree.query_ball_point(places, NEAR)).astype(int))]
                under = under[abs(inner_turn.ravel()[under] - here) > 0.5]
                inner_gives.ravel()[under] = 1
                lost[0] += len(under)
            else:
                outer_gives.ravel()[nodes] = 1
                lost[1] += len(nodes)
    return inner_gives, outer_gives, dict(pair=[lap - 1, lap], share=round(float(hit.sum() / on_outer.sum()), 4), blanked=lost)


def given_up(laps, verdicts):
    """What each lap gives up to its neighbours on both sides, from what `contested` said of each lap and the one before."""
    gone = {}
    for lap, (inner_gives, outer_gives, _) in zip(laps, verdicts):
        for k, gives in ((lap - 1, inner_gives), (lap, outer_gives)):
            gone[k] = gone[k] | gives if k in gone else gives
    return gone


class Lap:
    """A drawn lap being cut: its sheet as written and on the working side, and which cut took which nodes. Saved once, when all of them are done."""

    def __init__(self, scroll, numbered, drawn, lap, gone=None):
        source = folder(drawn, lap)
        self.scroll, self.numbered, self.lap, self.source = scroll, numbered, lap, source
        self.images, self.more = tifxyz.images(source), dict(np.load(source / "more.npz"))
        self.numbers = json.loads((source / "numbers.json").read_text())
        self.take(np.zeros(self.more["turn"].shape, bool) if gone is None else gone, "gave_way")
        self.sheet = scroll.here(np.where(self.images[..., 2:] > 0, self.images, np.nan))

    @property
    def use(self):
        return self.images[..., 2] > 0

    def take(self, gone, layer):
        """Takes nodes out, and says so in the layer named."""
        self.images[gone] = -1
        self.more["turn"][gone] = np.nan
        self.more["filled"] &= ~gone
        self.more[layer] = self.more.get(layer, False) | gone

    def save(self, out):
        to = folder(out, self.lap)
        to.mkdir(parents=True, exist_ok=True)
        tifxyz.save(to, self.images)
        np.savez_compressed(to / "more.npz", **self.more)
        (to / "numbers.json").write_text(json.dumps(self.numbers))
        shutil.copy(self.source / "meta.json", to)


def finished(scroll, numbered, drawn, out, lap, gone):
    """Writes a drawn lap less what it gave up to its neighbours, and what lies over air, on another lap or in loose scraps."""
    it = Lap(scroll, numbered, drawn, lap, gone)
    over_air(it)
    on_another_lap(it)
    scraps(it)
    it.save(out)


def twice(image, shape):
    """An image of every other node, back at full size."""
    return np.repeat(np.repeat(image, 2, 0), 2, 1)[: shape[0], : shape[1]]


def brightest(grey, sheet, normal, look):
    """The brightest of the scan within 8 voxels of the sheet along its normal, where `look` is set."""
    out = np.zeros(look.shape)
    for tile in tiles(look.shape):
        here = look[tile]
        if here.any():
            out[tile][here] = grey.through(sheet[tile][here], normal[tile][here], -8, 8, 2).max(1)
    return out


def over_air(it):
    """Blanks parts of a lap that cross air.

    A node goes if it's over FAR voxels from the lap's own traced points and the scan is dark around it: the brightest
    layer near the sheet, averaged over .35 mm, is under `air_below`. In patches of 1 mm2 or more, or smaller if bridged."""
    use, sheet, scroll, lap, bridged = it.use, it.sheet, it.scroll, it.lap, it.more["filled"]
    normal = normals(np.where(use[..., None], np.nan_to_num(sheet), 0), use)
    away = np.zeros(use.shape, bool)
    away[use] = ~Beside(points.between(it.numbered, lap - 0.07, lap + 1.07)[0], BOX).near(sheet[use], FAR)
    half = (slice(None, None, 2),) * 2
    some = use[half]
    doubted = binary_dilation(sizes(away) >= 100, np.ones((3, 3)))[half]
    look = binary_dilation(doubted, np.ones((5, 5))) & some  # only patches away from the points can go, so only they and the nodes averaged with them need the scan
    bright = brightest(Grey(scroll), sheet[half], normal[half], look)
    bright[some & ~look] = 255
    usual = twice(uniform_filter(bright, 5) / np.maximum(uniform_filter(some.astype(float), 5), 1e-6), use.shape)
    dark = away & (usual < float(scroll.air_below))
    gone = dark & (sizes(dark) >= PATCH)
    gone |= dark & bridged & (sizes(dark & bridged) >= 100)
    gone |= use & twice(bright == 0, use.shape)  # past the scan's mask
    for a, b in (((slice(1, None), slice(None)), (slice(None, -1), slice(None))), ((slice(None), slice(1, None)), (slice(None), slice(None, -1)))):
        leap = use[a] & use[b] & (((sheet[a] - sheet[b]) ** 2).sum(-1) > 64.0)  # from one sheet to another: over twice the usual step
        gone[a] |= leap
        gone[b] |= leap
    kept = use & ~gone
    gone |= kept & (sizes(kept) < CRUMB)
    it.take(gone, "air")
    left = use & ~gone
    it.numbers |= dict(
        air_blanked=round(float(gone.sum() / use.sum()), 4),
        final_cm2=round(float(left.sum() * STEP**2 * (scroll.voxel_um / 1e4) ** 2), 2),
        far_from_points_left=round(float(away[left].mean()), 3) if left.any() else 0.0,
    )


def on_another_lap(it, edge=0.1):
    """Blanks patches of a lap whose papyrus was numbered to another lap.

    The nearest traced point, within 9 voxels, lies outside the lap's own turns, and the lap's own points are over
    1 voxel further. In patches of 1 mm2 or more."""
    use, lap = it.use, it.lap
    xyz, turn = points.between(it.numbered, lap - 1.6, lap + 2.6)
    own = (turn >= lap - edge) & (turn <= lap + 1 + edge)
    places = it.sheet[use]
    _, other = Beside(xyz[~own], BOX).nearest(places, 9)
    ours = Beside(xyz[own], BOX).near(places, np.where(np.isfinite(other), other + 1, 0))
    nearer = np.zeros(use.shape, bool)
    nearer[use] = np.isfinite(other) & ~ours
    patch, _ = label(binary_dilation(nearer, iterations=1))
    gone = use & (np.bincount(patch.ravel(), nearer.ravel())[patch] >= PATCH) & (patch > 0) & nearer
    kept = use & ~gone
    gone |= kept & (sizes(kept) < CRUMB)
    it.take(gone, "gave_way")
    blanked, left = float(gone.sum()) * STEP**2 * (it.scroll.voxel_um / 1e3) ** 2, float((use & ~gone).sum()) * STEP**2 * (it.scroll.voxel_um / 1e4) ** 2
    it.numbers |= dict(wrong_lap_blanked_mm2=round(blanked, 1), final_cm2=round(left, 2))


def scraps(it):
    """Cuts sheet that bridging carried past the counted heights and loose pieces the page puts in the wrong place, then trims empty margins.

    A piece stays if it sits about as far up or down the page from the nearest of the main sheet as it does in the scroll
    (page rows against z, within a factor MOST or SLACK nodes), or if it's over SMALL nodes: a few mm out of place is
    better than a hole. Distance itself can't be used, as the sheet curves."""
    images, more, scroll = it.images, it.more, it.scroll
    lowest, highest = points.heights(it.numbered)
    height = (images[..., 2] - scroll.shift) / scroll.finest
    past = (images[..., 2] > 0) & ((height < lowest) | (height > highest))
    use = (images[..., 2] > 0) & ~past
    nodes = images / (STEP * scroll.finest)
    piece, _ = label(use, np.ones((3, 3)))
    size = np.bincount(piece.ravel())
    size[0] = 0
    main = int(size.argmax())
    placed = np.argwhere(piece == main)
    tree, gone = cKDTree(placed), past.copy()
    for i in np.argsort(-size):
        if i in (0, main) or not size[i]:
            continue
        some = np.argwhere(piece == i)[::7]
        distance, nearest = tree.query(some)
        closest = np.argmin(distance)
        a, b = some[closest], placed[nearest[closest]]
        rows, rise = abs(int(a[0] - b[0])), abs(float(nodes[tuple(a)][2] - nodes[tuple(b)][2]))
        if size[i] < SMALL and (rows > MOST * rise + SLACK or rise > MOST * rows + SLACK):
            gone |= piece == i
    keep = use & ~gone
    rows, columns = (np.flatnonzero(keep.any(axis)) for axis in (1, 0))
    box = slice(rows[0], rows[-1] + 1), slice(columns[0], columns[-1] + 1)
    images[gone] = -1
    it.images = images[box]
    more["turn"][~keep] = np.nan
    more["filled"] &= keep
    more["scrap"] = gone
    it.more = {name: layer[box] for name, layer in more.items()}
    node = STEP * scroll.voxel_um
    it.numbers |= dict(
        scraps_cm2=round(float(gone.sum() * (node / 1e4) ** 2), 2),
        size_mm=[round((side.stop - side.start) * STEP * scroll.voxel_um / 1e3, 1) for side in box[::-1]],
        trimmed_rows_cols=[int(box[0].start), int(box[1].start)],
        final_cm2=round(float(keep.sum() * (node / 1e4) ** 2), 2),
    )
