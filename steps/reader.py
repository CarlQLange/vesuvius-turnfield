"""The network's side of sweep.py: a tile's windows made ready beside it, and read on the card.

Windows go from the processes that cut them to the one that owns the card through shared memory, as copying them through a pipe takes longer than reading them.
The process that owns the card makes each piece of shared memory and keeps it, since Windows forgets one as soon as nobody has it open."""
import time
from collections import defaultdict
from multiprocessing.shared_memory import SharedMemory

import numpy as np

import windows
from windows import FEWEST, SIDE, corners, edge, five, patches_near


def opened(slot):
    try:
        return SharedMemory(slot, track=False)  # or Python throws it away when this process ends
    except TypeError:  # before 3.13 there's no such choice
        return SharedMemory(slot)


class Slots:
    """Pieces of shared memory, each big enough for all the windows of a tile, used again and again."""

    def __init__(self, size):
        self.size, self.free, self.all = size, [], {}

    def take(self):
        if self.free:
            return self.free.pop()
        made = SharedMemory(create=True, size=self.size)
        self.all[made.name] = made
        return made.name

    def blocks(self, name, many, wide):
        return np.ndarray((many, wide, wide, wide), "u1", self.all[name].buf)

    def close(self):
        for made in self.all.values():
            try:
                made.close(), made.unlink()
            except (BufferError, FileNotFoundError):
                pass


def most(scale):
    """Bytes for the windows of one tile."""
    import loop

    return int(np.prod(np.floor(np.array(loop.SIDE) * scale / windows.STEP) + 1)) * int(np.ceil(SIDE / scale)) ** 3


def seen_through(out, owner, there, scale, slot):
    """What the network needs for each window that begins in a tile. The scan goes in the slot, window after window; the rest is returned."""
    import whole

    whole.paths()
    import loop

    _, _, scan = whole.about()
    step = windows.STEP / scale
    wide, side = int(np.ceil(SIDE / scale)), loop.SIDE
    at_all = corners(np.array(owner), side, scale)
    at_all = at_all[(at_all < scan.shape).all(1)]
    if not len(at_all):
        return []
    at, normal, name = patches_near(out, at_all.min(0), at_all.max(0) + wide, there, side)
    inside = [np.flatnonzero(((at >= c + 4) & (at < c + wide - 4)).all(1)) for c in at_all]
    good = [k for k, i in enumerate(inside) if len(i) >= FEWEST]
    if not good:
        return []
    at_all, inside = at_all[good], [inside[k] for k in good]
    lo, hi = at_all.min(0), at_all.max(0) + wide
    big, end = np.zeros(hi - lo, "u1"), np.minimum(hi, scan.shape)
    big[tuple(slice(0, n) for n in end - lo)] = scan.box(lo, end)
    memory, rows = opened(slot), []
    blocks = np.ndarray((len(good), wide, wide, wide), "u1", memory.buf)
    for c, i in zip(at_all, inside):
        block = big[tuple(slice(a, a + wide) for a in c - lo)]
        if np.count_nonzero(block) <= 1000:
            continue
        near = normal[i]
        way = np.linalg.eigh(near.T @ near)[1][:, -1]
        way = way if (near @ way).sum() >= 0 else -way
        where = (five(at[i], near) - c + 0.5) * 2 / wide - 1
        blocks[len(rows)] = block
        rows.append((wide, way.astype("f4"), where[..., ::-1].astype("f4"), name[i], (edge(at[i], c, wide) * scale).astype("f2"), best(at[i], c, step, wide, scan.shape), c))
    del blocks
    memory.close()
    return rows


# how far a step can be trusted, by how strong the lap map is there: along the sheet, across it, and up. A logarithm. From turnfield 1.0's reading_small.py
STRONG = 0.05, 0.1  # the first, and from one to the next
DOUBT = (
    (-3.38, -3.44, -3.5, -3.59, -3.69, -3.82, -3.98, -4.2, -4.57, -4.76),
    (-1.89, -1.94, -2.0, -2.06, -2.15, -2.28, -2.52, -2.87, -3.59, -4.61),
    (-2.02, -2.09, -2.17, -2.26, -2.39, -2.58, -2.91, -3.4, -4.45, -6.34),
)


SPARE = 1.5e9  # bytes of the card's memory left to finding papyrus and to the screen


def best(at, corner, step, wide, shape):
    """Whether this is the window in which a patch lies furthest from an edge, of all that could hold it."""
    last = (np.array(shape) - 1) // step
    return ((np.clip(np.rint((at - wide / 2) / step), 0, last) * step).round() == corner).all(1)


class Reader:
    """The network on the card. told: what each part of the work took, in seconds, for the log.

    Gives a window's answers at its patches: turn; lap, where in its lap the patch lies once the turn is taken out, and how surely (cosine and sine);
    doubt, how far a step can be trusted there; and repeats, how strongly the lap map repeats at each multiple of the count, for the window as a whole.
    With numbers, also the embeddings of the patches named in a row's sixth place. With cells, also `cells`: the window on a lattice of 8 voxels, for cells.py."""

    def __init__(self, source, device, cells=False, edges=None):
        import torch
        from points import fitting
        from turnfield import net as plain
        from turnfield.lattice import MULTIPLES
        from turnfield.quick import gaussian

        import quick
        import swift

        self.cells, self.worth = cells, None
        if cells:
            import worth

            self.worth = worth.beside(source)
            self.worth = self.worth and self.worth.to(device)
            print("prices:", "learnt, from the embeddings" if self.worth else "set by hand, from the lap map's strength", flush=True)
        if device == "cuda":  # Windows quietly moves what doesn't fit to ordinary memory, which is many times slower. Held to less than what's free, torch gives back what it isn't using first
            free, whole = torch.cuda.mem_get_info()
            torch.cuda.set_per_process_memory_fraction(max(0.25, (free - SPARE) / whole))
            print(f"the card has {free / 1e9:.1f} GB free of {whole / 1e9:.1f}, and the network may take {max(whole / 4, free - SPARE) / 1e9:.1f}", flush=True)
        torch.backends.cudnn.benchmark = True  # the card tries each shape of sum a few ways first, and keeps the quickest
        self.torch, self.device, self.quick, self.told = torch, device, quick, defaultdict(float)
        self.net = swift.Swift(fitting(torch.load(source, map_location="cpu", weights_only=True)).to(device).eval(), geometry=quick if device == "cuda" else plain)
        self.edges = None
        if edges:
            from edges import Edges

            self.edges = Edges(edges, self.net, device)
        self.parts, self.last = defaultdict(float), 0.0
        self.net.mark = self.part
        self.line = (torch.arange(SIDE, device=device) + 0.5 - SIDE / 2) / 80
        n = SIDE // 2
        self.many, self.doubts = torch.tensor(np.r_[1.0, MULTIPLES], device=device).float(), torch.tensor(DOUBT, device=device)
        self.over_repeats = gaussian(n // 4, 2.0, 6, False, device)
        self.over_lap = gaussian(n, 1.5, 4, False, device).reshape(n // 4, 4, n).mean(1)

    def way(self, flat):
        self.net.way["flat"] = flat

    def cleared(self):
        self.net.forget()
        self.torch.cuda.empty_cache()

    def part(self, what):
        """The time since the last mark inside the network goes to `what`."""
        if self.device == "cuda":
            self.torch.cuda.synchronize()
        now = time.time()
        self.parts[what] += now - self.last
        self.last = now

    def clocked(self, what, start):
        if self.device == "cuda":
            self.torch.cuda.synchronize()
        self.told[what] += time.time() - start
        return time.time()

    def shown(self, blocks):
        """The scan as the network takes it."""
        torch, F = self.torch, self.torch.nn.functional
        v = torch.from_numpy(blocks).to(self.device)
        on, v = v > 0, v.float()
        if v.shape[-1] != SIDE:
            v = F.interpolate(v[:, None], size=(SIDE,) * 3, mode="trilinear", align_corners=False)[:, 0]
            on = F.interpolate(on.float()[:, None], size=(SIDE,) * 3, mode="nearest-exact")[:, 0] > 0
            v = torch.where(on, v, 0.0)
        add = lambda x: x.sum((1, 2, 3), keepdim=True, dtype=torch.float64)
        many = on.sum((1, 2, 3), keepdim=True)
        mean = add(v) / many
        wide = ((add(v.square()) - many * mean**2) / (many - 1)).sqrt()
        return torch.where(on, (v - mean.float()) / (wide.float() + 1), -2.0)[:, None]

    def __call__(self, blocks, rows, numbers=False):
        """blocks: (windows, side, side, side) of bytes. A dict for each window."""
        torch, F, line = self.torch, self.torch.nn.functional, self.line
        with torch.no_grad():
            start = time.time()
            v = self.shown(blocks)
            way = torch.from_numpy(np.stack([r[1] for r in rows])).to(self.device)[:, :, None, None, None]
            ramp = (line[:, None, None] * way[:, 0] + line[None, :, None] * way[:, 1] + line[None, None] * way[:, 2])[:, None]
            start = self.clocked("windows to the card", start)
            self.last = start
            self.net(v, ramp, beyond=numbers)
            start = self.clocked("the network itself", start)
            answers = [self.answer(k, torch.from_numpy(r[2]).to(self.device), r, numbers) for k, r in enumerate(rows)]
            start = self.clocked("answers at the patches", start)
            if self.edges:
                for k, a in enumerate(answers):
                    a["edges"] = self.edges(self.net, k, torch.from_numpy(blocks[k]).to(self.device))
                start = self.clocked("edges", start)
            if self.cells:
                grey = F.avg_pool3d(torch.from_numpy(blocks).to(self.device).float()[:, None], 8)[:, 0].byte().cpu().numpy()
                for a, g, r in zip(answers, grey, rows):
                    a["cells"] |= dict(grey=g, corner=r[6])
                self.clocked("cells", start)
        return answers

    def doubt(self, lay):
        """How far a step along each axis can be trusted, as a logarithm, from the lap map's strength: (2, ...) to (3, ...)."""
        strong = ((lay.norm(dim=0) - STRONG[0]) / STRONG[1]).clamp(0, self.doubts.shape[1] - 1)
        low = strong.long().clamp(max=self.doubts.shape[1] - 2)
        return self.torch.lerp(self.doubts[:, low], self.doubts[:, low + 1], strong - low)

    def at_cells(self, k):
        """The first 128 numbers of every cell. They're a straight sum of what lies before them, so the means over a cell are taken first."""
        net, pool = self.net, lambda x: self.torch.nn.functional.avg_pool3d(x[k : k + 1].float(), 4)[0]
        many = lambda parts, x: self.torch.einsum("nc,czyx->nzyx", parts[0].float()[:128], x) + parts[1].float()[:128, None, None, None]
        out = many(net.make, pool(net.before))
        return out + many(net.more, pool(net.beside)) if net.direct else out

    def answer(self, k, where, row, numbers):
        from turnfield.quick import along_all, turned_back

        F, torch = self.torch.nn.functional, self.torch
        read = lambda grid, at: F.grid_sample(grid[None], at[None, None], align_corners=False, padding_mode="border")[0, :, 0].mean(2)
        turn, lap = self.net.turn[k], self.net.lap[k]
        flat = turn - turn.mean()
        small = self.quick.turned_back_small(flat, lap, self.many)
        repeats = (along_all(self.over_repeats, small[1:]) ** 2).sum(1).mean((1, 2, 3))
        back = along_all(self.over_lap, turned_back(flat, lap))
        middle = where[:, :1]
        lay = read(back, middle)
        doubt = self.doubt(lay).exp().mean(0)
        host = lambda x: x.cpu().numpy()
        out = dict(turn=host(read(flat[None], where)[0]), lap=host(lay.T).astype("f2"), doubt=host(doubt).astype("f2"), repeats=host(repeats))
        if self.cells:
            out["cells"] = dict(turn=host(F.avg_pool3d(flat[None, None], 4)[0, 0].half()), lap=host(back.half()), doubt=host(self.doubt(back).half()), repeats=out["repeats"])
            if self.worth:
                table = self.doubt(back)
                learnt = self.worth(self.at_cells(k).movedim(0, -1), table.movedim(0, -1)).movedim(-1, 0)
                out["cells"] |= dict(doubt=host(learnt.half()), table=host(table.half()))
        if numbers:
            out["numbers"] = host(self.net.numbers(k, where[torch.from_numpy(row[5]).to(self.device)]).half())
        return out


CELLS = dict(corner="i8", turn="f2", lap="f2", doubt="f2", table="f2", grey="u1", repeats="f4")


def packed(path, **arrays):
    """An npz lightly squeezed: three or four times as quick to write as numpy's own, and a tenth larger."""
    import os
    import zipfile

    path.parent.mkdir(parents=True, exist_ok=True)
    part = path.with_suffix(".part")
    with zipfile.ZipFile(part, "w", zipfile.ZIP_DEFLATED, compresslevel=1) as z:
        for name, a in arrays.items():
            with z.open(f"{name}.npy", "w", force_zip64=True) as f:
                np.lib.format.write_array(f, np.asanyarray(a))
    os.replace(part, path)


def keep(out, name, owner, rows, answers):
    """windows.keep's file with the lap and doubt beside the turn, and the embeddings in a file of their own."""
    import loop

    file, many = loop.named(owner), [len(r[3]) for r in rows]
    join = lambda what, of, kind, tail=(): np.concatenate([a[what] if isinstance(what, str) else a[what] for a in of]).astype(kind) if of else np.zeros((0, *tail), kind)
    if answers and "numbers" in answers[0]:
        picked = [(r[3][r[5]], a["numbers"]) for r, a in zip(rows, answers)]
        path, numbers = out / f"numbers-{name}" / file, join(1, picked, "f4")
        path.parent.mkdir(parents=True, exist_ok=True)
        most = np.maximum(abs(numbers).max(0, initial=0), 1e-6) / 127
        np.savez(path, patch=join(0, picked, "i8"), numbers=np.rint(numbers / most).astype("i1"), times=most.astype("f4"))
    if answers and "edges" in answers[0]:
        import edges

        edges.keep(out / f"edges-{name}", file, rows, answers)
    if answers and "cells" in answers[0]:  # before the windows, as they say that a tile is done
        path = out / f"cells-{name}/tiles" / file
        path.parent.mkdir(parents=True, exist_ok=True)
        half = path.with_suffix(".part")
        with open(half, "wb") as f:  # ahead.py takes a file as soon as it has its name
            np.savez(f, **{k: np.stack([a["cells"][k] for a in answers]).astype(kind) for k, kind in CELLS.items() if k in answers[0]["cells"]})
        half.replace(path)
    packed(
        out / f"windows-{name}" / file,
        window=np.repeat(np.arange(len(many)), many).astype("i4"),
        patch=join(3, rows, "i8"),
        weight=join(4, rows, "f2"),
        turn=join("turn", answers, "f4"),
        lap=join("lap", answers, "f2", (2,)),
        doubt=join("doubt", answers, "f2"),
        repeats=np.array([a["repeats"] for a in answers], "f4") if answers else np.zeros((0, 1), "f4"),
    )


def numbers_of(path):
    """The patches of a numbers-NAME file and their embeddings, (n, 128 or 192). They're kept in a byte each, in steps of a 127th of the largest in the file."""
    with np.load(path) as f:
        return f["patch"], f["numbers"] * f["times"]
