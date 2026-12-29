"""Where papyrus meets air, read out of the embeddings for every voxel, so that sheets can be followed by the air beside them without going back to the scan.

The network keeps 128 numbers every 2 voxels. A small head turns them into how much of each of the 8 voxels there is papyrus. The numbers are a straight sum of
what lies before them in the network, so the head's first layer is folded into that sum and they never have to be written out.

While the network reads, each window gives its middle, STEP voxels a side, to a file for its tile: OUT/edges-NAME. airs.py --edges then follows those."""
import json
import time
from pathlib import Path

import numpy as np

import windows

LEVELS = 7  # the marks go from 0, air, to this, papyrus


def codec():
    from numcodecs import Blosc

    return Blosc("zstd", 1, Blosc.BITSHUFFLE)


class Edges:
    """The head on the card, joined to the network as swift.py runs it."""

    def __init__(self, file, net, device):
        import torch

        kept = torch.load(file, map_location="cpu", weights_only=True)
        if windows.STEP % 2 or (windows.SIDE - windows.STEP) % 4:
            raise SystemExit(f"STOPPED: edges need windows an even number of voxels apart, not {windows.STEP}")
        layers = kept["net"]
        first = layers["f.0.weight"][:, :, 0, 0, 0] / kept["std"]
        make, begin = (v.float().cpu()[:128] for v in net.make)
        shift = layers["f.0.bias"] - first @ kept["mean"] + first @ begin
        self.torch, self.beside = torch, None
        self.before = (first @ make).to(device)
        if net.direct:
            more, begin = (v.float().cpu()[:128] for v in net.more)
            self.beside, shift = (first @ more).to(device), shift + first @ begin
        self.shift = shift.to(device)
        self.rest = [(layers[f"f.{i}.weight"][:, :, 0, 0, 0].to(device), layers[f"f.{i}.bias"].to(device)) for i in (2, 4)]

    def __call__(self, net, k, block):
        """The middle of window k as bytes. block: its scan, where 0 is nothing scanned."""
        torch, silu = self.torch, self.torch.nn.functional.silu
        n, rim = net.before.shape[2:], (block.shape[0] - windows.STEP) // 2
        x = self.before @ net.before[k].flatten(1).float()
        if self.beside is not None:
            x += self.beside @ net.beside[k].flatten(1).float()
        x = silu(x + self.shift[:, None])
        weight, begin = self.rest[0]
        x = silu(weight @ x + begin[:, None])
        weight, begin = self.rest[1]
        x = (weight @ x + begin[:, None]).sigmoid()
        x = x.view(2, 2, 2, *n).permute(3, 0, 4, 1, 5, 2).reshape(block.shape)
        x = torch.where(block > 0, (x * LEVELS).round(), 0).byte()
        return x[rim : rim + windows.STEP, rim : rim + windows.STEP, rim : rim + windows.STEP].cpu().numpy()


def keep(folder, file, rows, answers):
    """A tile's windows, squeezed one by one, with where each begins and how long it is."""
    folder.mkdir(parents=True, exist_ok=True)
    pack, rim = codec(), (windows.SIDE - windows.STEP) // 2
    lots = [pack.encode(np.ascontiguousarray(a["edges"])) for a in answers]
    half = (folder / file).with_suffix(".part")
    with open(half, "wb") as f:
        np.savez(f, corner=np.array([r[6] + rim for r in rows], "i8").reshape(-1, 3), long=np.array([len(b) for b in lots], "i8"), data=np.frombuffer(b"".join(lots), "u1"), step=windows.STEP)
    half.replace(folder / file)


class Told:
    """Beside the edges: the lowest row of tiles still to be read, so that whoever follows them knows which heights are whole."""

    def __init__(self, folder, owners, begun):
        self.file, self.left = folder / "below.json", {}
        folder.mkdir(parents=True, exist_ok=True)
        made = folder / "made.json"
        if begun and not made.exists():
            raise SystemExit(f"STOPPED: some of this was read without marking edges in {folder}. Use another OUT")
        made.write_text(json.dumps(dict(step=windows.STEP, levels=LEVELS)))
        for t in owners:
            self.left[t[0]] = self.left.get(t[0], 0) + 1
        self.said = None
        self.say()

    def say(self):
        now = min(self.left, default=None)
        if now != self.said or now is None:
            self.said, half = now, self.file.with_suffix(".part")
            half.write_text(json.dumps(now))
            for wait in range(50):  # Windows won't replace a file while another process has it open
                try:
                    return half.replace(self.file)
                except PermissionError:
                    time.sleep(0.1)
            half.replace(self.file)

    def done(self, tile):
        self.left[tile[0]] -= 1
        if not self.left[tile[0]]:
            del self.left[tile[0]]
            self.say()


def whole_below(folder):
    """The height below which every edge is there. The rows of tiles are read in order."""
    import loop

    try:
        row = json.loads((Path(folder) / "below.json").read_text())
    except (FileNotFoundError, PermissionError, ValueError):
        return -1
    return float("inf") if row is None else row * int(loop.SIDE[0])


def box(folder, lo, hi):
    """The marks between two corners. What no window was read for, as it holds next to no papyrus, is air."""
    from concurrent.futures import ThreadPoolExecutor

    lo, hi = np.array(lo), np.array(hi)
    out, pack = np.zeros(hi - lo, "u1"), codec()

    def one(file):
        with np.load(file) as f:
            corner, long, step = f["corner"], f["long"], int(f["step"])
            wanted = ((corner < hi) & (corner + step > lo)).all(1)
            if not wanted.any():
                return 0
            data, begins = f["data"], np.r_[0, np.cumsum(long)]
        for i in np.flatnonzero(wanted):
            cube = np.frombuffer(pack.decode(data[begins[i] : begins[i + 1]].tobytes()), "u1").reshape(step, step, step)
            a, b = np.maximum(corner[i], lo), np.minimum(corner[i] + step, hi)
            out[tuple(map(slice, a - lo, b - lo))] = cube[tuple(map(slice, a - corner[i], b - corner[i]))]
        return int(wanted.sum())

    import loop

    tall, reach = int(loop.SIDE[0]), windows.SIDE  # a file is named by its tile, and its windows begin there
    files = [f for f in sorted(Path(folder).glob("*.npz")) if lo[0] - tall - reach < int(f.stem.split("-")[0].split("_")[0]) * tall < hi[0]]
    with ThreadPoolExecutor(4) as pool:
        used = sum(pool.map(one, files))
    if not used:
        print(f"no edges between {lo.tolist()} and {hi.tolist()} in {folder}, of {len(files)} files", flush=True)
    return out
