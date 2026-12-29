"""Fits edges.pt: a small head that says, from the network's numbers alone, how much of every voxel is papyrus. turnfield follows air gaps along what it marks.

    python training/fit_edges.py network.pt edges.pt [--blocks training/edges_blocks.json] [--check PHerc0841 PHerc0500P2] [--keep FOLDER]

It's also the pattern for a head of your own: the network stays as it is, a few blocks of scan are read with it, and a head learns from its numbers whatever
`wanted` gives for each voxel. Change `wanted`, and the last layer's width if you want something else than one value a voxel.

The blocks come from the public scans, and each is a line in edges_blocks.json: the scan, where it begins (z, y, x), how many scan voxels one of its own is, so that
all are near 9.6 um, its size, the way outward from the roll's middle, and the scan's greys for air and papyrus. Scrolls after --check are read but not learned from.
What's read is kept in --keep, so a second fit takes under a minute. Without a card, reading a block takes about half a minute."""
import argparse
import hashlib
import json
import time
from pathlib import Path

import here
import numpy as np
import torch
from torch import nn

from points import fitting
from turnfield.scan import Scan

HERE = Path(__file__).resolve().parent
LONG, WIDE = 128, 32  # numbers read, and the head's own width
RIM = 8  # cells of 2 voxels left out at a block's edge, where the network sees less
EACH = 40_000, 30_000  # cells taken from a block where papyrus meets air, and from anywhere
ROUNDS, LOT = 4_000, 8_192


def resampled(raw, lines):
    out = raw.astype("f4")
    for axis, line in enumerate(lines):
        low = np.floor(line).astype(int)
        share = (line - low).astype("f4").reshape([-1 if k == axis else 1 for k in range(3)])
        out = out.take(low, axis) * (1 - share) + out.take(low + 1, axis) * share
    return np.rint(out).astype("u1")


def brought(spot):
    """A block out of its scan, each voxel `step` of the scan's."""
    corner, size, step = np.array(spot["corner"]), np.array(spot["size"]), spot["step"]
    low = np.floor(corner).astype(int) - 1
    raw = Scan(spot["scan"], workers=16).box(low, low + np.ceil(size * step).astype(int) + 4)
    return resampled(raw, [np.arange(n) * step + begin for n, begin in zip(size, corner - low)])


def wanted(block, spot):
    """What the head should say of each voxel, from 0 to 1. Here, how far its grey lies from air to papyrus."""
    return np.clip((block.astype("f4") - spot["air"]) / (spot["papyrus"] - spot["air"]), 0, 1)


def numbers(net, block, way, device):
    """The network's first 128 numbers for every cell of 2 x 2 x 2 voxels."""
    scan = torch.from_numpy(block).to(device)[None, None].float()
    on = scan > 0
    scan = torch.where(on, (scan - scan[on].mean()) / (scan[on].std() + 1), -2.0)
    lines = [(torch.arange(n, device=device) + 0.5 - n / 2) / 80 for n in block.shape]
    outward = np.array(way) / np.linalg.norm(way)
    ramp = sum(line.view([-1 if k == axis else 1 for k in range(3)]) * float(outward[axis]) for axis, line in enumerate(lines))
    with torch.no_grad(), torch.autocast(device, torch.bfloat16, enabled=device == "cuda"):
        return net(scan, ramp[None, None].float())[0, :LONG].float().cpu().numpy()


def by_cell(voxels):
    """(z, y, x) to (8, z / 2, y / 2, x / 2): the voxels of each cell side by side."""
    z, y, x = (n // 2 for n in voxels.shape)
    return voxels.reshape(z, 2, y, 2, x, 2).transpose(1, 3, 5, 0, 2, 4).reshape(8, z, y, x)


def cells(net, spot, device, rng):
    block = brought(spot)
    read, want, there = numbers(net, block, spot["way"], device), by_cell(wanted(block, spot)), by_cell(block > 0).all(0)
    inner = np.zeros_like(there)
    inner[RIM:-RIM, RIM:-RIM, RIM:-RIM] = True
    there &= inner
    mixed = there & (want.max(0) > 0.5) & (want.min(0) < 0.5)
    some = np.concatenate([rng.choice(i, min(len(i), n), replace=False) for i, n in zip((np.flatnonzero(mixed), np.flatnonzero(there)), EACH)])
    return dict(numbers=read.reshape(LONG, -1)[:, some].T.astype("f2"), want=want.reshape(8, -1)[:, some].T.astype("f2"))


class Head(nn.Module):
    def __init__(self, wide=WIDE):
        super().__init__()
        self.f = nn.Sequential(nn.Conv3d(LONG, wide, 1), nn.SiLU(), nn.Conv3d(wide, wide, 1), nn.SiLU(), nn.Conv3d(wide, 8, 1))

    def forward(self, x):
        return self.f(x[:, :, None, None, None]).flatten(1)


def fitted(learn, device):
    read, want = (torch.from_numpy(np.concatenate([d[k] for d in learn])).float().to(device) for k in ("numbers", "want"))
    mean, std = read.mean(0), read.std(0) + 1e-3
    torch.manual_seed(0)
    head = Head().to(device)
    learner = torch.optim.AdamW(head.parameters(), 3e-3, weight_decay=0.01)
    pace = torch.optim.lr_scheduler.CosineAnnealingLR(learner, ROUNDS)
    for _ in range(ROUNDS):
        i = torch.randint(len(read), (LOT,), device=device)
        loss = nn.functional.binary_cross_entropy_with_logits(head((read[i] - mean) / std), want[i])
        learner.zero_grad(), loss.backward(), learner.step(), pace.step()
    return head.eval().cpu(), mean.cpu(), std.cpu()


def told(head, mean, std, of):
    with torch.no_grad():
        said = head((torch.from_numpy(of["numbers"]).float() - mean) / std).sigmoid().numpy()
    want = of["want"]
    return f"correlation {np.corrcoef(said.ravel(), want.ravel())[0, 1]:.3f}, on the right side of half {((said > 0.5) == (want > 0.5)).mean():.3f}"


def main():
    ask = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ask.add_argument("network", type=Path), ask.add_argument("into", type=Path)
    ask.add_argument("--blocks", type=Path, default=HERE / "edges_blocks.json")
    ask.add_argument("--check", nargs="*", default=[], help="scrolls to check on, and not learn from")
    ask.add_argument("--keep", type=Path, default=Path("out/edges-cells"))
    args = ask.parse_args()
    device, network = "cuda" if torch.cuda.is_available() else "cpu", hashlib.sha256(args.network.read_bytes()).hexdigest()
    spots, keep = json.loads(args.blocks.read_text()), args.keep / network[:12]
    if gone := set(args.check) - {s["name"] for s in spots}:
        raise SystemExit(f"--check names scrolls that aren't in {args.blocks}: {', '.join(sorted(gone))}")
    keep.mkdir(parents=True, exist_ok=True)
    net, rows = None, []
    for i, spot in enumerate(spots):
        begun, mark = time.time(), hashlib.sha256(json.dumps(spot, sort_keys=True).encode()).hexdigest()[:8]
        file = keep / f"{spot['name']}-{mark}.npz"
        if not file.exists():
            net = net or fitting(torch.load(args.network, map_location="cpu", weights_only=True)).to(device).eval()
            part = file.with_suffix(".part")
            with open(part, "wb") as f:
                np.savez(f, **cells(net, spot, device, np.random.default_rng(i)))
            part.replace(file)
            print(f"{i + 1} of {len(spots)} blocks read, {spot['name']}, {time.time() - begun:.0f} s", flush=True)
        rows.append(dict(np.load(file)))
    learn = [r for r, s in zip(rows, spots) if s["name"] not in args.check]
    head, mean, std = fitted(learn, device)
    for r, s in zip(rows, spots):
        print(f"{s['name']:12s} {'checked only' if s['name'] in args.check else 'learned from':12s} {told(head, mean, std, r)}", flush=True)
    learned = [s["name"] for s in spots if s["name"] not in args.check]
    args.into.parent.mkdir(parents=True, exist_ok=True)
    torch.save(dict(net=head.state_dict(), mean=mean, std=std, wide=WIDE, fitted_to=network, learned_from=learned), args.into)
    print(f"{args.into}: fitted to {args.network}, from {', '.join(learned)}")


if __name__ == "__main__":
    main()
