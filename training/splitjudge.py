"""Does the count stay put when a sheet comes apart into layers? The same kept places split and whole, point for point.
Turns counted per true lap in each, and the difference. Judging only.   python splitjudge.py WEIGHTS JUDGE [PART OF]"""
import sys
from pathlib import Path

import torch

import here  # noqa: F401, finds the network and the pipeline
import joined
from points import fitting
from views import load, view_at


def level(net, path, device):
    """Turns counted and laps there are, over pairs one to three laps apart, by block."""
    scans, ramps, points = view_at(load(path)[0], device, 1.0)
    out = {}
    for k, (at, lap) in enumerate(points):
        if len(at) < 100:
            continue
        with torch.no_grad(), torch.autocast(device, torch.bfloat16):
            net(scans[k : k + 1], ramps[k : k + 1])
        a, b = torch.randint(len(at), (2, 200000), generator=torch.Generator().manual_seed(0)).to(device)
        apart = (lap[b] - lap[a]).float()
        ok = (apart > 0) & (apart < 4)
        a, b, apart = a[ok], b[ok], apart[ok]
        if len(a) < 50:
            continue
        turn = joined.read(net.turn[:1].float(), at)[:, 0]
        near = apart == 1
        out[k] = float((turn[b] - turn[a]).sum() / apart.sum()), float(((turn[b] - turn[a])[near].round() == 1).float().mean())
    return out


def told(net, paths, device):
    """Over all the places: turns per true lap and the share of neighbouring laps right, whole and split; and how far splitting raises the count,
    where laps grow wider for it (names ending in _10) and where they hardly do (_0)."""
    rows = [(path.stem.endswith("_10"), *whole[k], *split[k]) for path in paths for whole, split in [(level(net, path.parent / "whole" / path.name, device), level(net, path, device))] for k in whole.keys() & split.keys()]
    if not rows:
        return {}
    mean = lambda v: round(sum(v) / len(v), 4) if v else None
    return {name: mean([r[i] for r in rows]) for i, name in enumerate(("whole", "whole, 1 apart", "split", "split, 1 apart"), 1)} | dict(rise_wide=mean([r[3] - r[1] for r in rows if r[0]]), rise_mild=mean([r[3] - r[1] for r in rows if not r[0]]), blocks=len(rows))


if __name__ == "__main__":
    device = "cuda" if torch.cuda.is_available() else "cpu"
    net = fitting(torch.load(sys.argv[1], map_location="cpu", weights_only=True)).to(device).eval()
    part, of = map(int, sys.argv[3:5] or (0, 1))
    for path in sorted(Path(sys.argv[2]).glob("*.npz"))[part::of]:
        whole, split = level(net, path.parent / "whole" / path.name, device), level(net, path, device)
        for k in sorted(whole.keys() & split.keys()):
            print(path.stem, k, "whole %.3f %.3f split %.3f %.3f" % (*whole[k], *split[k]), flush=True)
