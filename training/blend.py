"""Mixes of two trainings' weights, to be judged like any other: python blend.py OLD NEW OUT .3 .5 .7
A mix of .3 is .3 of NEW and .7 of OLD. What OLD doesn't have, it is taken to have as changing nothing: the last layer of each new part is scaled by the mix."""

import sys
from pathlib import Path

import torch

LAST = ("net.follow.", "net.own.")  # new parts that end in a layer which starts at nought


def mixed(old, new, share):
    out = {}
    for k, v in new.items():
        if k in old and old[k].shape == v.shape:
            out[k] = (torch.lerp(old[k].float(), v.float(), share)).half() if v.is_floating_point() else v
        else:
            part = next((p for p in LAST if k.startswith(p)), None)
            end = part and k.rsplit(".", 1)[0] in ends(new, part)
            out[k] = v * share if end else v
    return out


def ends(state, part):
    """The layers a part's answer leaves by: the last weights of the 64 numbers' own way, and `out` in each layer that looks along the sheet."""
    names = [k.rsplit(".", 1)[0] for k in state if k.startswith(part)]
    return {names[-1]} if "own" in part else {n for n in names if n.endswith(".out")}


if __name__ == "__main__":
    old, new = (torch.load(p, map_location="cpu", weights_only=True) for p in sys.argv[1:3])
    out = Path(sys.argv[3])
    out.mkdir(parents=True, exist_ok=True)
    for share in map(float, sys.argv[4:]):
        torch.save(mixed(old, new, share), out / f"mix-{share:.2f}.pt")
        print(out / f"mix-{share:.2f}.pt")
