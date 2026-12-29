"""turnfield: embeddings of a scroll from its CT scan, and small networks (heads) that read things from them. Unrolling is the first use.

    turnfield unroll SCAN [--box Z Y X Z Y X] [--from Z --to Z] [--into FOLDER]
    turnfield embed FOLDER                              the embedding of every patch of papyrus, from a folder unroll made

To train a head of your own on the embeddings, see docs/adding-a-head.md.

SCAN is a level of an OME-Zarr scan with voxels of about 9 um: a path in the Vesuvius Challenge's open data, or a link.
The same line carries on after a stop."""
import argparse
import hashlib
import json
import os
import subprocess
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
STEPS = HERE / "steps"


def fits(heads, network):
    """Whether these weights were fitted on this network's numbers."""
    import torch

    return heads.exists() and torch.load(heads, map_location="cpu", weights_only=False)["fitted_to"] == hashlib.sha256(network.read_bytes()).hexdigest()


def called(scan):
    """A folder's name for a scan: the scroll, if the path starts with it, and the scan's own name."""
    parts = [p for p in scan.split("://")[-1].split("/") if p]
    own = next((p.removesuffix(".zarr") for p in reversed(parts) if p.endswith(".zarr")), parts[-1])
    return f"{parts[0]}-{own}" if parts[0].startswith(("PHerc", "P.Herc")) and own != parts[0] else own


def same_run(into, roll, asked):
    """A folder is carried on only with what it was started with."""
    note = into / "asked.json"
    was = json.loads(note.read_text()) if note.exists() else dict(scan=json.loads(roll.read_text())["scan"].rstrip("/")) if roll.exists() else {}
    changed = [f"  {k}: {v} then, {asked[k]} now" for k, v in was.items() if asked.get(k) != v]
    if changed:
        sys.exit("\n".join([f"{into} was started with other settings:", *changed, "Give this run a folder of its own with --into, or delete that one."]))
    note.write_text(json.dumps(asked))


def main():
    ask = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ask.add_argument("what", choices=["unroll", "embed"])
    ask.add_argument("scan", help="the scan, or with embed the folder")
    ask.add_argument("--from", dest="below", type=int, help="the lowest slice")
    ask.add_argument("--to", dest="above", type=int, help="the highest slice")
    ask.add_argument("--box", type=int, nargs=6, metavar=("Z0", "Y0", "X0", "Z1", "Y1", "X1"), help="only this box of the scan")
    ask.add_argument("--into", type=Path, help="the folder for the pages and everything made on the way")
    ask.add_argument("--keep-scan", type=Path, help="where the scan is kept on disk, if not in that folder")
    ask.add_argument("--winding", type=int, choices=[1, -1], help="which way the scroll winds, if it can't be told from the scan")
    ask.add_argument("--air", type=float, help="the scan's grey for air")
    ask.add_argument("--papyrus", type=float, help="the scan's grey for papyrus")
    ask.add_argument("--voxel-um", type=float)
    ask.add_argument("--network", type=Path, default=HERE / "network.pt", help="another network's weights")
    ask.add_argument("--air-from", choices=["edges", "numbers", "scan"], default="edges", help="where air gaps are read: followed along the papyrus edges the network marks, joined up from its numbers at each patch, or by following them in the scan, which is slower")
    ask.add_argument("--plies-from", choices=["numbers", "rule"], default="numbers", help="where a turn's plies have come apart, how its page is picked: from the network's numbers, or by taking the innermost")
    ask.add_argument("--workers", type=int, default=max(1, (os.cpu_count() or 4) - 2))
    args = ask.parse_args()
    if not STEPS.is_dir():
        sys.exit("turnfield runs from its own folder: clone the repo, and in it run: uv pip install -e .")

    if args.what == "embed":
        sys.path[:0] = [str(HERE / "parts"), str(STEPS)]
        import embed

        return embed.main(Path(args.scan).resolve())
    box = (args.box[:3], args.box[3:]) if args.box else None
    name = "-".join([called(args.scan), *map(str, args.box or [v for v in (args.below, args.above) if v is not None])])
    into = (args.into or Path("out") / name).resolve()
    into.mkdir(parents=True, exist_ok=True)
    scan, roll = (args.keep_scan or into / "scan").resolve(), into / "roll.json"
    os.environ["TURNFIELD_KEEP"] = str(scan)
    asked = dict(scan=args.scan.rstrip("/"), box=args.box, winding=args.winding, air=args.air, papyrus=args.papyrus, voxel_um=args.voxel_um, air_from=args.air_from, plies_from=args.plies_from, network=hashlib.sha256(args.network.read_bytes()).hexdigest()) | {"from": args.below, "to": args.above}
    same_run(into, roll, asked)
    begun = time.time()
    if not roll.exists():
        sys.path[:0] = [str(HERE / "parts"), str(STEPS)]
        import scroll

        scroll.new(roll, args.scan, args.below, args.above, box, args.winding, args.air, args.papyrus, args.voxel_um)
    placed = time.time() - begun
    step = lambda file, *more: subprocess.run([sys.executable, "-u", str(STEPS / file), str(HERE), *map(str, more)], check=True)
    ways = {}
    for what, file, learnt, other, wanted in (
        ("air gaps", "edges.pt" if args.air_from == "edges" else "air.pt", "followed along the edges the network marks" if args.air_from == "edges" else "read from the network's numbers", "followed in the scan", args.air_from != "scan"),
        ("prices", "prices.pt", "read from the network's numbers", "a fixed table", True),
        ("plies", "drawing.pt", "picked from the network's numbers", "the innermost", args.plies_from == "numbers"),
    ):
        fit = fits(HERE / file, args.network)
        why = "" if fit and wanted else ", as asked" if not wanted else f", because {file} is missing or was fitted to another network"
        ways[what] = (fit and wanted, f"{what}: {learnt if fit and wanted else other}{why}")
    said = "\n".join(f"  {line}" for _, line in ways.values())
    print(f"How this run works\n{said}\n", flush=True)
    learnt, plies = ways["air gaps"][0], ways["plies"][0]
    step("go.py", STEPS, into, *(["--edges", HERE / "edges.pt"] if learnt and args.air_from == "edges" else ["--learned-air", HERE / "air.pt"] if learnt else []), *(["--plies-by", HERE / "drawing.pt"] if plies else []), "--weights", args.network.resolve(), "--roll", roll, "--scan", scan, "--name", "count", "--workers", args.workers)
    print(f"{placed:8.0f} s  finding the roll in the scan, before the rest\n{time.time() - begun:8.0f} s  this command from start to end, download and all")
    print(f"\n{into}\n  pages-count/final       a tifxyz surface for each winding\n  pages-count/confidence  how far to trust each point of a surface, 0 to 1\n  pages-count/pictures    the papyrus along each winding, and all of them together\n  go.json, times.json     the seconds each step took, without finding the roll\n\nHow this run worked\n{said}")


if __name__ == "__main__":
    main()
