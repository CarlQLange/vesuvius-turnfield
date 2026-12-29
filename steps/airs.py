"""The air gaps of a whole roll, several slabs at once and out of the way of whatever else runs: turnfield 1.0's follow.airgaps, the same answers in the same files.

    python airs.py PIPELINE ROLL.json SCAN OUT [--at-once 5] [--threads 4]

Gives OUT/sheets/Z.npz for every slab, then OUT/done.json. A slab of PHerc. 1667 takes up to about 11 GB, a wider scroll's more in proportion, so --at-once is held to what memory allows beside --leave GB.
Slabs already made are kept."""
import argparse
import json
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from multiprocessing import get_context
from pathlib import Path

SLAB, EACH = 224, 11
MEASURED = 3248 * 3192  # voxels across the slabs of PHerc. 1667, which EACH was measured on. A wider scroll takes more


def quietly():
    """Below everything else, so the reading and its card never wait for this."""
    if os.name == "nt":
        import ctypes

        kernel = ctypes.WinDLL("kernel32")
        kernel.GetCurrentProcess.restype = ctypes.c_void_p
        kernel.SetPriorityClass(ctypes.c_void_p(kernel.GetCurrentProcess()), 0x4000)
    else:
        os.nice(10)


def told(edges):
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    from edges import whole_below

    return whole_below(edges)


def used_up(edges, z):
    """Takes away the edges that lie wholly below a height: a whole scroll's would fill 20 GB."""
    for f in edges.glob("*.npz"):
        if (int(f.stem.split("-")[0]) + 1) * 192 + 192 <= z:  # its tile's windows begin in 192 and are 192 tall
            f.unlink(missing_ok=True)


def slab(pipeline, spec, scan, out, z, threads, edges=None):
    import numpy as np

    sys.path[:0] = [str(pipeline), str(pipeline / "parts")]
    from turnfield.airgaps import follow
    from turnfield.roll import Roll
    from turnfield.scan import Scan

    begun, roll = time.time(), Roll.of(spec)
    corner = (z, *roll.lo[1:])
    end, greys = (min(z + SLAB, roll.hi[0]), *roll.hi[1:]), (spec["air"], spec["papyrus"])
    if edges:
        while told(edges) < end[0]:  # still being read
            time.sleep(2)
        begun = time.time()
        from edges import box as marked

        box, greys = marked(edges, corner, end), (0, json.loads((edges / "made.json").read_text())["levels"])
    else:
        box = Scan(roll.scan).box(corner, end)
    found = follow(box, corner, roll.axis, *greys, threads=threads)
    half = out / "sheets" / f"part-{z}"
    with open(half, "wb") as f:
        np.savez(f, face=found.piece, at=found.at, turn=found.turn)
    half.replace(out / "sheets" / f"{z}.npz")
    return time.time() - begun


def main():
    ask = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    for name in ("pipeline", "roll", "scan", "out"):
        ask.add_argument(name, type=lambda p: Path(p).resolve())
    ask.add_argument("--at-once", type=int, default=5), ask.add_argument("--threads", type=int, default=4)
    ask.add_argument("--leave", type=float, default=40, help="GB of memory for everything else")
    ask.add_argument("--edges", type=lambda p: Path(p).resolve(), help="follow the edges the network marked (edges.py), in place of the scan")
    ask.add_argument("--keep-edges", action="store_true", help="don't delete them as the slabs that need them are done")
    ask.add_argument("--from", dest="low", type=int, help="only these heights"), ask.add_argument("--to", type=int)
    args = ask.parse_args()
    quietly()
    spec, begun = json.loads(args.roll.read_text()), time.time()
    os.environ.update(TURNFIELD_KEEP=str(args.scan), TURNFIELD_ONLY=f"{spec['scan'].rstrip('/').split('/')[-1]},{spec['lo'][0]},{spec['hi'][0]}", NUMBA_NUM_THREADS=str(args.threads), OPENBLAS_NUM_THREADS="1")
    (args.out / "sheets").mkdir(parents=True, exist_ok=True)
    every = list(range(spec["lo"][0], spec["hi"][0], SLAB))
    every = [z for z in every if (args.low is None or z + SLAB > args.low) and (args.to is None or z < args.to)]
    left = [z for z in every if not (args.out / "sheets" / f"{z}.npz").exists()]
    try:
        import psutil

        wide = (spec["hi"][1] - spec["lo"][1]) * (spec["hi"][2] - spec["lo"][2])
        room = int((psutil.virtual_memory().total / 1e9 - args.leave) / (EACH * wide / MEASURED))
    except ImportError:
        room = args.at_once
    jobs = max(1, min(args.at_once, room))
    print(f"air gaps: {len(left)} of {len(every)} slabs to do, {jobs} at once", flush=True)
    finished = set()
    with ProcessPoolExecutor(jobs, mp_context=get_context("spawn"), initializer=quietly) as pool:
        work = {pool.submit(slab, args.pipeline, spec, args.scan, args.out, z, args.threads, args.edges): z for z in left}
        for done, one in enumerate(as_completed(work), 1):
            took = time.time() - begun
            finished.add(work[one])
            if args.edges and not args.keep_edges:
                used_up(args.edges, min((z for z in left if z not in finished), default=spec["hi"][0]))
            print(f"{time.strftime('%H:%M:%S')}   air gaps: {done} of {len(left)} slabs, {took:.0f} s (slab {work[one]}: {one.result():.0f}), about {took / done * (len(left) - done):.0f} s left", flush=True)
    before = json.loads((args.out / "done.json").read_text())["seconds"] if (args.out / "done.json").exists() else 0
    (args.out / "done.json").write_text(json.dumps(dict(seconds=round(before + (time.time() - begun if left else 0), 1), slabs=len(every))))


if __name__ == "__main__":
    main()
