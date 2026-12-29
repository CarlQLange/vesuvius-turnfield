"""Puts all of a roll's scan on disk, before anything else runs, so that a run's time isn't the network's.

    python fetch.py PIPELINE ROLL.json SCAN [--check]"""
import argparse
import json
import os
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from itertools import product
from pathlib import Path

ask = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
ask.add_argument("pipeline", type=Path), ask.add_argument("roll", type=Path), ask.add_argument("scan", type=Path)
args = ask.parse_args()
sys.path[:0] = [str(args.pipeline), str(args.pipeline / "parts")]
spec = json.loads(args.roll.read_text())
os.environ["TURNFIELD_KEEP"] = str(args.scan.resolve())
os.environ["TURNFIELD_ONLY"] = f"{spec['scan'].rstrip('/').split('/')[-1]},{spec['lo'][0]},{spec['hi'][0]}"  # never read past the roll's own heights
from turnfield.scan import Scan  # noqa: E402

begun, scan = time.time(), Scan(spec["scan"], workers=48)
sides, side = scan.meta["chunks"], (192, 384, 384)  # whole tiles, as patches are cut a tile at a time
ends = [(a // s * s, min(-(-b // s) * s, n)) for a, b, s, n in zip(spec["lo"], spec["hi"], side, scan.shape)]
wanted = [i for i in product(*(range(a // c, (b - 1) // c + 1) for (a, b), c in zip(ends, sides))) if not scan.shut(i)]
folder = scan.shared(".zarray").parent
here = {f.name for f in os.scandir(folder)} if folder.exists() else set()
left = [name for name in map(scan.name, wanted) if scan.shared(name).name not in here]
print(f"scan: {len(wanted) - len(left):,} of {len(wanted):,} chunks are here", flush=True)
told = got = 0
with ThreadPoolExecutor(48) as pool:
    for done, size in enumerate(pool.map(lambda name: len(scan.fetch(name) or b""), left), 1):
        got += size
        if time.time() - told > 15 or done == len(left):
            told = time.time()
            print(f"{time.strftime('%H:%M:%S')}   fetching the scan: {done:,} of {len(left):,} chunks, {got / 1e9:.1f} GB, about {(told - begun) / done * (len(left) - done):.0f} s left", flush=True)
