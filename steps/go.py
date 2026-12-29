"""Turnfield 2.0, scan to pages, in one command.

    python go.py PIPELINE JUDGE OUT [--weights NET.pt] [--air FOLDER] [--roll ROLL] [--name 2.0] [--no-numbers] [anything whole.py takes]

1. fetch.py puts the whole scan on disk. It has its own line and isn't in the total: the clock starts with the scan here.
2. whole.py cuts patches and reads the network in one pass, while airs.py follows the air gaps beside it on the processor at low priority. Then cells.py counts. --by-patches counts by links between patches instead.
3. pages.py draws the laps: OUT/pages-NAME/final has a folder a lap (tifxyz), OUT/pages-NAME/pictures a picture of each.

OUT/times.json has every step, OUT/go.json the wall-clock times. --air uses finished air gaps in place of making them. The same line carries on after a stop, and then says the time isn't clean."""
import argparse
import json
import os
import subprocess
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent


def main():
    ask = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ask.add_argument("pipeline", type=lambda p: Path(p).resolve()), ask.add_argument("judge"), ask.add_argument("out", type=lambda p: Path(p).resolve())
    ask.add_argument("--weights", type=Path, default=HERE.parent / "network.pt", help="the embedding network; the one that comes with turnfield if left out")
    ask.add_argument("--scan", type=Path, help="where the scan is kept, if it's here already")
    ask.add_argument("--learned-air", type=lambda p: Path(p).resolve(), help="heads.pt: read the air gaps from the embeddings (faces.py), in place of following them in the scan")
    ask.add_argument("--edges", type=lambda p: Path(p).resolve(), help="edges.pt: the network marks where papyrus meets air (edges.py), and the air gaps are followed there, in place of in the scan")
    ask.add_argument("--air", type=Path), ask.add_argument("--air-at-once", default="5")
    ask.add_argument("--roll", type=Path), ask.add_argument("--like"), ask.add_argument("--name", default="2.0")
    ask.add_argument("--plies-by", type=lambda p: Path(p).resolve(), help="drawing.pt: which ply of a lap is its page is read from the embeddings (plies.py), not taken by rule")
    ask.add_argument("--by-patches", action="store_true", help="count by patches and links in place of cells"), ask.add_argument("--beside", help="with --by-patches: turnfield 1.0's readings, to find a pace by")
    ask.add_argument("--every", default="168"), ask.add_argument("--levels", default="1", help="how many times each height's pace is set from the count, and the count made again"), ask.add_argument("--no-numbers", action="store_true")
    ask.add_argument("--workers", type=int, default=max(1, (os.cpu_count() or 4) - 2))
    args, more = ask.parse_known_args()
    out, name, roll = args.out, args.name, (args.roll or args.pipeline / "rolls/PHerc1667.json").resolve()
    scan, air, kept = (args.scan or out / "scan").resolve(), (args.air or out / "airgaps").resolve(), out / "go.json"
    if args.learned_air:
        if args.air or args.no_numbers or args.by_patches or not args.learned_air.exists():
            raise SystemExit("STOPPED: --learned-air needs a file of heads, the embeddings and the count by cells, and takes the place of --air")
        air = out / "airgaps-learned"
    if args.edges:
        if args.air or args.learned_air or not args.edges.exists():
            raise SystemExit("STOPPED: --edges needs a file of weights, and takes the place of --air and --learned-air")
        air = out / "airgaps-edges"
    if args.plies_by and (args.no_numbers or not args.plies_by.exists()):
        raise SystemExit("STOPPED: --plies-by needs a file of weights, and the embeddings")
    if not args.weights.exists():
        raise SystemExit(f"STOPPED: no network at {args.weights}")
    out.mkdir(parents=True, exist_ok=True)
    took = json.loads(kept.read_text()) if kept.exists() else dict(clean=True, steps={})
    took["clean"] &= not took["steps"].get("begun")
    took["steps"]["begun"] = 1
    save = lambda: kept.write_text(json.dumps(took, indent=1))
    save()
    line = lambda script, *rest: [sys.executable, "-u", str(HERE / script), *map(str, rest)]

    def run(what, command):
        begun = time.time()
        print(f"\n{time.strftime('%H:%M:%S')} === {what}", flush=True)
        try:
            subprocess.run(command, check=True)
        finally:
            took["steps"][what] = round(took["steps"].get(what, 0) + time.time() - begun, 1)
            save()

    run("fetching the scan", line("fetch.py", args.pipeline, roll, scan))
    making = None
    if not args.air and not args.learned_air:
        (air / "failed").unlink(missing_ok=True)
        log = open(out / "airs.log", "a")
        making = subprocess.Popen(line("airs.py", args.pipeline, roll, scan, air, "--at-once", args.air_at_once, *(["--edges", out / f"edges-{name}"] if args.edges else [])), stdout=log, stderr=log)
    shared = ["--scan", scan, "--roll", roll]
    counting = line("whole.py", args.pipeline, args.judge, out, "--name", name, "--workers", args.workers, *shared, "--count-from", args.weights.resolve(), "--as-said", "--sweep", "--every", args.every, *(["--levels", args.levels, *(["--beside", args.beside] if args.beside else [])] if args.by_patches else ["--cells"]), *([] if args.no_numbers else ["--numbers"]), *(["--learned-air", args.learned_air] if args.learned_air else ["--air", air]), *(["--air-coming"] if making else []), *(["--edges", args.edges] if args.edges else []), *more)
    begun = time.time()
    print(f"\n{time.strftime('%H:%M:%S')} === patches, reading, air gaps and count", flush=True)
    counted = subprocess.Popen(counting)
    try:
        while counted.poll() is None:
            if making and making.poll():
                air.mkdir(exist_ok=True)
                (air / "failed").touch()
            time.sleep(1)
        if counted.returncode:
            raise SystemExit(counted.returncode)
    finally:
        for one in (counted, making):
            if one and one.poll() is None:
                one.terminate()
        took["steps"]["patches, reading, air gaps and count"] = round(took["steps"].get("patches, reading, air gaps and count", 0) + time.time() - begun, 1)
        save()
    pages, jobs = out / f"pages-{name}", max(1, min(args.workers, 18))
    run("pages and pictures", line("pages.py", args.pipeline, out, out / "turns" / name, pages, "--jobs", jobs, *shared, *(["--like", args.like] if args.like else []), *(["--plies-by", args.plies_by, "--numbers", out / f"numbers-{name}"] if args.plies_by else [])))
    run("confidence", line("confidence.py", args.pipeline, out, "--name", name, "--roll", roll, "--jobs", jobs))
    steps = json.loads((out / "times.json").read_text())
    print("\ninside patches, reading and count:", *(f"{seconds:8.0f} s  {what}" for what, seconds in steps.items()), sep="\n")
    if not args.air:
        print(f"{json.loads((air / 'done.json').read_text())['seconds']:8.0f} s  air gaps, " + ("from the embeddings, beside the first count" if args.learned_air else "beside the reading"))
    own = [k for k in took["steps"] if k != "begun"]
    total = sum(took["steps"][k] for k in own if k in ("patches, reading, air gaps and count", "pages and pictures", "confidence"))
    print("\nby the clock:", *(f"{took['steps'][k]:8.0f} s  {k}" for k in own), f"{total:8.0f} s  scan on disk to pages, {total / 60:.1f} minutes" + ("" if took["clean"] else " (stopped and carried on, so not a clean time)") + (" (air gaps were ready made)" if args.air else ""), sep="\n", flush=True)


if __name__ == "__main__":
    main()
