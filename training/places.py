"""Five short trainings, alike but for where each point picks its own places to look: nowhere, one layer, or all three.

    python -u places.py out/lessons out/places [--steps 1500]

Finished ones are skipped and a stopped one carries on. Ends with a table."""

import argparse
import json
import subprocess
import sys
from pathlib import Path

ask = argparse.ArgumentParser()
ask.add_argument("lessons", type=Path)
ask.add_argument("out", type=Path)
ask.add_argument("--steps", type=int, default=1500)
ask = ask.parse_args()
ask.out.mkdir(parents=True, exist_ok=True)

here, rows = Path(__file__).parent, []
for places in ([], ["coarse"], ["fine"], ["middle"], ["fine", "middle", "coarse"]):
    name = "-".join(places) or "nowhere"
    folder = ask.out / name
    if not (folder / "finished").exists():
        print(f"--- {name}", flush=True)
        told = ["--steps", ask.steps, "--hours", 24, "--look", 1e6, "--places", *places]
        if subprocess.run([sys.executable, "-u", here / "train_points.py", ask.lessons, folder, *map(str, told)]).returncode:
            sys.exit(f"{name} stopped with an error; the same command carries on")
        if (folder / "STOP").exists():
            sys.exit("stopped; take the file STOP away and the same command carries on")
        (folder / "finished").touch()
    last = [l for l in map(json.loads, (folder / "looks.jsonl").read_text().splitlines()) if l["kind"] == "look"][-1]
    right = {k: v["hard"] for k, v in last["scores"]["sheet"].items()}
    rows.append(f"{name:20} hidden scan got back {last['explained']['short']:.3f}  hard pairs {right}  minutes {last['minutes']}  reach {last['reach']}")
    print(rows[-1], flush=True)
print("\n".join(["", *rows]))
