"""Draw every lap of a counted roll as a surface the Vesuvius Challenge's tools open (tifxyz).

Run it on the folder `turnfield` wrote. It traces the papyrus in the scan as points, gives each point its turn from the count,
fits a sheet to each lap and lays it flat, then cuts what shouldn't be there: sheet over air, on another lap, or past the counted heights."""

import argparse
import json
import os
import shutil
from concurrent.futures import ProcessPoolExecutor, as_completed
from contextlib import contextmanager
from functools import partial
from multiprocessing import get_context
from pathlib import Path

import numpy as np

from .laps import cuts, numbering
from .laps.lap import draw as draw_lap
from .laps.scroll import Scroll, folder
from .laps.tracing import trace
from .roll import Roll


ONE_CORE = dict.fromkeys(("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMBA_NUM_THREADS"), "1")


@contextmanager
def one_core_each():
    """Processes started in here keep their sums to one core, as several run at once.

    OpenBLAS goes by its own setting before OMP's. With all cores in every process, a lap's banded solves took 90 times as long."""
    before = {name: os.environ.get(name) for name in ONE_CORE}
    os.environ.update(ONE_CORE)
    try:
        yield
    finally:
        for name, value in before.items():
            if value is None:
                os.environ.pop(name, None)
            else:
                os.environ[name] = value


def each(jobs, work, *lists, kept=False, far=lambda done, of: None):
    """As map(work, *lists), `jobs` at once. The first to fail stops the run.

    Each call has a process of its own, so big work gives its memory back. With `kept` processes are used again, which saves starting them.
    far is told how many are done, and of how many."""
    with one_core_each(), ProcessPoolExecutor(jobs, mp_context=get_context("spawn"), max_tasks_per_child=None if kept else 1) as pool:
        answers = {pool.submit(work, *given): given for given in zip(*lists)}
        for done, answer in enumerate(as_completed(answers), 1):
            try:
                answer.result()
            except Exception as error:
                pool.shutdown(cancel_futures=True)
                raise RuntimeError(f"{getattr(work, 'func', work).__name__} failed for {answers[answer][0]}: {error}") from error
            far(done, len(answers))
        return [answer.result() for answer in answers]


def silent(what, a, b):
    """Stands in where nobody asks how far the work is: `stage` as `draw` takes it."""
    return lambda done, of: None


def all_laps(turns, offset):
    count = np.load(turns, mmap_mode="r")
    return int(np.floor(np.nanmin(count))) - offset, int(np.ceil(np.nanmax(count))) - offset - 1


def cut(scroll, clean, drawn, final, jobs, stage=silent):
    """Every lap drawn so far, less what shouldn't be there, in a folder made afresh. Returns the laps."""
    laps = sorted(int(path.name[1:]) for path in drawn.glob("w*") if (path / "numbers.json").exists())
    part = final.with_name("part")
    shutil.rmtree(part, ignore_errors=True)
    part.mkdir()
    outer = [lap for lap in laps if lap - 1 in laps]
    verdicts = each(jobs, partial(cuts.contested, scroll, clean, drawn), outer, kept=True, far=stage("looking for papyrus drawn twice, laps", 0.8, 0.9))
    gone = cuts.given_up(outer, verdicts)
    (part / "neighbours.json").write_text(json.dumps([about for _, _, about in verdicts], indent=0))
    each(jobs, partial(cuts.finished, scroll, clean, drawn, part), laps, [gone.get(lap) for lap in laps], kept=True, far=stage("cutting what lies over air, on another lap or loose, laps", 0.9, 1))
    shutil.rmtree(final, ignore_errors=True)
    part.rename(final)
    return laps


def draw(scroll, turns, work, laps, jobs=3, traced=None, stage=silent):
    """From the scan to finished laps in work/final. Everything finished is kept, so it can be stopped and started again.

    traced: the folder of traced points, if they are kept somewhere else.
    stage: given a stage's name and the stretch of the whole it covers, gives what to tell how many of its pieces are done."""
    traced = traced or work / "traced"
    numbered, clean, drawn, final = (work / name for name in ("num", "clean", "drawn", "final"))
    for path in (numbered, clean, drawn):
        path.mkdir(parents=True, exist_ok=True)
    print("tracing papyrus", flush=True)
    trace(scroll, traced)
    if not (clean / "done").exists():
        print("numbering points", flush=True)
        start = numbering.beginning(scroll, turns, traced)
        each(jobs, partial(numbering.number, scroll, turns, traced, numbered, start), scroll.slabs, kept=True, far=stage("numbering points, slabs", 0, 0.1))
        each(jobs, partial(numbering.without_rim, scroll, numbered, clean), scroll.slabs, far=stage("cleaning points, slabs", 0.1, 0.2))
        (clean / "done").touch()
        shutil.rmtree(numbered)  # gigabytes, and only the points without their rim are used from here
    print("drawing laps", flush=True)
    left = [lap for lap in laps if not (folder(drawn, lap) / "numbers.json").exists()]
    each(jobs, partial(draw_lap, scroll, clean, drawn), left[::-1], kept=True, far=stage("drawing laps", 0.2, 0.8))  # the longest first, so that none is left running alone
    print("cutting", flush=True)
    done = cut(scroll, clean, drawn, final, jobs, stage)
    print(f"{len(done)} laps in {final}")


def main():
    parser = argparse.ArgumentParser(prog="turnfield-laps", description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("count", type=Path, help="the folder turnfield wrote")
    parser.add_argument("--air-below", type=float, required=True, help="grey level under which a place is air; 75 for PHerc. 1667's scan")
    parser.add_argument("--voxel-um", type=float, required=True, help="size of a voxel at the level that was counted, in micrometres")
    parser.add_argument("--rim", type=float, default=0, help="drop points this many voxels from the masked outside, if the scan keeps its container's wall")
    parser.add_argument("--first", type=int, help="first lap to draw; all of them if left out")
    parser.add_argument("--last", type=int)
    parser.add_argument("--offset", type=int, default=0, help="whole turns taken off the count to name the laps")
    parser.add_argument("--wide-from", type=int, default=10**6, help="laps from this one out are drawn a little past their ends")
    parser.add_argument("--name", help="written into the surfaces; the scroll's name by default")
    parser.add_argument("--winding", type=int, choices=(1, -1), help="the way the roll winds, if roll.json doesn't say: as turnfield printed it")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--jobs", type=int, default=3, help="laps drawn at once, about 4 GB each at 7 cm of height")
    args = parser.parse_args()
    roll, work, turns = Roll.load(args.count / "roll.json"), args.count / "laps", args.count / f"turns-seed{args.seed}.npy"
    roll = roll.wound(args.winding) if args.winding else roll
    scroll = Scroll(roll, args.name or roll.scan.split("/")[0], args.voxel_um, args.air_below, args.rim, args.offset, args.wide_from, work / "chunks")
    first, last = all_laps(turns, args.offset)
    laps = range(first if args.first is None else args.first, (last if args.last is None else args.last) + 1)
    draw(scroll, turns, work, laps, args.jobs)


if __name__ == "__main__":
    main()
