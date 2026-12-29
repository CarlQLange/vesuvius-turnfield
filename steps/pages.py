"""Flat pages from turnfield 2.0's own count: papyrus points and the lap each patch was given, with nothing of 1.0's network.

    python pages.py PIPELINE BOX TURNS OUT [--laps -20 -5] [--jobs 4] [--no-pictures]

BOX holds patches/, as patches.py makes them. TURNS holds whole.npy, i4, a row for every patch, tile after tile in order of name (a patch's turn is winding x angle + whole),
and joined.npy, false for patches that hang on to nothing. OUT/final gets a folder a lap (tifxyz), OUT/pictures a picture of each. Laps already drawn are kept.
The scan is fetched once, for all laps. Point --scan at the folder the patches were cut from and nothing is fetched at all."""
import argparse
import json
import os
import shutil
import sys
import time
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor, as_completed
from functools import partial
from multiprocessing import get_context
from pathlib import Path

import numpy as np

ROUND, REST = 1, 3  # layers of patches: fibres round the roll; papyrus that's in neither layer
SMALL = 100  # points a bit of sheet needs to be believed
LEAST = 2000  # points a lap needs to be worth drawing


def numbered(tile, whole, on, box, roll, layers, field=None, shift=0):
    """A tile's points, x y z, and the turn of each."""
    with np.load(box / "patches" / tile) as f:
        place, of, angle, layer = f["place"], f["of"], f["angle"], f["layer"]
    keep = (on & np.isin(layer, layers))[of]
    place, of = place[keep], of[keep]
    here = roll.angle(*place.T.astype(float)) - angle[of]
    turned = angle[of].astype(float) + here - np.rint(here)
    laps = whole[of] if field is None else field.whole(place, turned, whole[of] - shift) + shift
    return place[:, ::-1], (laps + roll.winding * turned).astype("f4")


def scraps(files, box, whole, winding, small, field=None):
    """Which patches are in bits of sheet too small to believe: fewer than `small` points, counting on through neighbours on the same lap.
    With a field, by how far the count itself goes between two neighbours: laps rounded patch by patch part wherever a sheet drifts over the edge of its lap."""
    from scipy.sparse import coo_matrix
    from scipy.sparse.csgraph import connected_components

    size, angle, first, pairs, drift = [], [], {}, [], []
    for file in files:
        with np.load(file) as f:
            start = sum(map(len, size))
            size.append(f["points"]), angle.append(f["angle"])
            if field is not None:
                drift.append(field.drift(f["at"], f["angle"]))
        with np.load(box / "links" / file.name) as f:
            beside = (f["kind"] & 1) > 0
            pairs.append((f["a"][beside], f["b"][beside]))
        if len(pairs[-1][0]):
            first[int(pairs[-1][0][0]) >> 20] = start
    size, angle = np.concatenate(size), np.concatenate(angle).astype(float)
    a, b = (np.concatenate(v) for v in zip(*pairs))
    code, start = (np.array(v) for v in zip(*sorted(first.items())))
    row = lambda v: start[np.searchsorted(code, v >> 20).clip(max=len(code) - 1)] + (v & (1 << 20) - 1)
    known = np.isin(b >> 20, code)
    a, b = row(a[known]), row(b[known])
    turned = angle[b] - angle[a]
    step = np.rint(winding * (turned - np.rint(turned) - turned))
    if field is None:
        same = whole[b] - whole[a] == step
    else:
        lap = np.concatenate(drift)
        same = np.abs(lap[b] - lap[a] - step) < 0.5  # no answer is never the same
    part = connected_components(coo_matrix((np.ones(same.sum(), "u1"), (a[same], b[same])), (len(size), len(size))), directed=False)[1]
    return np.bincount(part, size)[part] < small


def points(scroll, box, turns, clean, layers, threads, small, like=None, page=None):
    """Every numbered point, in order of turn, a file for each row of tiles. Returns how many there are on each lap."""
    from field import Field
    from turnfield.laps.points import save

    rows, many, first = {}, {}, 0
    whole, on = np.load(turns / "whole.npy"), np.load(turns / "joined.npy").astype(bool)
    field, shift = Field.of(turns, scroll.roll.winding), 0
    if like:  # counts start anywhere, so lap names are made to agree
        both = on & np.load(like / "joined.npy").astype(bool)
        shift = int(np.median(np.load(like / "whole.npy")[both] - whole[both]))
        whole = whole + shift
    files = sorted(f for f in (box / "patches").glob("[0-9]*.npz") if (box / "links" / f.name).exists())  # a tile with no papyrus has no links
    on &= ~scraps(files, box, whole, scroll.roll.winding, small, field)
    if page is not None:
        on &= page > 0.5
    for file in files:
        with np.load(file) as f:
            last = first + len(f["angle"])
        rows.setdefault(file.name.split("-")[0], []).append((file.name, whole[first:last], on[first:last]))
        first = last
    if first != len(whole):
        raise ValueError(f"{len(whole)} turns for {first} patches")
    with ThreadPoolExecutor(threads) as pool:
        for row, tiles in rows.items():
            xyz, turn = (np.concatenate(v) for v in zip(*pool.map(partial(numbered, box=box, roll=scroll.roll, layers=layers, field=field, shift=shift), *zip(*tiles))))
            if not len(turn):  # the tips of the roll can have nothing worth believing
                continue
            order = np.argsort(turn, kind="stable")
            save(clean, str(int(row)), scroll.mirror(xyz[order]), turn[order])
            for lap, n in zip(*np.unique(np.floor(turn).astype(int), return_counts=True)):
                many[int(lap)] = many.get(int(lap), 0) + int(n)
    return many


def main():
    ask = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ask.add_argument("pipeline", type=Path)
    ask.add_argument("box", type=Path)
    ask.add_argument("turns", type=Path)
    ask.add_argument("out", type=Path)
    ask.add_argument("--roll", type=Path, help="the pipeline's rolls/PHerc1667.json if left out")
    ask.add_argument("--laps", type=int, nargs=2, help="first and last; every lap with papyrus if left out")
    ask.add_argument("--layers", type=int, nargs="+", default=[ROUND])
    ask.add_argument("--small", type=int, default=SMALL, help="points a bit of sheet needs to be believed")
    ask.add_argument("--like", type=Path, help="another turns folder of the same box, to name the laps as it does")
    ask.add_argument("--plies-by", type=Path, help="drawing.pt: which ply of a lap is its page is read from the embeddings (plies.py). Left out, the innermost is taken by rule")
    ask.add_argument("--numbers", type=Path, help="with --plies-by: the folder of embeddings")
    ask.add_argument("--jobs", type=int, default=4)
    ask.add_argument("--scan", type=Path, help="where the scan is kept on disk; TURNFIELD_KEEP if left out, or else OUT/scan")
    ask.add_argument("--no-pictures", action="store_true")
    args = ask.parse_args()
    sys.path[:0] = [str(args.pipeline), str(args.pipeline / "parts")]
    os.environ["TURNFIELD_KEEP"] = str((args.scan or Path(os.environ.get("TURNFIELD_KEEP") or args.out / "scan")).resolve())
    from turnfield.laps.lap import draw
    from turnfield.laps.scroll import Scroll, folder
    from turnfield.roll import Roll
    from turnfield import surfaces

    begun = time.time()
    clock = lambda what: print(f"{time.time() - begun:6.1f} s  {what}", flush=True)
    spec = json.loads((args.roll or args.pipeline / "rolls/PHerc1667.json").read_text())
    os.environ["TURNFIELD_ONLY"] = f"{spec['scan'].rstrip('/').split('/')[-1]},{spec['lo'][0]},{spec['hi'][0]}"  # never read past the roll's own heights
    scroll = Scroll(Roll.of(spec), spec["scan"].split("/")[0], spec["voxel_um"], spec["air_below"])
    clean, drawn, final = (args.out / name for name in ("clean", "drawn", "final"))
    for path in (clean, drawn):
        path.mkdir(parents=True, exist_ok=True)
    with ProcessPoolExecutor(args.jobs, mp_context=get_context("spawn"), initializer=warm, initargs=(sys.path[:],)) as pool:
        surfaces.each = partial(shared_out, pool)
        with surfaces.one_core_each():
            for _ in range(args.jobs):  # each starts a worker
                pool.submit(int)
        if not (clean / "laps.json").exists():
            page = None
            if args.plies_by:
                from plies import plies

                page = plies(args.box, args.turns, args.numbers, args.plies_by, scroll.roll.winding, args.layers, args.jobs)
                np.save(args.out / "page.npy", page.astype("f2"))
            many = points(scroll, args.box, args.turns, clean, args.layers, args.jobs, args.small, args.like, page)
            (clean / "laps.json").write_text(json.dumps(many))
        many = {int(lap): n for lap, n in json.loads((clean / "laps.json").read_text()).items()}
        first, last = args.laps or (min(many), max(many))
        laps = [lap for lap in sorted(many) if first <= lap <= last and many[lap] >= LEAST]
        clock(f"{sum(many.values()):,} points numbered, {len(laps)} laps to draw")
        fetched, wanted = bring(scroll, clean)
        clock(f"scan here: {wanted:,} chunks, {fetched:,} of them fetched now")
        left = [lap for lap in laps if not (folder(drawn, lap) / "numbers.json").exists()]
        far = lambda what: lambda done, of: clock(f"{what}: {done} of {of}")
        surfaces.each(args.jobs, partial(draw, scroll, clean, drawn, chosen=args.plies_by is not None), left[::-1], kept=True, far=far("laps drawn"))
        surfaces.cut(scroll, clean, drawn, final, args.jobs)
        clock("laps cut to where there's papyrus")
        if not args.no_pictures:
            pictures(scroll, final, args.out / "pictures", pool)
            clock("pictures")


def warm(where):
    """What every worker needs, loaded once. It takes seconds on Windows, so the workers start while the points are being numbered, and stay for every stage."""
    sys.path[:] = [*where, *(p for p in sys.path if p not in where)]
    import turnfield.laps.cuts, turnfield.laps.lap, turnfield.pictures  # noqa: F401, E401


def shared_out(pool, jobs, work, *lists, kept=True, far=lambda done, of: None):
    """turnfield.surfaces.each, on workers that are there already."""
    answers = {pool.submit(work, *given): given for given in zip(*lists)}
    for done, answer in enumerate(as_completed(answers), 1):
        try:
            answer.result()
        except Exception as error:
            pool.shutdown(cancel_futures=True)
            raise RuntimeError(f"{getattr(work, 'func', work).__name__} failed for {answers[answer][0]}: {error}") from error
        far(done, len(answers))
    return [answer.result() for answer in answers]


def bring(scroll, clean, at_once=48, side=128, near=12):
    """Has all the scan the laps run through on disk, each chunk fetched once. Otherwise every lap fetches its own, and mostly waits."""
    from turnfield.scan import Scan

    scan = Scan(scroll.place, workers=at_once)
    marked = np.zeros([-(-n // side) for n in scan.shape], bool)
    edge = np.array(marked.shape) - 1

    def mark(file):
        places = scroll.mirror(np.load(file)[::5])[:, ::-1]
        ends = [((places + reach) // side).astype("i4").clip(0, edge) for reach in (-near, near)]
        for step in np.ndindex(2, 2, 2):
            marked[tuple(ends[s][:, k] for k, s in enumerate(step))] = True

    with ThreadPoolExecutor(8) as pool:
        list(pool.map(mark, clean.glob("*.xyz.npy")))
    wanted = np.argwhere(marked)
    folder = scan.shared(".zarray").parent
    here = {f.name for f in os.scandir(folder)} if folder.exists() else set()  # one look at the folder: asking after every chunk by itself takes minutes on Windows
    names = [name for name in (scan.name(index) for index in wanted.tolist() if not scan.shut(index)) if scan.shared(name).name not in here]
    with ThreadPoolExecutor(at_once) as pool:
        for done, _ in enumerate(pool.map(lambda name: scan.fetch(name) and None, names), 1):
            if done % 500 == 0:
                print(f"          scan: {done:,} of {len(names):,} chunks fetched", flush=True)
    return len(names), len(wanted)


def pictures(scroll, final, out, pool):
    from turnfield.pictures import draw, together, widest

    shutil.rmtree(out, ignore_errors=True)
    out.mkdir(parents=True)
    names = sorted((p.parent.name for p in final.glob("w*/meta.json")), key=lambda n: int(n[1:]) * -scroll.roll.winding)
    work = partial(draw, scroll=scroll, laps=final, out=out, deep=2, most=widest(names, scroll, final), sure=None)
    plain, _ = zip(*pool.map(work, names))
    together(plain, out / "all.png")


if __name__ == "__main__":
    main()
