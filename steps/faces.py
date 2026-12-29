"""Air gaps read from the embeddings: long faces grown from what the heads say of patches beside each other. Nothing here reads the scan.

    python faces.py GO OUT NAME HEADS.pt INTO [--workers 8] [--weights NET.pt] [--facing] [--how share]

OUT holds patches, links and numbers-NAME (whole.py --sweep --cells --numbers). INTO/sheets gets a file a layer of tiles: face, at, turn, just as turnfield 1.0's follow.airgaps writes them, so INTO serves as --air. INTO/done.json comes last, INTO/failed if it breaks.
Growing is 1.0's own: the surest joins first, all evidence between two pieces averaged, and no face may pass one angle twice.
--weights: the network OUT was read with. The heads must have been fitted on it, which embedding.pt beside them tells. Layers already made are kept.
--facing, or T2_FACING=1: also take what the heads say against one face from pairs that face each other. Three times the work."""
import argparse, ctypes, hashlib, json, os, shutil, sys, threading, time
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor
from functools import lru_cache
from pathlib import Path
import numpy as np

ALONG = 2.5  # voxels off the sheet, of patches beside each other along it
NEAR, FAR = 3, 20  # voxels off the sheet, of patches facing each other
HOW = "share"  # how an answer counts, see used()
LEAST = 20  # patches in a face
SLACK, SHARE = 1, 0.002  # places at one angle twice that a join may still have, and as a share of the smaller piece. Slack 1 beat 0 on held-out PHerc. 139
GROWING = 4  # layers grown at once: each takes about 2 GB
ptr = lambda a: a.ctypes.data_as(ctypes.c_void_p)


def set_up(go, out):
    where = [str(Path(__file__).resolve().parent), *(str(go / p) for p in ("steps", "parts", "."))]
    sys.path[:] = [*where, *(p for p in sys.path if p not in where)]
    os.environ["TILES"] = json.dumps(json.loads((out / "box.json").read_text())["TILES"])


def saved(path, **arrays):
    half = path.with_suffix(".part")
    with open(half, "wb") as f:
        np.savez(f, **arrays)
    half.replace(path)


@lru_cache(1)
def net(path):
    import torch
    import heads
    torch.set_num_threads(1)
    made = heads.Heads()
    made.load_state_dict(torch.load(path, map_location="cpu", weights_only=False)["model"])
    return made.eval()


def used(how, same, one):
    """How much an answer speaks for one face, and how much it counts. Two pieces join where what speaks for it is over .3 of what counts."""
    if how == "sure":  # only pairs that more likely than not lie on a face
        yes = np.where(same > 0.5, same - one, 0)
        return yes, yes
    if how == "half":  # an unlikely pair speaks against
        return 2 * (same - one) - 1, np.ones_like(same)
    if how == "share":  # an unlikely pair is no help
        return same - one, np.ones_like(same)
    return same - one, same + one  # "all": an unlikely pair hardly counts, for or against


def evidence(job):
    """What the heads say of a tile's pairs that lie along one sheet and in its layer: a, b, how much for one face, and how much it counts."""
    go, out, name, weights, tile, there, into, facing, how = job
    file = into / tile
    if file.exists():
        with np.load(file) as d:
            return d["told"]
    set_up(go, out)
    import heads, loop, whole
    with np.load(out / "links" / tile) as d:
        a, b, many = d["a"], d["b"], d["many"]
    inside = np.isin(a >> 20, there) & np.isin(b >> 20, there)
    a, b, many = a[inside], b[inside], many[inside]
    none = dict(a=np.zeros(0, "i8"), b=np.zeros(0, "i8"), score=np.zeros(0, "f4"), counts=np.zeros(0, "f4"))
    if not len(a):
        saved(file, **none, told=np.zeros(2, "i8"))
        return np.zeros(2, "i8")
    ids = np.unique(np.r_[a, b])
    at, out_of = np.zeros((len(ids), 3), "f4"), np.zeros((len(ids), 3), "f4")
    for code in np.unique(ids >> 20):
        on = ids >> 20 == code
        with np.load(out / "patches" / loop.named(loop.tile_of(code))) as d:
            at[on], out_of[on] = d["at"][ids[on] & 0xFFFFF], d["out"][ids[on] & 0xFFFFF] / np.float32(127)
    i, j = np.searchsorted(ids, a), np.searchsorted(ids, b)
    mean = out_of[i] + out_of[j]
    mean /= np.linalg.norm(mean, axis=1)[:, None] + 1e-6
    off = np.abs(((at[j] - at[i]) * mean).sum(1))
    along = (off < ALONG) & ((out_of[i] * out_of[j]).sum(1) > 0.5)
    use = along | (off > NEAR) & (off < FAR) if facing else along
    a, b, many, i, j, along = (v[use] for v in (a, b, many, i, j, along))
    try:
        numbers = whole.embedded(out, name, np.array([int(k) for k in tile[:-4].split("-")]), ids)[:, :128]
    except SystemExit:  # nothing was read near this tile
        numbers = None
    if numbers is None or not len(a):
        saved(file, **none, told=np.array([len(a), 0]))
        return np.array([len(a), 0])
    read = np.isfinite(numbers[i, 0]) & np.isfinite(numbers[j, 0])
    say, sheet = heads.answers(net(weights), numbers, at[:, ::-1].astype("f8"), out_of[:, ::-1].astype("f8"), np.c_[i, j])
    touch = np.clip(many / 4, 0.1, 1.5) * read
    yes, much = used(how, say[:, 0], say[:, 1])
    score = np.where(along, yes, sheet - 1) * touch
    counts = np.where(along, much, 1 - sheet) * touch
    keep, told = counts > 0, np.array([len(a), int(read.sum())])
    saved(file, a=a[keep], b=b[keep], score=score[keep].astype("f4"), counts=counts[keep].astype("f4"), told=told)
    return told


def grown(at, normal, angle, a, b, score, counts):
    """The face of every patch, or -1, and its angle unbroken along the face."""
    from turnfield.airgaps.native import merger

    n, real, whole = len(at), ctypes.c_double, ctypes.c_int64
    a, b, score, counts = a.astype("i4"), b.astype("i4"), score.copy(), counts.copy()
    layer, face, off = ((at[:, 0] - at[:, 0].min()) // 8).astype("i4"), np.empty(n, "i4"), np.empty(n, "i4")
    merger()(whole(n), whole(len(a)), *map(ptr, (a, b, score, counts, at, normal, angle, layer)), real(0.3), real(8), real(3), real(SLACK), real(SHARE), 1, whole(720), whole(int(layer.max()) + 1), ptr(face), ptr(off), 0)
    return np.where(np.bincount(face, minlength=n)[face] >= LEAST, face, -1), angle + off


def layer(job):
    """All the faces of one layer of tiles."""
    go, out, here, from_, file = job
    begun = time.time()
    set_up(go, out)
    import loop
    from turnfield.roll import Roll

    roll = Roll.of(json.loads((out / "box.json").read_text())["roll"])
    codes = np.array([loop.number([int(k) for k in t[:-4].split("-")]) >> 20 for t in here])
    kept, sizes = [], []
    for t in here:
        with np.load(out / "patches" / t) as d:
            kept.append((d["at"], d["out"] / np.float32(127), d["angle"] - np.rint(d["angle"]))), sizes.append(len(d["at"]))
    at, normal, angle = (np.ascontiguousarray(np.concatenate(v), "f4") for v in zip(*kept))
    del kept
    starts, order = np.cumsum([0, *sizes]), np.argsort(codes)
    rank = lambda ids: starts[order[np.searchsorted(codes[order], ids >> 20)]] + (ids & 0xFFFFF)
    found = []
    for t in here:
        with np.load(from_ / t) as d:
            found.append((rank(d["a"]), rank(d["b"]), d["score"], d["counts"]))
    a, b, score, counts = (np.concatenate(v) for v in zip(*found))
    del found
    empty = dict(face=np.zeros(0, "i4"), at=np.zeros((0, 3), "f4"), turn=np.zeros(0, "f4"))
    if not len(a):
        saved(file, **empty)
        return 0, len(at), time.time() - begun
    face, turn = grown(at, normal, angle, a, b, score, counts)
    of_all, face = np.unique(face, return_inverse=True)
    face = face - (of_all[0] < 0)  # loose patches stay -1
    rows = []
    for t, start in zip(here, starts):  # one row for each face in each cube of 8 voxels. Points stay within a voxel or two of their tile, so few cubes are shared
        with np.load(out / "patches" / t) as d:
            place, of = d["place"], d["of"] + start
        on = face[of] >= 0
        place, of = place[on], of[on]
        if not len(of):
            continue
        cy, cx = roll.middle(place[:, 0])
        now = np.arctan2(place[:, 1] - cy, place[:, 2] - cx) / 2 / np.pi - turn[of]
        now = turn[of] + now - np.rint(now)
        cube = np.floor(place / 8).astype("i8")
        low = cube.min(0)
        size = cube.max(0) - low + 1
        cube -= low
        key = ((face[of].astype("i8") * size[0] + cube[:, 0]) * size[1] + cube[:, 1]) * size[2] + cube[:, 2]
        u, i, n = np.unique(key, return_inverse=True, return_counts=True)
        mean = lambda v: (np.bincount(i, v, len(n)) / n).astype("f4")
        rows.append((np.floor_divide(u, int(size.prod())).astype("i4"), np.stack([mean(v) for v in place.T], 1), mean(now)))
    saved(file, **(dict(zip(("face", "at", "turn"), (np.concatenate(v) for v in zip(*rows)))) if rows else empty))
    return int(face.max()) + 1, len(at), time.time() - begun


def main():
    ask = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    path = lambda p: Path(p).resolve()
    ask.add_argument("go", type=path), ask.add_argument("out", type=path), ask.add_argument("name"), ask.add_argument("heads", type=path), ask.add_argument("into", type=path)
    ask.add_argument("--workers", type=int, default=8), ask.add_argument("--weights", type=path), ask.add_argument("--facing", action="store_true", default=os.environ.get("T2_FACING") == "1"), ask.add_argument("--how", choices=("all", "share", "half", "sure"), default=os.environ.get("T2_HOW", HOW))
    args = ask.parse_args()
    (args.into / "sheets").mkdir(parents=True, exist_ok=True)
    (args.into / "failed").unlink(missing_ok=True)
    try:
        made(args)
    except BaseException:
        (args.into / "failed").touch()
        raise


def fitting(heads, weights):
    """Whether the heads were fitted on these weights."""
    import torch

    if torch.load(heads, map_location="cpu", weights_only=False)["fitted_to"] != hashlib.sha256(weights.read_bytes()).hexdigest():
        raise SystemExit(f"STOPPED: {heads.name} was fitted on another network than {weights.name}")


def made(args):
    if args.weights:
        fitting(args.heads, args.weights)
    set_up(args.go, args.out)
    import loop
    from turnfield.airgaps.native import merger

    merger()  # built once here, not by every worker
    tiles = [t for t, n in sorted(json.loads((args.out / "sizes.json").read_text()).items()) if n]
    if not (args.out / f"numbers-{args.name}").is_dir() or any(not (args.out / "links" / t).exists() for t in tiles):
        raise SystemExit(f"STOPPED: no embeddings kept for {args.name}, or tiles without links")
    begun, half = time.time(), args.into / "part"
    half.mkdir(exist_ok=True)
    rows = {}
    for t in tiles:
        rows.setdefault(int(t.split("-")[0]), []).append(t)
    todo = {row: here for row, here in rows.items() if not (args.into / "sheets" / f"{row * loop.SIDE[0]}.npz").exists()}
    told, done, room, lock = np.zeros(2), [0], threading.Semaphore(GROWING), threading.Lock()
    with ProcessPoolExecutor(args.workers) as pool, ThreadPoolExecutor(2 * GROWING) as threads:
        asked = {row: [pool.submit(evidence, (args.go, args.out, args.name, args.heads, t, np.array([loop.number([int(k) for k in u[:-4].split("-")]) >> 20 for u in here]), half, args.facing, args.how)) for t in here] for row, here in todo.items()}

        def finish(row):
            answers = sum(job.result() for job in asked[row])
            with room:
                many, patches, _ = pool.submit(layer, (args.go, args.out, todo[row], half, args.into / "sheets" / f"{row * loop.SIDE[0]}.npz")).result()
            with lock:
                told[:] += answers
                done[0] += 1
                print(f"{time.strftime('%H:%M:%S')}   faces from the embeddings: layer {done[0]} of {len(todo)}, {many:,} faces from {patches:,} patches, about {(time.time() - begun) / done[0] * (len(todo) - done[0]):.0f} s left", flush=True)

        for job in [threads.submit(finish, row) for row in todo]:
            job.result()
    if todo and told[1] < 0.5 * told[0]:
        raise SystemExit(f"STOPPED: only {told[1] / max(told[0], 1):.0%} of the pairs have embeddings")
    shutil.rmtree(half, ignore_errors=True)
    (args.into / "done.json").write_text(json.dumps(dict(seconds=round(time.time() - begun, 1), facing=args.facing, how=args.how, slabs=len(rows), heads=str(args.heads), read=round(float(told[1] / max(told[0], 1)), 3))))
    print(f"faces from the embeddings: {time.time() - begun:.0f} s, no look at the scan", flush=True)


if __name__ == "__main__":
    main()
