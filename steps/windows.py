"""The turn every patch has by a network's own count, window by window, and from that how many laps each link crosses.

Two kinds of count fit here, and give the same files:
- weights of the embedding network, or any later one that points.fitting can open. It reads the scan on the card.
- a folder of turnfield 1.0's finished readings (read.to_size's), a file a layer of blocks.
A count holds within its window only, up to a constant, so a link's answer comes from the windows that hold both its ends.
Five places a patch, a third of a turn's doubt, windows weighed by how far both ends lie from the edge."""
import hashlib
import json
import os
from collections import deque
from pathlib import Path

import numpy as np

SIDE, STEP = 192, int(os.environ.get("T2_EVERY", 144))  # of a window, in the network's voxels
OLD_SIDE = 160  # of one of 1.0's blocks
FEWEST = 50  # patches a window needs
DOUBT, FLOOR = 0.3, 0.01  # of a turn, and the chance given to every answer


def about(source, scale):
    """What the count comes from, to be printed, kept, and compared when a run carries on."""
    source = Path(source)
    if source.is_dir():
        layers = sorted(source.glob("[0-9]*.npz"))
        made = source.parent / "made.json"
        settings = json.loads(made.read_text())["settings"] if made.exists() else None
        return dict(kind="1.0's readings", source=str(source), layers=len(layers), first=layers[0].stem, last=layers[-1].stem, settings=settings, scale=1.0)
    looks = source.parent / "looks.jsonl"
    last = json.loads(looks.read_text().strip().split("\n")[-1]) if looks.exists() else {}
    step = {k: v for k, v in last.items() if k in ("step", "steps", "hours", "used", "minutes") and not isinstance(v, (dict, list))}
    return dict(kind="network", source=source.name, sha256=hashlib.sha256(source.read_bytes()).hexdigest(), trained=step or "not said: no looks.jsonl beside the weights", scale=scale, every=STEP)


def layers_wanted(roll, source):
    from turnfield.lattice import starts

    step = json.loads((source.parent / "made.json").read_text())["settings"]["step"] if (source.parent / "made.json").exists() else 120
    return starts(roll.lo[0], roll.hi[0], step)


def corners(owner, side, scale):
    """The windows that begin in a tile, in voxels of the scan."""
    step = STEP / scale
    along = [np.arange(np.ceil(o * s / step), np.ceil((o + 1) * s / step)) * step for o, s in zip(owner, side)]
    return np.stack(np.meshgrid(*along, indexing="ij"), -1).reshape(-1, 3).round().astype(int)


def patches_near(out, lo, hi, there, side):
    """Middles, normals and numbers of the patches in a stretch of scan."""
    import loop

    at, normal, name = [], [], []
    for t in np.ndindex(*(np.array(hi - 1) // side - lo // side + 1)):
        t = lo // side + t
        if tuple(t) not in there:
            continue
        with np.load(out / "patches" / loop.named(t)) as d:
            on = ((d["at"] >= lo) & (d["at"] < hi)).all(1)
            at.append(d["at"][on]), normal.append(d["out"][on] / 127.0), name.append(loop.number(t) + np.flatnonzero(on))
    if not at:
        return np.zeros((0, 3)), np.zeros((0, 3)), np.zeros(0, "i8")
    return np.concatenate(at), np.concatenate(normal), np.concatenate(name)


def five(at, normal):
    """A patch's middle and 1.5 voxels to four sides along its sheet."""
    a = np.cross(normal, np.where(abs(normal[:, :1]) < 0.8, [[1.0, 0, 0]], [[0, 1.0, 0]]))
    a /= np.linalg.norm(a, axis=1, keepdims=True) + 1e-6
    b = np.cross(normal, a)
    return np.stack([at, at + 1.5 * a, at - 1.5 * a, at + 1.5 * b, at - 1.5 * b], 1)


def edge(at, corner, wide):
    """How much a patch's answer in a window counts: less near the edge."""
    return np.clip(4 + wide / 2 - abs(at - corner - wide / 2).max(1), 2, 60)


def seen_through(out, owner, there, scale):
    """What the network needs for each window that begins in a tile: its scan, the way outward, and where its patches lie."""
    import whole

    whole.paths()
    import loop

    _, _, scan = whole.about()
    wide, side = int(np.ceil(SIDE / scale)), loop.SIDE
    at_all = corners(np.array(owner), side, scale)
    at_all = at_all[(at_all < scan.shape).all(1)]
    if not len(at_all):
        return []
    lo, hi = at_all.min(0), at_all.max(0) + wide
    at, normal, name = patches_near(out, lo, hi, there, side)
    inside = [np.flatnonzero(((at >= c + 4) & (at < c + wide - 4)).all(1)) for c in at_all]
    if max(map(len, inside)) < FEWEST:
        return []
    big = np.zeros(hi - lo, "u1")
    end = np.minimum(hi, scan.shape)
    big[tuple(slice(0, n) for n in end - lo)] = scan.box(lo, end)
    rows = []
    for c, i in zip(at_all, inside):
        if len(i) < FEWEST:
            continue
        near = normal[i]
        way = np.linalg.eigh(near.T @ near)[1][:, -1]
        way = way if (near @ way).sum() >= 0 else -way
        where = (five(at[i], near) - c + 0.5) * 2 / wide - 1
        block = big[tuple(slice(a, a + wide) for a in c - lo)].copy()
        if (block > 0).sum() > 1000:
            rows.append((block, way.astype("f4"), where[..., ::-1].astype("f4"), name[i], (edge(at[i], c, wide) * scale).astype("f2")))
    return rows


def network(source, device):
    import torch
    from points import fitting

    if device == "cuda" and not os.environ.get("T2_PLAIN"):
        from quick import given_quicker

        given_quicker()
    return fitting(torch.load(source, map_location="cpu", weights_only=True)).to(device).eval()


def repeats(turn, lap):
    """How strongly the lap map repeats at each multiple of the count, for one window: turnfield 1.0's own check of a network's pace (quick.py)."""
    import torch
    import torch.nn.functional as F
    from turnfield.lattice import MULTIPLES
    from turnfield.quick import along_all, gaussian, turned_back

    many = torch.tensor(MULTIPLES, device=turn.device).float()[:, None, None, None]
    fit = F.avg_pool3d(turned_back(many * (turn - turn.mean()), lap[None]), 4)
    return (along_all(gaussian(fit.shape[-1], 2.0, 6, False, turn.device), fit) ** 2).sum(1).mean((1, 2, 3))


def pace_of(strength, together):
    """What to multiply a window's turns by: halfway between its own answer and the whole roll's, as in 1.0."""
    from turnfield.count import best_multiple

    even = strength / np.maximum(strength.mean(-1, keepdims=True), 1e-12)
    return (np.clip(best_multiple(even), 0.6, 1.7) * together) ** 0.5


def whole_pace(out, name, owners):
    from turnfield.count import best_multiple
    import loop

    total = 0
    for t in owners:
        with np.load(out / f"windows-{name}" / loop.named(np.array(t))) as f:
            if len(f["repeats"]):
                total = total + (f["repeats"] / np.maximum(f["repeats"].mean(1, keepdims=True), 1e-12)).sum(0)
    return float(best_multiple(total))


def said(net, rows, device):
    """The network's turn at every patch of some windows, and how its lap map repeats in each."""
    import torch
    import torch.nn.functional as F

    line = (torch.arange(SIDE, device=device) + 0.5 - SIDE / 2) / 80
    scans, ramps = [], []
    for block, way, *_ in rows:
        v = torch.from_numpy(block).to(device).float()
        on = v > 0
        if len(block) != SIDE:
            v, on = (F.interpolate(u.float()[None, None], size=(SIDE,) * 3, **how)[0, 0] for u, how in ((v, dict(mode="trilinear", align_corners=False)), (on, dict(mode="nearest-exact"))))
            on = on > 0
        v = torch.where(on, (v - v[on].mean()) / (v[on].std() + 1), torch.full_like(v, -2.0))
        z, y, x = map(float, way)
        scans.append(v), ramps.append(line[:, None, None] * z + line[None, :, None] * y + line[None, None] * x)
    with torch.no_grad(), torch.autocast(device, torch.bfloat16):
        net(torch.stack(scans)[:, None], torch.stack(ramps)[:, None])
    turn = net.turn.float()
    turn = turn if turn.dim() == 5 else turn[:, None]
    again = [repeats(t[0], lap.float()).cpu().numpy() for t, lap in zip(turn, net.lap)]
    return again, [F.grid_sample(turn[k : k + 1], torch.from_numpy(row[2]).to(device)[None, None], align_corners=False, padding_mode="border")[0, 0, 0].mean(1).cpu().numpy() for k, row in enumerate(rows)]


def keep(out, name, owner, rows, turns, again):
    import loop

    many = [len(t) for t in turns]
    loop.small(
        out / f"windows-{name}" / loop.named(owner),
        window=np.repeat(np.arange(len(many)), many).astype("i4"),
        patch=np.concatenate([r[-2] for r in rows] or [np.zeros(0, "i8")]),
        weight=np.concatenate([r[-1] for r in rows] or [np.zeros(0, "f2")]),
        turn=np.concatenate(turns or [np.zeros(0, "f4")]).astype("f4"),
        repeats=np.array(again, "f4") if again else np.zeros((0, 1), "f4"),
    )


def from_readings(out, name, owner, there, source):
    """The same from 1.0's finished readings: its blocks that begin in a tile, read at the patches."""
    import whole

    whole.paths()
    import loop
    from scipy.ndimage import map_coordinates

    side, rows, turns, again = loop.SIDE, [], [], []
    for file in sorted(Path(source).glob("[0-9]*.npz")):
        z = int(file.stem)
        if z // side[0] != owner[0]:
            continue
        with np.load(file) as f:
            yx = f["corner"]
            mine = np.flatnonzero((yx // side[1:] == np.array(owner[1:])).all(1))
            if not len(mine):
                continue
            turn, strength = f["turn"][mine].astype("f4"), f["repeats"][mine]
        yx = yx[mine]
        lo = np.array([z, *yx.min(0)])
        at, normal, number = patches_near(out, np.maximum(lo, 0), np.array([z, *yx.max(0)]) + OLD_SIDE, there, side)
        for (y, x), t, strong in zip(yx, turn, strength):
            c = np.array([z, y, x])
            i = np.flatnonzero(((at >= c + 4) & (at < c + OLD_SIDE - 4)).all(1))
            if len(i) < FEWEST:
                continue
            cell = (five(at[i], normal[i]) - c + 0.5) * len(t) / OLD_SIDE - 0.5
            turns.append(map_coordinates(t, cell.reshape(-1, 3).T, order=1, mode="nearest").reshape(-1, 5).mean(1))
            rows.append((number[i], edge(at[i], c, OLD_SIDE).astype("f2")))
            again.append(strong)
    keep(out, name, owner, rows, turns, again)


def readings_in(folder):
    """The folder that holds the layers themselves, given that or the finished step's folder round it."""
    for at in (Path(folder), Path(folder) / "readings"):
        if any(at.glob("[0-9]*.npz")):
            return at.resolve()
    raise SystemExit(f"STOPPED: no readings in {folder}")


def behind(scale, old=False):
    """How many tiles back, along each axis, a window may begin and still reach into a tile."""
    import loop

    return -(-(OLD_SIDE if old else int(np.ceil(SIDE / scale))) // loop.SIDE)


START = 0.85  # the pace to begin from when nothing tells it: an earlier network's best on a slab of PHerc. 1667
CLEAR = 2  # how many times stronger the lap map repeats at its best pace than at the far ends, before its pace is believed. turnfield 1.0's: 3.1, an earlier network's: 1.4


def lap_map(out, name, owners):
    """How strongly the lap map repeats at each pace, over the roll, and how far its best stands out."""
    import loop

    total = 0
    for t in owners:
        with np.load(out / f"windows-{name}" / loop.named(np.array(t))) as f:
            if len(f["repeats"]):
                total = total + (f["repeats"] / np.maximum(f["repeats"].mean(1, keepdims=True), 1e-12)).sum(0)
    return float(np.max(total) / np.mean([total[0], total[-1]]))


def beside_10(out, name, owner, back, source, there):
    """Turns between patches as this network says and as turnfield 1.0 does at its own pace, for the windows that begin in one tile."""
    import loop

    kind = f"{name}-beside10"
    path = lambda n, t: out / f"windows-{n}" / loop.named(np.array(t))
    if not path(kind, owner).exists():
        from_readings(out, kind, owner, there, source)
    draw, found = np.random.default_rng(0), []
    with np.load(path(kind, owner)) as f:
        theirs, strength = {k: f[k] for k in ("window", "patch", "turn")}, f["repeats"]
    for b in np.ndindex(*(back + 1)):
        file = path(name, np.array(owner) - b)
        if (np.array(owner) - b < 0).any() or not file.exists():
            continue
        with np.load(file) as f:
            window, patch, turn = f["window"], f["patch"], f["turn"]
        for w in np.unique(window):
            on = window == w
            for v in np.unique(theirs["window"]):
                k = theirs["window"] == v
                _, i, j = np.intersect1d(patch[on], theirs["patch"][k], return_indices=True)
                if len(i) > 300:
                    p, q = draw.integers(0, len(i), (2, 100))
                    ours, his = turn[on][i], theirs["turn"][k][j]
                    found.append(np.c_[ours[p] - ours[q], his[p] - his[q], np.full(100, v)])
    return np.concatenate(found) if found else np.zeros((0, 3)), strength


def given_pace(file, owners):
    """A pace from elsewhere, to multiply the network's turns by. Either a json file with `z` (heights in the scan's voxels, rising) and `pace`, or a folder
    with an npz for each tile, named as in patches/, whose `pace` has a number for every patch in the same order (nan: not known, taken as the roll's middle one)."""
    import loop

    file = Path(file).resolve()
    if file.is_dir():
        if not any(file.glob("*.npz")):
            raise SystemExit(f"STOPPED: no tiles in {file}")
        return file
    told = json.loads(file.read_text())
    return {z: float(np.interp((z + 0.5) * loop.SIDE[0], told["z"], told["pace"])) for z in sorted({t[0] for t in owners})}


def of_patches(folder, a, b):
    """The pace of each link: the mean of its two patches'."""
    import loop

    names, row = np.unique(np.concatenate([a, b]), return_inverse=True)
    pace = np.full(len(names), np.nan)
    for code in np.unique(names >> 20):
        on = names >> 20 == code
        file = folder / loop.named(loop.tile_of(int(code)))
        if file.exists():
            with np.load(file) as f:
                pace[on] = f["pace"][names[on] & (1 << 20) - 1]
    if np.isnan(pace).all():
        return np.ones(len(a))
    pace = np.where(np.isfinite(pace), pace, np.nanmedian(pace))
    return (pace[row[: len(a)]] + pace[row[len(a) :]]) / 2


def smooth(rows, value, weight, wide=2.0):
    """A value for every row of tiles, from its own and the rows near it: scrolls change slowly with height, and a row by itself is noisy."""
    near = np.exp(-(((np.array(rows)[:, None] - np.array(rows)[None]) / wide) ** 2) / 2) * np.maximum(weight, 1e-9)
    return dict(zip(rows, (near @ np.array(value)) / near.sum(1)))


def paces_beside_10(out, name, owners, back, source, there, pool, most=10):
    """The pace, height by height, that brings this network's turns to turnfield 1.0's, whose lap map tells its own pace on any scroll. No key is needed."""
    from turnfield.count import best_multiple

    even = lambda s: s / np.maximum(s.mean(1, keepdims=True), 1e-12)
    rows = sorted({t[0] for t in owners})
    some = [t for z in rows for t in (lambda row: [row[i] for i in np.unique(np.linspace(0, len(row) - 1, 4 * most).astype(int))])([t for t in owners if t[0] == z])]
    found = dict(zip(some, pool.map(beside_10, *zip(*[(out, name, t, back, source, there) for t in some]))))
    kept = [z for z in rows if sum(len(found[t][0]) for t in some if t[0] == z) > 500]
    if not kept:
        print(f"WARNING: too few patches read by both networks to set the pace by, so every height starts from {START}", flush=True)
        return dict.fromkeys(rows, START), 0
    total = {z: sum(even(found[t][1]).sum(0) for t in some if t[0] == z and len(found[t][1])) for z in kept}
    own = smooth(kept, [float(best_multiple(total[z])) for z in kept], [total[z].sum() for z in kept])
    ratio, many = [], []
    for z in kept:
        pairs = np.concatenate([found[t][0] for t in some if t[0] == z])
        pairs = pairs[abs(pairs[:, 0]) > 0.5]
        ratio.append(np.median(pairs[:, 1] / pairs[:, 0])), many.append(len(pairs))
    ratio = smooth(kept, ratio, many)
    return {z: own[near] * ratio[near] for z in rows for near in [min(kept, key=lambda k: abs(k - z))]}, sum(many)


def told_by_row(out, name, turns, tile, first, sizes, winding):
    """For the links of a tile that go from sheet to sheet: laps in a finished count against what the network said, summed."""
    import whole

    whole.paths()
    import loop

    count, on = (np.load(turns / f"{k}.npy", mmap_mode="r") for k in ("whole", "joined"))
    with np.load(out / f"judged-{name}" / loop.named(tile)) as l, np.load(out / "patches" / loop.named(tile)) as p:
        a, b, step, at, off, angle, own = l["a"], l["b"], l["step"].astype("f8"), p["at"].astype("f8"), p["out"] / 127, p["angle"].astype("f8"), loop.number(tile) >> 20
    in_it = np.flatnonzero((a >> 20 == own) & (b >> 20 == own))[::5]
    a, b, step = a[in_it] & (1 << 20) - 1, b[in_it] & (1 << 20) - 1, step[in_it]
    far = (abs(((at[b] - at[a]) * off[a]).sum(1)) > 8) & np.asarray(on[first + a]) & np.asarray(on[first + b])
    a, b, step = a[far], b[far], step[far]
    laps = np.asarray(count[first + b]).astype("f8") - np.asarray(count[first + a]) + winding * (angle[b] - angle[a])
    return float((laps * np.sign(step)).sum()), float(abs(step).sum())


def relevel(out, name, new, turns, there, sizes, winding, pool):
    """The links again with the pace of each height set by a finished count. A sheet runs on from height to height, so the count holds the heights
    together where the network alone lets them drift: where it finds more laps than usual for what the network said, the network is slow there.
    The pace of the whole roll stays as it was. Gives each row's factor."""
    import loop

    first = dict(zip(sizes, np.r_[0, np.cumsum(list(sizes.values()))][:-1]))
    sums = {}
    for t, (laps, told) in zip(there, pool.map(told_by_row, *zip(*[(out, name, turns, t, int(first[loop.named(t)]), sizes, winding) for t in there]))):
        got = sums.setdefault(int(t[0]), [0, 0])
        got[0] += laps
        got[1] += told
    rows = sorted(sums)
    told = np.array([sums[z][1] for z in rows])
    ratio = smooth(rows, [sums[z][0] / max(sums[z][1], 1e-9) for z in rows], told)
    usual = sum(ratio[z] * n for z, n in zip(rows, told)) / told.sum()
    factor = {z: ratio[z] / usual for z in rows}
    list(pool.map(scaled, *zip(*[(out, name, new, t, factor[int(t[0])]) for t in there])))
    return factor


def scaled(out, name, new, tile, factor):
    import whole

    whole.paths()
    import loop

    if (out / f"judged-{new}" / loop.named(tile)).exists():
        return
    with np.load(out / f"judged-{name}" / loop.named(tile)) as l:
        loop.small(out / f"judged-{new}" / loop.named(tile), a=l["a"], b=l["b"], say=l["say"], step=(l["step"] * factor).astype("f2"))


def say(out, name, tile, back, together, pace):
    """The tile's links with the chance of each number of laps outward. A link no window holds is left out. Returns how many links, and how many have an answer."""
    import whole

    whole.paths()
    import loop

    with np.load(out / "links" / loop.named(tile)) as l:
        A, B = l["a"], l["b"]
    names = np.unique(np.concatenate([A, B]))
    a, b = np.searchsorted(names, A), np.searchsorted(names, B)
    total, weight, full, heavy = np.zeros(len(a)), np.zeros(len(a)), np.empty(len(names), "f4"), np.empty(len(names), "f4")
    for back in np.ndindex(*(back + 1)):
        file = out / f"windows-{name}" / loop.named(tile - np.array(back))
        if (tile - np.array(back) < 0).any() or not file.exists():
            continue
        with np.load(file) as f:
            window, patch, turn, w = f["window"], f["patch"], f["turn"], f["weight"].astype("f4")
            if together and len(window):
                turn = turn * pace_of(f["repeats"], together)[window]
            elif isinstance(pace, (int, float)) and pace:
                turn = turn * pace
        for i in np.split(np.arange(len(window)), np.flatnonzero(np.diff(window)) + 1):
            row = np.minimum(np.searchsorted(names, patch[i]), max(len(names) - 1, 0))
            on = names[row] == patch[i] if len(names) else np.zeros(len(i), bool)
            if not on.any():
                continue
            full[:], heavy[:] = np.nan, 0
            full[row[on]], heavy[row[on]] = turn[i[on]], w[i[on]]
            step = full[b] - full[a]
            ok = np.flatnonzero(np.isfinite(step))
            much = np.minimum(heavy[a[ok]], heavy[b[ok]])
            total[ok] += much * step[ok]
            weight[ok] += much
    known = weight > 0
    step = total[known] / weight[known] * (pace.get(int(tile[0]), 1) if isinstance(pace, dict) else of_patches(pace, A[known], B[known]) if isinstance(pace, Path) else 1)
    p = np.exp(-((step[:, None] - np.arange(-2, 3)) ** 2) / 2 / DOUBT**2) + FLOOR
    p /= p.sum(1, keepdims=True)
    loop.small(out / f"judged-{name}" / loop.named(tile), a=A[known], b=B[known], say=np.rint(np.c_[p, np.zeros(len(p))] * 255).astype("u1"), step=step.astype("f2"))
    return len(a), int(known.sum())


def read_all(out, name, there, source, scale, pace, workers, pool, clock, beside=None):
    """Every window of the roll, then every tile's links. Finished tiles are kept."""
    import loop

    source = readings_in(source) if Path(source).is_dir() else Path(source)
    beside = readings_in(beside) if beside else None
    held = {tuple(int(v) for v in t) for t in there}
    back_ = behind(scale, source.is_dir())
    owners = sorted({tuple(int(v) for v in np.array(t) - back) for t in held for back in np.ndindex(*(back_ + 1)) if (np.array(t) - back >= 0).all()})
    path = lambda folder, t: out / f"{folder}-{name}" / loop.named(np.array(t))
    left = [t for t in owners if not path("windows", t).exists()]
    if left and source.is_dir():
        clock.step("turns from 1.0's readings, tiles", len(left))
        for done in [pool.submit(from_readings, out, name, t, held, source) for t in left]:
            done.result()
            clock.one()
        clock.end()
    elif left:
        import torch

        device = "cuda" if torch.cuda.is_available() else "cpu"
        torch.set_num_threads(4 if device == "cuda" else os.cpu_count())
        net, lot = network(source, device), 4 if device == "cuda" else 1
        clock.step(f"reading turns on the {device}, tiles", len(left))
        coming, waiting = iter(left), deque()

        def ask():
            t = next(coming, None)
            if t is not None:
                waiting.append((t, pool.submit(seen_through, out, t, held, scale)))

        for _ in range(workers + 4):
            ask()
        while waiting:
            t, rows = waiting.popleft()
            rows = rows.result()
            ask()
            told = [said(net, rows[i : i + lot], device) for i in range(0, len(rows), lot)]
            keep(out, name, np.array(t), rows, [v for _, turns in told for v in turns], [v for again, _ in told for v in again])
            clock.one()
        clock.end()
    missing = [t for t in owners if not path("windows", t).exists()]
    print(f"tiles read: {len(owners) - len(missing)} of {len(owners)} expected", flush=True)
    if missing:
        raise SystemExit(f"STOPPED: {len(missing)} tiles weren't read, {missing[:3]} and on")
    left = [t for t in there if not path("judged", t).exists()]
    if left:
        old = source.is_dir() and not beside
        pace = given_pace(pace, owners) if isinstance(pace, (str, Path)) else pace
        if not pace and not old:
            clear = lap_map(out, name, owners)
            print(f"the lap map stands out {clear:.1f} times, {'enough to tell its pace' if clear > CLEAR else 'too faint to tell a pace by'}", flush=True)
            if clear <= CLEAR:
                if not beside:
                    raise SystemExit("STOPPED: give --beside, a folder of turnfield 1.0's readings of this roll to find the pace by, or --pace")
                clock.step("finding the pace beside turnfield 1.0", 1)
                pace, many = paces_beside_10(out, name, owners, behind(1.0, True) if source.is_dir() else back_, beside, held, pool)
                clock.end()
                print(f"  from {many:,} pairs of patches", flush=True)
        together = None if pace else whole_pace(out, name, owners)
        if isinstance(pace, Path):
            print(f"pace: patch by patch, from {pace}", flush=True)
        elif isinstance(pace, dict):
            (out / f"pace-{name}.json").write_text(json.dumps(dict(z=[(z + 0.5) * loop.SIDE[0] for z in pace], pace=list(pace.values()))))
            print("pace by height:", ", ".join(f"z {z * loop.SIDE[0]}: {v:.3f}" for z, v in list(pace.items())[:: max(1, len(pace) // 12)]), flush=True)
        else:
            print(f"pace: {pace or together:.3f} of what the network says", flush=True)
        clock.step("laps across each link, tiles", len(left))
        links = answered = 0
        for done in [pool.submit(say, out, name, t, back_, together, pace) for t in left]:
            n, k = done.result()
            links, answered = links + n, answered + k
            clock.one()
        clock.end()
        print(f"links with an answer: {answered:,} of {links:,}, {answered / max(links, 1):.1%}", flush=True)
        if answered < 0.9 * links:
            for t in left:
                path("judged", t).unlink(missing_ok=True)
            raise SystemExit("STOPPED: more than a tenth of the links have no answer, so part of the reading is missing")
