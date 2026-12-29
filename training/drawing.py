"""Teaches the drawing which ply of a lap its page runs along (steps/plies.py), on one network's embeddings.

    python training/drawing.py BOXES NETWORK.pt drawing.pt [--start drawing.pt] [--steps 800] [--workers 8]

BOXES has boxes/ (patches of hand-traced papyrus: xyz, normal, lap) and embeddings/ (NETWORK's numbers for them, `learned`), a file of the same name in each.
The page of a lap is the innermost ply of its true lap. The laps it's shown are made wrong over parts of a box, as a count's go wrong, so it has to learn what
the rule for picking the innermost ply can't do. Learns from PHerc. 139, 172, MANBp and 500P2. PHerc. 343P only checks it. Five minutes on 4 cores."""
import argparse
import hashlib
import sys
import time
import zlib
from concurrent.futures import ProcessPoolExecutor
from functools import partial
from multiprocessing import get_context
from pathlib import Path

import numpy as np
import torch
from scipy.spatial import cKDTree

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "steps"))
from plies import ASKED, Drawn, arranged, loaded  # noqa: E402

TEACH, CHECK = ("PHerc0139", "PHerc0172", "PHercMANBp", "PHerc0500P2"), "PHerc0343P"
UNKNOWN = -999


def inner(x, out, lap, wide=14.0, ply=4.0, share=0.25):
    """1 on the innermost ply of a lap, 3 on a ply further out, -1 between them or where there's too little to tell."""
    answer, bins = np.full(len(x), -1, "i1"), np.arange(-28, 28, 2.0)
    for one in np.unique(lap[lap > UNKNOWN]):
        r = np.flatnonzero(lap == one)
        if len(r) < 50:
            continue
        tree = cKDTree(x[r])
        for some in np.split(r, range(4000, len(r), 4000)):
            _, j = tree.query(x[some], k=min(96, len(r)), distance_upper_bound=28.0)
            here = j < len(r)
            far = x[r][np.where(here, j, 0)] - x[some][:, None]
            high = (far * out[some][:, None]).sum(-1)
            here &= np.sqrt(np.maximum((far**2).sum(-1) - high * high, 0)) < wide
            many = np.stack([(here & (high >= b) & (high < b + ply)).sum(1) for b in bins], 1)
            most = many.max(1)
            low = bins[(many >= np.maximum(share * most, 2)[:, None]).argmax(1)] + ply / 2
            answer[some] = np.where(most < 4, -1, np.where(low > -4, 1, np.where(low < -6, 3, -1)))
    return answer


def opened(folder, name):
    """A box's patches near its traced sheets: where, looking out along, the true lap, 1 for the page and 3 for another ply, and the embeddings."""
    with np.load(folder / "boxes" / name) as f:
        x, out, lap = f["xyz"].astype("f4"), f["normal"].astype("f4"), f["lap"]
    on = lap > UNKNOWN
    if on.sum() < 500:
        return None
    near = np.flatnonzero(np.isfinite(cKDTree(x[on]).query(x, distance_upper_bound=30)[0]))
    with np.load(folder / "embeddings" / name) as f:
        numbers = f["learned"][near, :128].astype("f4")
    x, out, lap = x[near], out[near], lap[near]
    on = np.flatnonzero(lap > UNKNOWN)
    laps = np.unique(lap[on])
    if len(laps) > 1 and np.corrcoef(x[on] @ out[on].mean(0), lap[on])[0, 1] <= 0:
        out = -out
    apart = [np.median(cKDTree(x[lap == k + 1]).query(x[lap == k][::9])[0]) for k in laps if k + 1 in laps]
    far, nearest = cKDTree(x[on]).query(x)
    true = np.where(far < 0.6 * (np.median(apart) if apart else 12.0), lap[on][nearest], UNKNOWN)
    return x, out, true, inner(x, out, true, share=0.1), numbers


def slipped(x, lap, rng, many):
    """The laps with a few stretches of every other lap a turn out."""
    now, hit = lap.copy(), np.zeros(len(x), bool)
    for middle in x[rng.integers(len(x), size=many)]:
        m = (np.linalg.norm(x - middle, axis=1) < rng.uniform(35, 80)) & (lap > UNKNOWN) & ~hit
        hit |= m
        odd, way = rng.integers(2), 1 if rng.random() < 0.7 else -1
        now[m & (lap % 2 == odd)] += way
    return now


def places(folder, name, each=100):
    """Places of a box as the drawing meets them: embeddings, where, kind, and 1 for the page, 0 for not, -1 for don't know."""
    torch.set_num_threads(1)
    rng, box, made = np.random.default_rng(zlib.crc32(name.encode())), opened(folder, name), []
    if box is None:
        return None
    x, out, true, ply, numbers = box
    for turn in range(2):
        now = slipped(x, true, rng, 1 + turn)
        rows = np.flatnonzero(now > UNKNOWN)
        torch.manual_seed(turn)
        got = arranged(*(torch.from_numpy(v[rows]) for v in (x, out, now.astype("i8"))), torch.randperm(len(rows))[: each // 2])
        if got is None:
            continue
        row, where, kind = (v.numpy() for v in got[:3])
        at = rows[np.maximum(row, 0)]
        page = np.where(true[at] != now[at], 0, np.where(ply[at] == 1, 1, np.where(ply[at] == 3, 0, -1)))
        made.append((np.where((row >= 0)[..., None], numbers[at], 0).astype("f2"), where.astype("f2"), kind.astype("i1"), np.where((row >= 0) & (kind == 0), page, -1).astype("i1")))
    return [np.concatenate(v) for v in zip(*made)] if made else None


def checked(head, bank, blind):
    """How much of the page is kept, how much of the rest is left out, and how often the page would sit over 4 voxels off."""
    numbers, where, kind, page = bank
    with torch.no_grad():
        sure = torch.cat([head(n.float() * (not blind), w.float(), k.int()) for n, w, k in zip(*(v.split(64) for v in (numbers, where, kind)))]).float().sigmoid()
    off = most = total = 0
    for s, w, k, y in zip(*(v.split(64) for v in (sure, where.float(), kind, page))):
        beside = (torch.cdist(w[..., :2], w[..., :2]) < 14) & (k == 0)[:, None]
        height = lambda on: (beside & on[:, None]).float().mul(w[:, None, :, 2]).sum(2) / (beside & on[:, None]).sum(2).clamp(min=1)
        top = torch.where(beside, s[:, None], 0.0).max(2).values
        wrong = (height(s >= (top * 0.9).clamp(max=0.5)) - height(y == 1)).abs()[y == 1]
        off, total, most = off + (wrong > 4).sum().item(), total + len(wrong), most + wrong.sum().item()
    return f"{CHECK}: page kept {(sure[page == 1] > 0.5).float().mean():.3f}, the rest left out {(sure[page == 0] < 0.5).float().mean():.3f}, over 4 voxels off {off / total:.3f}, {most / total:.2f} voxels on average"


def main():
    ask = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ask.add_argument("boxes", type=Path), ask.add_argument("network", type=Path), ask.add_argument("to", type=Path)
    ask.add_argument("--start", type=Path, help="another network's drawing.pt to carry on from")
    ask.add_argument("--steps", type=int, default=800), ask.add_argument("--workers", type=int, default=8)
    ask.add_argument("--blind", action="store_true", help="a control: without the embeddings")
    args = ask.parse_args()
    began, clock = time.time(), lambda what: print(f"{time.time() - began:6.1f} s  {what}", flush=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    names = [f.name for f in sorted((args.boxes / "boxes").glob("*.npz")) if (args.boxes / "embeddings" / f.name).exists()]
    names = [n for n in names if n.split("_")[0] in (*TEACH, CHECK)]
    with ProcessPoolExecutor(args.workers, mp_context=get_context("spawn")) as pool:
        made = [(n, got) for n, got in zip(names, pool.map(partial(places, args.boxes), names)) if got]
    bank = lambda some: [torch.from_numpy(np.concatenate(v)) for v in zip(*some)]
    check, teach = (bank([g for n, g in made if n.startswith(CHECK) == c]) for c in (True, False))
    clock(f"{len(teach[0]):,} places from {sum(not n.startswith(CHECK) for n, _ in made)} boxes to learn from, {len(check[0]):,} of {CHECK} to check on")
    head = loaded(args.start, device) if args.start else Drawn().to(device)
    check, teach = [v.to(device) for v in check], teach
    clock("before  " + checked(head.eval(), check, args.blind))
    learn = torch.optim.AdamW(head.parameters(), 1e-3, weight_decay=0.05)
    pace = torch.optim.lr_scheduler.OneCycleLR(learn, 1e-3, args.steps, pct_start=0.1)
    torch.manual_seed(0)
    for step in range(1, args.steps + 1):
        some = torch.randint(len(teach[0]), (16,))
        numbers, where, kind, page = (v[some].to(device) for v in teach)
        head.train()
        say = head(numbers.float() * (not args.blind), where.float(), kind.int())
        loss = sum(torch.nn.functional.binary_cross_entropy_with_logits(say[page == y], torch.full_like(say[page == y], float(y))) for y in (0, 1)) / 2
        learn.zero_grad(), loss.backward(), learn.step(), pace.step()
        if step % 200 == 0:
            clock(f"step {step}  " + checked(head.eval(), check, args.blind))
    torch.save(dict(head={k: v.half().cpu() for k, v in head.state_dict().items()}, fitted_to=hashlib.sha256(args.network.read_bytes()).hexdigest()), args.to)
    clock(f"kept as {args.to}")


if __name__ == "__main__":
    main()
