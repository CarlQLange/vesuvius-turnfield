"""Teaches a copy of turnfield's network to give every point of papyrus a vector that says which sheet it is on.

    python -u train.py out/lessons out/run --weights weights.pt --hours 1 [--batch 2]

Carries on from the last save. Lessons may still be arriving: new ones are picked up as it goes. An empty file OUT/STOP ends it.
OUT ends up with looks.jsonl (losses and scores), weights.pt (the averaged network) and last.pt (to carry on from).

Every score is how often a lap's nearest match on the other side of the gap is the same lap, among laps shown out of step, so
that neither depth nor order can give it away. The same is asked of turnfield's own features, plain and through the learned
matrix, on the same places, before training starts."""

import argparse
import json
import math
import os
import random
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

HERE = Path(__file__).parent
import here  # noqa: F401, finds the network and the pipeline
from embed import begun_from, lap_means, read
from views import load, shared_laps, view

JUDGES = ("PHercParis4", "breaks")  # scrolls no network here learns from


def like(a, b):
    """How alike each lap of a is to each of b, each side less its own mean."""
    return F.normalize(a - a.mean(0), dim=1) @ F.normalize(b - b.mean(0), dim=1).T


def windows(n, rng):
    """Two runs of laps out of n, overlapping but seldom in step: what one side shows and what the other does."""
    if n < 5:
        return (0, n), (0, n)
    a, b = sorted(rng.sample(range(n + 1), 2)), sorted(rng.sample(range(n + 1), 2))
    for _ in range(50):
        if min(a[1] - a[0], b[1] - b[0]) >= 4 and min(a[1], b[1]) - max(a[0], b[0]) >= 2:
            return a, b
        a, b = sorted(rng.sample(range(n + 1), 2)), sorted(rng.sample(range(n + 1), 2))
    return (0, n - 1), (1, n)


def lesson_loss(field, points, sharp, rng):
    """Whole laps against whole laps over the gap, single points against whole laps over the gap, and points against their own block's laps."""
    both = shared_laps(points)
    if len(both) < 3:
        return None
    sides, spread = [], 0.0
    for f, (at, lap), (lo, hi) in zip(field, points, windows(len(both), rng)):
        laps = both[lo:hi]
        use = torch.isin(lap, laps)
        v, lap = read(f, at[use]), lap[use]
        sides.append((v, lap, laps, lap_means(v, lap, laps)))
    loss, right, asked = 0.0, 0, 0
    for (v, lap, laps, mean), (_, _, others, other) in (sides, sides[::-1]):
        there = torch.isin(laps, others)
        want = torch.searchsorted(others, laps[there])
        said = like(mean, other)[there] * sharp
        loss = loss + F.cross_entropy(said, want)
        right, asked = right + (said.argmax(1) == want).sum(), asked + len(want)
        some = torch.nonzero(torch.isin(lap, others)).flatten()
        some = some[torch.randint(len(some), (512,), device=v.device)]
        point = F.normalize(v[some] - mean.mean(0), dim=1)
        loss = loss + 0.5 * F.cross_entropy(point @ F.normalize(other - other.mean(0), dim=1).T * sharp, torch.searchsorted(others, lap[some]))
        loss = loss + 0.25 * F.cross_entropy(point @ F.normalize(mean - mean.mean(0), dim=1).T * sharp, torch.searchsorted(laps, lap[some]))
    return loss / 2, float(right), asked


def out_of_step(pairs, count, around=4):
    """Right, asked, and what guessing would get, for each lap against the laps on the other side, up to `around` either way of it.
    The two sides are shown a lap out of step, one way and then the other, and each side is less the mean of what it shows.
    pairs: a place's laps on either side, once or several times along it, each as vectors (count, c) and which laps are there."""
    right = asked = guess = 0
    for lap in range(count):
        for shift in (-1, 1):
            total, times = torch.zeros(count), torch.zeros(count)
            for (a, has_a), (b, has_b) in pairs:
                mine, theirs = (torch.zeros(count, dtype=torch.bool) for _ in range(2))
                mine[max(lap - around, 0) : lap + around + 1] = True
                theirs[max(lap - around + shift, 0) : max(lap + around + 1 + shift, 0)] = True
                mine, theirs = mine & has_a, theirs & has_b
                if mine[lap] and theirs[lap] and min(mine.sum(), theirs.sum()) >= 3:
                    one, others = a[lap] - a[mine].mean(0), b[theirs] - b[theirs].mean(0)
                    total[theirs] += F.normalize(others, dim=1) @ F.normalize(one, dim=0)
                    times[theirs] += 1
            if times[lap]:
                said = torch.where(times > 0, total / times.clamp(min=1), -9.0)
                right, asked, guess = right + int(said.argmax() == lap), asked + 1, guess + 1 / int((times > 0).sum())
    return right, asked, guess


@torch.no_grad()
def judged(describe, lessons, device):
    """Share right for each group of places. describe: scans, ramps, points -> a list of vectors for each block's points."""
    tally = {}
    for group, lesson in lessons:
        scans, ramps, points = view(lesson, device)
        count, sides = int(lesson.lap.max()) + 1, []
        for v, (_, lap) in zip(describe(scans, ramps, points), points):
            many = torch.bincount(lap, minlength=count)
            sides.append(((torch.zeros(count, v.shape[1], device=device).index_add_(0, lap, v) / many.clamp(min=1)[:, None]).cpu(), (many >= 15).cpu()))
        said = out_of_step([sides[k : k + 2] for k in range(0, len(sides), 2)], count)
        tally[group] = [a + b for a, b in zip(tally.get(group, (0, 0, 0)), said)]
    return {k: dict(right=round(r / n, 4), asked=n, guess=round(g / n, 3)) for k, (r, n, g) in sorted(tally.items()) if n}


def describing(net, device):
    def describe(scans, ramps, points):
        with torch.autocast(device, torch.bfloat16, enabled=device == "cuda"):
            field = torch.cat([net(s[None], r[None]) for s, r in zip(scans, ramps)])
        return [read(f, at) for f, (at, _) in zip(field, points)]

    return describe


def turnfields_own(weights, device):
    """turnfield's deepest features at the same points, squeezed as the pipeline does it, plain and through the learned matrix."""
    if not Path(weights).exists():  # nothing to compare with
        return {}
    from turnfield.net import TurnField

    net = TurnField()
    net.load_state_dict({k: v.float() for k, v in torch.load(weights, map_location="cpu", weights_only=True).items()})
    net.to(device).eval()
    deep = []
    net.mid.register_forward_hook(lambda *a: deep.append(a[2].float()))
    basis = {k: torch.from_numpy(v).float().to(device) for k, v in np.load(HERE / "basis.npz").items()}
    matrix = torch.from_numpy(np.load(HERE / "across.npz")["matrix"]).float().to(device)

    def describe(scans, ramps, points, through):
        deep.clear()
        for s, r in zip(scans, ramps):
            with torch.autocast(device, torch.bfloat16, enabled=device == "cuda"):
                net(s[None], r[None])
        out = [((read(d[0], at) - basis["mean"]) / basis["spread"]) @ basis["ways"] for d, (at, _) in zip(deep, points)]
        return [v @ matrix for v in out] if through else out

    return {"turnfield's features": lambda *a: describe(*a, False), "with the matrix": lambda *a: describe(*a, True)}


def replaced(path, write):
    part = path.with_suffix(".part")
    write(part)
    for attempt in range(8):  # Windows won't while something reads it
        try:
            return os.replace(part, path)
        except PermissionError:
            time.sleep(0.2 * 2**attempt)


class Shelf:
    """The lessons there are so far, sorted into those to learn from and those to judge by."""

    def __init__(self, folder, few):
        self.folder, self.few, self.files, self.learn, self.judge = folder, few, set(), {}, {}

    def look(self):
        for path in sorted(self.folder.glob("*.npz")):
            if path in self.files:
                continue
            self.files.add(path)
            scroll = path.stem.split("_")[0]
            if scroll.startswith(JUDGES):
                self.judge.setdefault(scroll, []).append(path)
            else:
                with np.load(path) as d:
                    aside = bool(d["aside"])
                (self.judge.setdefault("kept heights of " + scroll, []) if aside else self.learn.setdefault(scroll, [])).append(path)
        return sum(map(len, self.learn.values()))

    def judges(self):
        return [(k, load(p)[0]) for k, paths in sorted(self.judge.items()) for p in paths[: self.few if k == "PHercParis4" else max(self.few * 3 // 10, 1)]]


def main():
    ask = argparse.ArgumentParser()
    ask.add_argument("lessons", type=Path)
    ask.add_argument("out", type=Path)
    ask.add_argument("--weights", default="weights.pt")
    ask.add_argument("--hours", type=float, default=1, help="of training in all, stops not counted")
    ask.add_argument("--batch", type=int, default=2, help="places a step")
    ask.add_argument("--rate", type=float, default=3e-4)
    ask.add_argument("--look", type=float, default=6, help="minutes between scores")
    ask.add_argument("--judges", type=int, default=100, help="places judged on Scroll 1; three in ten of that for the rest")
    ask.add_argument("--least", type=int, default=300, help="lessons to wait for")
    ask.add_argument("--gate", type=float, default=1, help="hours after which it stops by itself unless Scroll 1 beats today's features by --over or is still climbing")
    ask.add_argument("--over", type=float, default=0.04)
    ask.add_argument("--upload", help="another folder to copy to: looks.jsonl and the weights")
    ask = ask.parse_args()
    ask.out.mkdir(parents=True, exist_ok=True)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    torch.backends.cudnn.benchmark = True
    torch.manual_seed(0)
    shelf = Shelf(ask.lessons, ask.judges)
    while (n := shelf.look()) < ask.least and not (ask.lessons / "DONE").exists():
        print(f"{n} lessons so far, waiting for {ask.least}", flush=True)
        time.sleep(20)

    net = begun_from(ask.weights).to(device)
    sharp = torch.nn.Parameter(torch.tensor(math.log(10.0), device=device))
    fresh = [p for k, p in net.named_parameters() if k.startswith("head")] + [sharp]
    old = [p for k, p in net.named_parameters() if not k.startswith("head")]
    optimiser = torch.optim.AdamW([dict(params=old, of=0.3), dict(params=fresh, of=1.0, weight_decay=0.0)], ask.rate, weight_decay=0.02, betas=(0.9, 0.98))
    average = {k: v.clone() for k, v in net.state_dict().items()}
    step, spent, looks = 0, 0.0, ask.out / "looks.jsonl"
    if (ask.out / "last.pt").exists():
        saved = torch.load(ask.out / "last.pt", map_location=device, weights_only=True)
        net.load_state_dict(saved["net"])
        optimiser.load_state_dict(saved["optimiser"])
        average, step, spent, sharp.data = saved["average"], saved["step"], saved["spent"], saved["sharp"]
        print(f"carrying on from step {step}, {spent / 60:.0f} minutes in", flush=True)

    def tell(line):
        with open(looks, "a") as f:
            f.write(json.dumps(line) + "\n")
        print(json.dumps(line), flush=True)
        if ask.upload:
            pool.submit(sent, ask.out, ask.upload, "weights" in line)

    def stuck():
        """After the gate: Scroll 1 not clearly over the features as they are, and no better over the last looks than over those before them."""
        lines = [l for l in map(json.loads, looks.read_text().splitlines()) if "PHercParis4" in l["scores"]]
        said, now = ([l["scores"]["PHercParis4"]["right"] for l in lines if l["kind"] == kind] for kind in ("look", "compare"))
        return spent > ask.gate * 3600 and len(said) >= 8 and max(said) < max(now[-2:]) + ask.over and np.mean(said[-4:]) < np.mean(said[-8:-4]) + 0.005

    def save():
        replaced(ask.out / "last.pt", lambda p: torch.save(dict(net=net.state_dict(), average=average, optimiser=optimiser.state_dict(), step=step, spent=spent, sharp=sharp.data), p))
        replaced(ask.out / "weights.pt", lambda p: torch.save({k: v.half() for k, v in average.items()}, p))

    pool = ThreadPoolExecutor(6)
    judges, compared = shelf.judges(), None

    def compare():
        for name, describe in turnfields_own(ask.weights, device).items():
            tell(dict(kind="compare", of=name, places=len(judges), scores=judged(describe, judges, device)))

    if step == 0:
        compare()
    drawn = random.Random(step + 1)

    def coming():
        scroll = drawn.choice(sorted(shelf.learn))
        return pool.submit(lambda p: load(p)[0], drawn.choice(shelf.learn[scroll]))

    queue = [coming() for _ in range(12)]
    begun, before, looked, told, tally = time.time(), spent, spent, time.time(), [0.0, 0, 0, 0]
    limit = ask.hours * 3600
    while True:
        spent = before + time.time() - begun
        done = min(spent / limit, 1)
        over = done >= 1 or (ask.out / "STOP").exists()
        if over or spent - looked > ask.look * 60:
            looked = spent
            now = {k: v.clone() for k, v in net.state_dict().items()}
            net.load_state_dict(average)
            net.eval()
            scores = judged(describing(net, device), judges, device)
            net.load_state_dict(now)
            net.train()
            save()
            tell(dict(kind="look", step=step, minutes=round(spent / 60, 1), loss=round(tally[0] / max(tally[1], 1), 4), learnt_right=round(tally[2] / max(tally[3], 1), 4), lessons=sum(map(len, shelf.learn.values())), scores=scores, weights=True))
            tally = [0.0, 0, 0, 0]
            size = len(judges)
            shelf.look()
            if len(fuller := shelf.judges()) > size and size < 1.9 * ask.judges:
                judges = fuller
                compare()
            if stuck():
                print("stopping: Scroll 1 isn't clearly better than turnfield's own features, and no longer climbing", flush=True)
                over = True
        if over:
            break
        step += 1
        for group in optimiser.param_groups:
            group["lr"] = ask.rate * group["of"] * min(1, step / 200) * (0.05 + 0.95 * (0.5 + 0.5 * math.cos(math.pi * done)))
        optimiser.zero_grad(set_to_none=True)
        good = 0
        for _ in range(ask.batch):
            lesson = queue.pop(0).result()
            queue.append(coming())
            scans, ramps, points = view(lesson, device, drawn)
            if len(shared_laps(points)) < 3:
                continue
            with torch.autocast(device, torch.bfloat16, enabled=device == "cuda"):
                field = net(scans, ramps)
            got = lesson_loss(field, points, sharp.exp().clamp(max=50), drawn)
            if got and torch.isfinite(got[0]):
                (got[0] / ask.batch).backward()
                tally = [tally[0] + float(got[0].detach()), tally[1] + 1, tally[2] + got[1], tally[3] + got[2]]
                good += 1
        if good and math.isfinite(float(torch.nn.utils.clip_grad_norm_([*net.parameters(), sharp], 1.0))):
            optimiser.step()
        with torch.no_grad():
            torch._foreach_lerp_(list(average.values()), list(net.state_dict().values()), 1 - min(0.998, step / (step + 10)))
        if time.time() - told > 30:
            told = time.time()
            memory = f", {torch.cuda.max_memory_allocated() / 1e9:.1f} GB of card" if device == "cuda" else ""
            print(f"step {step}, {spent / 60:.1f} of {limit / 60:.0f} minutes, loss {tally[0] / max(tally[1], 1):.3f}, right {tally[2] / max(tally[3], 1):.3f}{memory}", flush=True)
    pool.shutdown()
    print("finished", flush=True)


def sent(out, folder, weights):
    """The scores so far, and the network, copied to another folder. Never stops the training."""
    try:
        import shutil

        for name in ("looks.jsonl", *(["weights.pt"] if weights else [])):
            shutil.copy2(out / name, folder)
    except Exception as wrong:
        print("not copied:", str(wrong)[:200], flush=True)


if __name__ == "__main__":
    main()
