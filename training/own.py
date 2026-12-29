"""Gives the 64 numbers past the first 128 a small way of their own from the scan, and teaches it to fill in hidden scan where the first 128 fall short.
Everything the network already had is held still, so the first 128 numbers and the turn count come out exactly as before.

    python own.py out/lessons out/own --start out/mine/weights.pt --extra out/fragments out/untraced --hours 0.75

STOP in the out folder saves and stops; the same command carries on. weights.pt there loads with points.fitting."""
import argparse, json, math, random, sys, time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import torch

import here  # noqa: F401, finds the network and the pipeline
from points import LONG, MORE, SHEET, Fill, Points, WIDE, fitting, grown_from
from train import Shelf, replaced
from train_points import filled, hidden
from views import load, view


def grown(state):
    """The network of these weights with the new way in it, which begins without a say."""
    old = fitting(state)
    if getattr(old, "own", None) is not None:
        return old
    net = Points(WIDE, turns=True, facing=True, line=True, stored=True, direct=True, spacing=hasattr(old, "spacing"), far=hasattr(old, "far"), own=True, long=LONG + MORE)
    net.load_state_dict(grown_from(old.state_dict(), net.state_dict()), strict=False)
    return net


@torch.no_grad()
def scored(net, fill, first, lessons, device, autocast):
    """By scroll: share of the hidden scan's ups and downs filled in from the first 128 numbers and from all; and how much of each new number a straight
    sum of the first 128 gives back, fitted on half the places and asked on the other half (the middle one of the 64)."""
    out, generator = {}, torch.Generator().manual_seed(1)
    for group, lesson in lessons:
        scans, ramps, _ = view(lesson, device)
        blank, where = hidden(scans[:1], generator)
        with autocast():
            field = net(blank, ramps[:1], count=False)
            said = dict(first=first(field[:, :LONG]), all=fill(field, held=LONG))
        mine, true = out.setdefault(group, dict(first=0.0, all=0.0, whole=0.0, rows=[])), scans[:1].clamp(-3, 4)
        on = where & (scans[:1] > -1)
        for k, v in said.items():
            mine[k] += float(((v.float() - true)[on] ** 2).sum())
        mine["whole"] += float(((true[on] - true[on].mean()) ** 2).sum())
        rows = field[0].float().flatten(1).T
        mine["rows"].append(rows[torch.randperm(len(rows), device=rows.device)[:4000]])
    for group, mine in out.items():
        x = torch.cat(mine.pop("rows")).double()
        x, fit = (x - x.mean(0)) / (x.std(0) + 1e-6), torch.arange(len(x), device=x.device) % 2 == 0
        a, b = x[:, :LONG], x[:, LONG:]
        w = torch.linalg.solve(a[fit].T @ a[fit] + 10 * torch.eye(LONG, device=x.device, dtype=x.dtype), a[fit].T @ b[fit])
        whole = mine.pop("whole")
        out[group] = {k: round(1 - v / whole, 4) for k, v in mine.items()} | dict(given_back=round(float((1 - ((b - a @ w)[~fit] ** 2).mean(0) / b[~fit].var(0)).median()), 3))
    return out


def main():
    ask = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ask.add_argument("lessons", type=Path)
    ask.add_argument("out", type=Path)
    ask.add_argument("--start", type=Path, required=True)
    ask.add_argument("--extra", type=Path, nargs="*", default=[])
    ask.add_argument("--aside", nargs="*", default=["PHerc0343P"], help="names that begin like this only judge")
    ask.add_argument("--hours", type=float, default=0.75)
    ask.add_argument("--rate", type=float, default=2e-3)
    ask.add_argument("--look", type=float, default=10, help="minutes between looks")
    ask.add_argument("--judges", type=int, default=6)
    ask = ask.parse_args()
    ask.out.mkdir(parents=True, exist_ok=True)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    autocast = lambda: torch.autocast(device, torch.bfloat16, enabled=device == "cuda")
    torch.manual_seed(0)
    state = {k: v.float() for k, v in torch.load(ask.start, map_location="cpu", weights_only=True).items()}
    net, fill, first = grown(state).to(device).requires_grad_(False), Fill(LONG + MORE).to(device), Fill(LONG).to(device)
    fill.load_state_dict({k.removeprefix("fill."): v for k, v in state.items() if k.startswith("fill.")})
    first.load_state_dict({k: v[:, :LONG] if k == "net.0.weight" else v for k, v in fill.state_dict().items()})
    learnt = [*net.own.requires_grad_(True).parameters(), *fill.parameters(), *first.parameters()]  # first is only the yardstick: the best filling in from the 128 alone
    optimiser = torch.optim.AdamW(learnt, ask.rate, weight_decay=0.02, betas=(0.9, 0.98))
    shelf = Shelf(ask.lessons, ask.judges)
    shelf.look()
    aside = tuple(ask.aside)
    extra = {folder: [f for f in sorted(folder.glob("*.npz")) if not f.name.startswith(aside)] for folder in ask.extra}
    if missing := [str(folder) for folder, files in extra.items() if not files]:
        sys.exit(f"not starting: nothing in {', '.join(missing)}")
    judges = [(name, lesson) for name, lesson in shelf.judges() if not name.startswith("breaks")] + [("kept aside " + f.stem.split("_")[0], load(f)[0]) for folder in ask.extra for f in [g for g in sorted(folder.glob("*.npz")) if g.name.startswith(aside)][: ask.judges]]
    print("learning from", {k: len(v) for k, v in shelf.learn.items()} | {str(k): len(v) for k, v in extra.items()}, "judged on", len(judges), flush=True)
    step, spent = 0, 0.0
    if (ask.out / "last.pt").exists():
        saved = torch.load(ask.out / "last.pt", map_location=device, weights_only=True)
        net.own.load_state_dict(saved["own"]), fill.load_state_dict(saved["fill"]), first.load_state_dict(saved["first"]), optimiser.load_state_dict(saved["optimiser"])
        step, spent = saved["step"], saved["spent"]
        print(f"carrying on from step {step}", flush=True)
    drawn, pool = random.Random(step + 11), ThreadPoolExecutor(4)

    def coming():
        kinds = [*shelf.learn.values(), *extra.values()]
        path = drawn.choice(drawn.choice([k for k in kinds if k]))
        seed = drawn.random()
        return pool.submit(lambda: view(load(path)[0], "cpu", random.Random(seed))[:2])

    def look():
        said = dict(step=step, minutes=round(spent / 60, 1), scores=scored(net, fill, first, judges, device, autocast))
        with open(ask.out / "looks.jsonl", "a") as f:
            f.write(json.dumps(said) + "\n")
        print(json.dumps(said), flush=True)
        whole = {**{k: v for k, v in state.items() if not k.startswith("fill.")}, **{"net." + k: v for k, v in net.state_dict().items()}, **{"fill." + k: v for k, v in fill.state_dict().items()}}
        replaced(ask.out / "weights.pt", lambda p: torch.save({k: v.half().cpu() for k, v in whole.items()}, p))
        replaced(ask.out / "last.pt", lambda p: torch.save(dict(own=net.own.state_dict(), fill=fill.state_dict(), first=first.state_dict(), optimiser=optimiser.state_dict(), step=step, spent=spent), p))

    queue, begun, before = [coming() for _ in range(8)], time.time(), spent
    looked, told, tally = spent, time.time(), [0.0, 0.0, 0]
    if step == 0:
        look()
    begun = time.time()
    while True:
        spent = before + time.time() - begun
        over = spent > ask.hours * 3600 or (ask.out / "STOP").exists()
        if over or spent - looked > ask.look * 60:
            looked = spent
            look()
        if over:
            break
        for group in optimiser.param_groups:
            group["lr"] = ask.rate * min(1, step / 100) * (0.05 + 0.95 * (0.5 + 0.5 * math.cos(math.pi * min(spent / (ask.hours * 3600), 1))))
        job = queue.pop(0)
        queue.append(coming())
        try:
            scans, ramps = (v.to(device) for v in job.result())
        except (RuntimeError, ValueError, IndexError, OSError) as wrong:
            print("skipped a place:", str(wrong)[:200], flush=True)
            continue
        optimiser.zero_grad(set_to_none=True)
        for scan, ramp in zip(scans[:, None], ramps[:, None]):
            blank, where = hidden(scan)
            with autocast():
                field = net(blank, ramp, count=False)
                both = (fill(field, held=LONG), first(field[:, :LONG].detach()))
            wrong = [filled(v.float(), scan, where) for v in both]
            (sum(a + 0.3 * b for a, b in wrong) / len(scans)).backward()
            tally = [tally[0] + float(wrong[0][0].detach()), tally[1] + float(wrong[1][0].detach()), tally[2] + 1]
        if math.isfinite(float(torch.nn.utils.clip_grad_norm_(learnt, 1.0))):
            optimiser.step()
        step += 1
        if time.time() - told > 30:
            told = time.time()
            memory = f", {torch.cuda.max_memory_allocated() / 1e9:.1f} GB of card" if device == "cuda" else ""
            print(f"step {step}, {spent / 60:.1f} of {ask.hours * 60:.0f} minutes, hidden scan off by {tally[0] / tally[2]:.4f} from all, {tally[1] / tally[2]:.4f} from the first {LONG}{memory}", flush=True)
            tally = [0.0, 0.0, 0]
    pool.shutdown(cancel_futures=True)
    print("finished", flush=True)


if __name__ == "__main__":
    main()
