"""Teaches a small network to give every point of papyrus 128 numbers, the first 64 of use alone, from the sheet embedding's lessons.

    python -u train_points.py out/lessons out/mine --hours 8 [--places coarse] [--upload FOLDER]

Four lessons at once: which points round here, in this block, are on my sheet and not the next one; how many laps lie between two traced points,
with turnfield's own count as a guide where nobody has traced; what was in the hidden pieces of the scan; and how much papyrus lies round each point.
Carries on from the last save. An empty file OUT/STOP ends it, saving first.
OUT ends up with looks.jsonl (losses and scores), weights.pt (the averaged network) and last.pt (to carry on from)."""

import argparse
import json
import math
import random
import signal
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

import here  # noqa: F401, finds the network and the pipeline
from points import Air, LEVELS, LONG, MORE, SHEET, SHORT, Around, Facts, Fill, Line, Points, WIDE, WIDTHS, fitting, grown_from, restored, warmed
from train import Shelf, describing, replaced, sent, turnfields_own  # sets the path for the next one
import drawn as drawing
import faces
import splitjudge
import joined
import onward
from thicken import fuller, parted, taught
from turnfield.net import TurnField
import views
from views import view

HIDE, SHARE = 16, 0.6  # the side of a hidden cube in voxels, and how much of the scan is hidden


def hidden(scan, generator=None):
    """The scan with cubes of it blanked, and where."""
    b, _, *n = scan.shape
    cells = torch.rand(b, 1, *(-(-k // HIDE) for k in n), generator=generator).to(scan.device) < SHARE
    where = F.interpolate(cells.float(), scale_factor=HIDE)[:, :, : n[0], : n[1], : n[2]] > 0
    return scan.masked_fill(where, 0.0), where


def filled(said, scan, where):
    """Error over the hidden voxels of papyrus, and over those in plain sight."""
    wrong, on = (said - scan.clamp(-3, 4)) ** 2, scan > -1
    return wrong[where & on].mean(), wrong[~where & on].mean()


@torch.no_grad()
def explained(net, fill, lessons, device, first):
    """Share of the hidden scan's ups and downs the network gets back, on scrolls it never learned from. 0 is the block's mean."""
    generator, left, whole = torch.Generator().manual_seed(1), 0.0, 0.0
    for _, lesson in lessons:
        scans, ramps, _ = view(lesson, device)
        for scan, ramp in zip(scans[:1], ramps[:1]):
            blank, where = hidden(scan[None], generator)
            with torch.autocast(device, torch.bfloat16, enabled=device == "cuda"):
                said = fill(net(blank, ramp[None]), first)
            true = scan[None].clamp(-3, 4)[on := where & (scan[None] > -1)]
            left, whole = left + float(((said.float()[on] - true) ** 2).sum()), whole + float(((true - true.mean()) ** 2).sum())
    return round(1 - left / whole, 4)


def asked(lesson, nets, sharp, guide, ask, device, drawn, back=None, shown=None, twin=None):
    """One place's loss over every objective, and its parts. guide: turnfield, or None where its count isn't asked. A block without labels
    of some kind counts for nothing there. back: is given the loss over all but the hidden scan before that part is begun, to take it back through the
    network at once. It comes to the same, and only half as much has to be held on the card. A place's two blocks are then taken one after the other too,
    which halves it again. shown: one block that is already drawn. twin: for a block shown at two sizes, how the second lies in the first, and the first's rate."""
    net, some = nets["net"], lambda: drawn.choice((SHORT, LONG))
    if shown is None and back and getattr(ask, "twice", 0) and not hasattr(lesson, "better") and drawn.random() < ask.twice:
        *shown, link, by = views.twice(lesson, device, drawn)
        twin = dict(link=link, by=by)
    scans, ramps, points = shown or view(lesson, device, drawn)
    if back and len(scans) > 1:
        many, found = len(scans), []
        for b in range(many):
            loss, parts = asked(lesson, nets, sharp, guide, ask, device, drawn, lambda loss: back(loss / many), (scans[b : b + 1], ramps[b : b + 1], points[b : b + 1]), twin)
            found.append(parts)
            if b < many - 1:
                back(loss / many)
        return loss / many, {k: float(np.mean([f[k] for f in found if k in f])) for k in {k for f in found for k in f}}
    better, rows = getattr(lesson, "better", None), points  # a better teacher's answers, for places nobody has traced
    points, traced = parted(points if better is None else [(at[:0], row[:0]) for at, row in points])
    blank, where = hidden(scans)
    with torch.autocast(device, torch.bfloat16, enabled=device == "cuda"):
        field = net(scans, ramps)
        turns, maps, rates, across = net.turn, net.lap, net.rate, getattr(net, "across", None)
        whole = nets["fill"](field) if getattr(ask, "keep", 0) else None
        given = (*nets["line"](field), net.line, net.across) if getattr(ask, "back", 0) else None
    gentle = getattr(ask, "gentle", 1.0)  # new parts' own losses come in over the first steps
    parts = dict(sheets=joined.lesson(field[:, :SHEET], scans, points, sharp[0].clamp(0.1, 20), sharp[1]))
    weigh = dict(alike=getattr(ask, "alike", 2.0), sheets=ask.sheets, hidden=getattr(ask, "fill", 1.0), seen=0.3 * getattr(ask, "fill", 1.0), laps=getattr(ask, "laps", 1.0), between=getattr(ask, "between", 0), pace=ask.pace, guide=ask.guide, map=ask.map, facts=ask.facts, gaps=ask.facts if getattr(ask, "gaps", None) is None else ask.gaps, around=ask.round, air=getattr(ask, "air", 0), told=getattr(ask, "told", 0), joins=getattr(ask, "between_places", 0), own_lap=getattr(ask, "own_lap", 0), doubt=getattr(ask, "doubt", 0), onward=getattr(ask, "onward", 0), held=getattr(ask, "holding", 0), page=getattr(ask, "page", 0), spacing=getattr(ask, "spacing", 0), wide=getattr(ask, "grow", 0), grey=getattr(ask, "keep", 0) / 2, grain=getattr(ask, "keep", 0) / 2, line=getattr(ask, "back", 0), bend=0.3 * getattr(ask, "back", 0))
    parts["around"] = nets["around"](field, scans, some())
    if whole is not None:  # the scan as it is, back out of the numbers: its grey and its grain
        on = scans > torch.stack([joined.halfway(s) for s in scans]).view(-1, 1, 1, 1, 1)
        parts["grey"], parts["grain"] = joined.shares(whole.float(), scans.clamp(-3, 4), on)
    if given is not None:
        parts["line"], parts["bend"] = joined.given_back(*given, scans)
    if turns is not None:
        parts["laps"] = joined.counted(turns, points, scans, getattr(ask, "clear", 1.0), tight=getattr(ask, "tight", 1.0))
        parts["between"] = joined.in_between(turns, scans, points, traced) if getattr(ask, "between", 0) else None
        parts["pace"] = joined.paced(turns, points) if ask.pace else None
    if getattr(ask, "air", 0):
        parts["air"] = joined.aired(nets["air"](field), scans, ramps)
    if ask.facts:
        truths = [joined.facts(s[0], r[0], *p, ask.more) for s, r, p in zip(scans, ramps, traced)]
        parts["facts"], parts["gaps"] = joined.known(nets["facts"](field, some()), rates, nets["facts"].sizes, truths)
    if getattr(ask, "between_places", 0):
        parts["joins"] = faces.loss(nets["between"], field[:, :LONG], scans, ramps, traced if better is None else rows, better)
    weigh |= {k: weigh[k] * gentle for k in ("onward", "page", "doubt", "wide")}
    if (getattr(ask, "onward", 0) or getattr(ask, "page", 0)) and better is None:
        still, open_ = field[:, :LONG].detach(), getattr(ask, "open", 0.0)
        lit = still + open_ * (field[:, :LONG] - still) if open_ else still  # how much of what drawing asks for reaches the network
        parts["onward"] = onward.loss(nets["onward"], lit, scans, ramps, traced) if ask.onward else None
        parts["page"] = drawing.loss(nets["drawn"], lit, scans, ramps, traced) if ask.page else None
    if getattr(ask, "old", None) is not None and turns is not None:
        with torch.no_grad(), torch.autocast(device, torch.bfloat16, enabled=device == "cuda"):
            ask.old(scans, ramps)
        parts["held"] = joined.no_worse(turns, ask.old.turn.float(), points if better is None else rows, better and better[:3])
    if getattr(ask, "spacing", 0) and turns is not None:
        parts["spacing"] = joined.spaced(rates, across, points if better is None else rows, better and better[:3])
    if getattr(ask, "doubt", 0) and turns is not None and better is None:
        parts["doubt"] = joined.owned_up(turns, net.doubt, across, points)
    if twin is not None and turns is not None:
        if "first" in twin:
            parts["alike"] = joined.alike(rates, **twin)
        else:
            twin["first"] = rates.detach()
    known = None
    if getattr(ask, "own_lap", 0) and turns is not None:
        parts["own_lap"], known = faces.in_own_lap(maps, scans, traced)
    if better is not None and turns is not None:
        parts["told"] = joined.told(turns, rows, *better[:3])
    if guide is not None and turns is not None:
        with torch.no_grad(), torch.autocast(device, torch.bfloat16, enabled=device == "cuda"):
            theirs = guide(scans, ramps)[0].float()  # its own stated doubt is left out: it is surest where it is wrong, on two faces of one thick sheet
        parts["guide"], parts["map"] = joined.as_told(turns, theirs, scans) if better is None else None, joined.in_lap(maps, guide.lap.float(), known)
    weighed = lambda some: sum(weigh[k] * v for k, v in some.items() if v is not None)
    loss = weighed(parts)
    if back:
        back(loss)
        parts, loss = {k: v.detach() if torch.is_tensor(v) else v for k, v in parts.items()}, 0
        del field, turns, maps, rates, whole, given
        net.turn = net.lap = net.rate = net.doubt = None
    with torch.autocast(device, torch.bfloat16, enabled=device == "cuda"):
        if getattr(net, "own", None) is not None:  # filling in teaches the later numbers' own way alone, so the body needs no second pass backwards
            with torch.no_grad():
                guess = net(blank, ramps, count=False)
            guess, said = torch.cat([guess[:, :LONG], net.beside().float()], 1), None
        else:
            guess = net(blank, ramps, count=False)
            said = nets["fill"](guess, some())
        more = nets["fill"](guess, held=LONG) if guess.shape[1] > LONG else None  # the numbers past 128 are for this alone
    last = {} if said is None else dict(zip(("hidden", "seen"), filled(said.float(), scans, where)))
    if more is not None:
        last["wide"], _ = filled(more.float(), scans, where)
    loss, parts = loss + weighed(last), {k: v for k, v in (parts | last).items() if v is not None}
    return loss, {k: float(torch.as_tensor(v).detach()) for k, v in parts.items()}


@torch.no_grad()
def given_back(net, nets, lessons, device):
    """Share of the scan in plain sight that comes back out of the numbers, on papyrus of scrolls never learned from: 1 is all of it, 0 a flat guess."""
    found = {}
    for group, lesson in lessons:
        scans, ramps, _ = view(lesson, device)
        for scan, ramp in zip(scans[:1, None], ramps[:1, None]):
            with torch.autocast(device, torch.bfloat16, enabled=device == "cuda"):
                field = net(scan, ramp, count=False)
                said, back = nets["fill"](field, LONG), nets["line"](field) if "line" in nets else None
            got = dict(zip(("grey", "grain"), joined.shares(said.float(), scan.clamp(-3, 4), scan > joined.halfway(scan[0]))))
            if back:
                got["line"] = joined.given_back(*back, net.line, net.across, scan)[0]
            for k, v in got.items():
                found.setdefault(group, {}).setdefault(k, []).append(1 - float(v))
    return {g: {k: round(float(np.mean(v)), 4) for k, v in m.items()} for g, m in found.items()}


@torch.no_grad()
def read_plainly(net, lessons, device, many=6000):
    """Share of the scan's own voxels on papyrus that a plain straight sum gives back from the numbers: half the places fitted, the other half asked."""
    found = {}
    for group, lesson in lessons:
        scans, ramps, _ = view(lesson, device)
        with torch.autocast(device, torch.bfloat16, enabled=device == "cuda"):
            field = net(scans[:1], ramps[:1], count=False)
        b, _, z, y, x = scans[:1].shape
        cells = scans[:1].view(1, z // 2, 2, y // 2, 2, x // 2, 2).permute(0, 2, 4, 6, 1, 3, 5).flatten(1, 3)[0].flatten(1).T.float()
        on = torch.nonzero(cells.mean(1) > joined.halfway(scans[0]))[:, 0]
        on = on[torch.randint(len(on), (many,), generator=torch.Generator().manual_seed(0)).to(on.device)]
        found.setdefault(group, []).append((field[0].float().flatten(1).T[on], cells[on]))
    out = {}
    for group, some in found.items():
        numbers, cells = (torch.cat(v).double() for v in zip(*some))
        fit = torch.arange(len(cells), device=cells.device) % 2 == 0
        for name, n in dict(long=LONG, all=numbers.shape[1]).items():
            A = torch.cat([numbers[:, :n], torch.ones_like(numbers[:, :1])], 1)
            W = torch.linalg.solve(A[fit].T @ A[fit] + 1e-3 * fit.sum() * torch.eye(n + 1, device=A.device, dtype=A.dtype), A[fit].T @ cells[fit])
            out.setdefault(group, {})[name] = round(1 - float(((A[~fit] @ W - cells[~fit]) ** 2).mean() / cells[~fit].var(0).mean()), 4)
    return out


def counting(net, device):
    """The turn it counts at each block's points, as one column."""
    def describe(scans, ramps, points):
        out = []
        for scan, ramp, (at, _) in zip(scans, ramps, points):
            with torch.autocast(device, torch.bfloat16, enabled=device == "cuda"):
                said = net(scan[None], ramp[None])
            out.append(joined.read(said[0].float() if isinstance(said, tuple) else net.turn, at))
        return out

    return describe


def laps_of(net, device):
    """The turn at each point of a block, and where in its lap each lies."""
    def describe(scan, ramp):
        with torch.no_grad(), torch.autocast(device, torch.bfloat16, enabled=device == "cuda"):
            said = net(scan[None], ramp[None])
        return (said[0] if isinstance(said, tuple) else net.turn).float(), net.lap[0].float()

    return describe


def pace_of(net, scan, ramp, times=8):
    """Milliseconds to read a block, on whatever this runs on."""
    device = scan.device.type
    wait = torch.cuda.synchronize if device == "cuda" else (lambda: None)
    with torch.no_grad(), torch.autocast(device, torch.bfloat16, enabled=device == "cuda"):
        net(scan, ramp)
        wait()
        begun = time.time()
        for _ in range(times):
            net(scan, ramp)
        wait()
    return round((time.time() - begun) / times * 1000, 1)


def kept(out, folder, name):
    try:
        import shutil

        shutil.copy2(out / name, folder)
    except Exception as wrong:
        print("not copied:", str(wrong)[:200], flush=True)


def reach(net):
    """How the last block read was looked at: at the two coarser layers, the share given to each reach, and how far off the picked places lie, in voxels."""
    shares = {name: sum(m.share.float().mean((0, 2, 3, 4)).cpu() for m in down) / len(down) for name, down in zip(LEVELS[1:], net.down[1:])}
    said = {k: [round(v, 2) for v in s.tolist()] for k, s in shares.items()}
    said |= {k + " picks": round(float(look.gone.norm(dim=2).mean()) * 2 ** (LEVELS.index(k) + 1), 1) for k, look in net.look.items()}
    return said | {k + " follows": round(float(look.gone.norm(dim=2).mean()) * 2 ** (LEVELS.index(k) + 1), 1) for k, look in net.follow.items()}


def main():
    ask = argparse.ArgumentParser()
    ask.add_argument("lessons", type=Path)
    ask.add_argument("out", type=Path)
    ask.add_argument("--turnfield", default="weights.pt")
    ask.add_argument("--hours", type=float, default=8, help="of training in all, stops not counted")
    ask.add_argument("--batch", type=int, default=2, help="places a step, two blocks each")
    ask.add_argument("--places", nargs="*", default=["coarse"], choices=LEVELS, help="where each point picks its own places to look")
    ask.add_argument("--steps", type=int, default=0, help="stop after so many. The learning rate follows steps or hours, whichever is further along")
    ask.add_argument("--rate", type=float, default=2e-3)
    ask.add_argument("--look", type=float, default=10, help="minutes between scores")
    ask.add_argument("--judges", type=int, default=60)
    ask.add_argument("--least", type=int, default=300)
    ask.add_argument("--sheets", type=float, default=1.0, help="how much telling sheets apart counts beside filling in")
    ask.add_argument("--start", type=Path, help="weights to begin from, for a new run")
    ask.add_argument("--no-turns", action="store_true", help="leave out counting laps")
    ask.add_argument("--round", type=float, default=1.0, help="how much saying what lies round each point counts")
    ask.add_argument("--guide", type=float, default=0.5, help="how much turnfield's count weighs beside the traced laps; it's asked at every other place")
    ask.add_argument("--always", action="store_true", help="ask turnfield at every place and not every other one")
    ask.add_argument("--laps", type=float, default=1.0, help="how much the count between traced laps counts")
    ask.add_argument("--fill", type=float, default=1.0, help="how much filling in hidden scan counts")
    ask.add_argument("--gaps", type=float, help="how much the count's own pace against the true spacing counts; as --facts if not given")
    ask.add_argument("--map", type=float, default=1.0, help="how much matching turnfield's map of where in its lap each point lies counts; the count is built on it")
    ask.add_argument("--facing", action="store_true", help="give the network the direction across the sheet at each point; only for a run from scratch")
    ask.add_argument("--line", action="store_true", help="give the network the scan along the line straight across the sheet at each point; can be added to older weights")
    ask.add_argument("--stored", action="store_true", help="read the count from the 128 numbers and not from the layer before them; older weights are carried over")
    ask.add_argument("--wide", action="store_true", help="a network half as wide again with 192 numbers, the first 128 as they were; grows out of narrower weights. Needs --stored")
    ask.add_argument("--grow", type=float, default=1.0, help="with --wide: how much filling in hidden scan counts for the numbers past 128, which nothing else teaches")
    ask.add_argument("--air", type=float, default=0.0, help="how much saying where the air lies on each side of a sheet, and how wide it is, counts")
    ask.add_argument("--clear", type=float, default=1.0, help="how many times as much the count between neighbouring laps counts where clear air parts them")
    ask.add_argument("--pace", type=float, default=0.0, help="how much the pace of the count over a whole block counts")
    ask.add_argument("--whole", action="store_true", help="use all the hours, even if the scores stand still for a while")
    ask.add_argument("--facts", type=float, default=0.0, help="how much the gap to the next sheet, the sheet's thickness and its lean count")
    ask.add_argument("--more", action="store_true", help="with --facts: the gap to the next sheet inward and the way the fibres run too")
    ask.add_argument("--between", type=float, default=0.0, help="how much the count at any place between two traced laps counts, by how far between them it lies")
    ask.add_argument("--zoom", type=float, nargs=2, default=views.ZOOM, help="how much larger and smaller papyrus is shown, as powers of e")
    ask.add_argument("--extra", type=Path, nargs="*", default=[], help="folders of more lessons, such as made pressed papyrus, their other sides in sides/")
    ask.add_argument("--share", type=float, nargs="*", default=[0.25], help="how many places come from each of those folders; one number is shared out by their files")
    ask.add_argument("--tight", type=float, default=1.0, help="how many times as much the count counts where laps lie close as shown")
    ask.add_argument("--guard", help="stop when the exact count on the judges with this in their name falls: see --fall")
    ask.add_argument("--fall", type=float, default=0.03, help="how far it may fall under its first look, at two looks running")
    ask.add_argument("--split-judge", type=Path, help="kept places with sheets split into layers, and the same ones whole in whole/, scored at each look")
    ask.add_argument("--expect", nargs="*", default=[], help="FOLDER=N for the --extra folders: how many files each must hold, or it won't start")
    ask.add_argument("--unguided", nargs="*", default=[], help="names that begin like this aren't shown turnfield's count, where it's known to be wrong")
    ask.add_argument("--aside", nargs="*", default=[], help="names in the --extra folders that begin like this are kept from the training and scored in its place")
    ask.add_argument("--sides", type=Path, help="where thicken.py put the points on the sides of sheets that the tracing leaves out")
    ask.add_argument("--taught", type=Path, help="a folder of a better teacher's answers for places nobody has traced: thicken.taught says what a file holds")
    ask.add_argument("--told", type=float, default=1.5, help="how much those answers count; turnfield's own count isn't asked where they are given")
    ask.add_argument("--keep", type=float, default=0.0, help="how much it counts to give back the scan in plain sight, half for its grey and half for its grain")
    ask.add_argument("--back", type=float, default=0.0, help="with --line: how much it counts to give back the line across the sheet, mostly round the nearest face, and the sheet's bend")
    ask.add_argument("--between-places", type=float, default=0.0, help="how much it counts to say what lies between two places, a crack or a gap, and whether they share a face")
    ask.add_argument("--direct", action="store_true", help="with --line and --stored: send the line straight to the 128 numbers too, and read where in its lap a point lies from them by itself")
    ask.add_argument("--quick", type=float, default=3.0, help="with --direct: how many times faster those new parts learn")
    ask.add_argument("--warm", type=int, default=80, help="with --direct and --start: on how many places those new parts are started off by themselves")
    ask.add_argument("--far", action="store_true", help="also read the scan along a longer, coarser line across the sheet, 48 voxels each way")
    ask.add_argument("--follow", nargs="*", default=[], choices=LEVELS, help="the layers at which each point also looks along its own sheet, bending with it")
    ask.add_argument("--page", type=float, default=0.0, help="how much it counts to say which papyrus of a lap its page runs along")
    ask.add_argument("--through", type=float, default=0.0, help="with --onward or --page: how much of that also teaches the network and not only the part that answers, once a look has shown that the count held")
    ask.add_argument("--hold", type=Path, help="an earlier network, whose right answers on the count are not to be lost")
    ask.add_argument("--holding", type=float, default=1.0, help="how much that counts")
    ask.add_argument("--look-steps", type=int, help="steps between scores, in place of --look's minutes")
    ask.add_argument("--settled", type=float, default=1.0, help="how fast what was there before learns, beside the parts that are new in this training. Can be changed at a restart")
    ask.add_argument("--first-look", type=int, default=0, help="with --look-steps: one more, early, at this step")
    ask.add_argument("--readers", type=int, default=4, help="files opened at once")
    ask.add_argument("--onward", type=float, default=0.0, help="how much it counts to say which papyrus carries a page on, past where it is shown")
    ask.add_argument("--doubt", type=float, default=0.0, help="with --stored: also say how unsure the count is at each point; how much it counts that this fits")
    ask.add_argument("--own", action="store_true", help="with --wide: give the numbers past 128 a small way of their own from the scan")
    ask.add_argument("--twice", type=float, default=0.0, help="share of traced places where one block is shown at two sizes, in place of two blocks: the spacing read from it must grow as much")
    ask.add_argument("--alike", type=float, default=2.0, help="with --twice: how much that counts")
    ask.add_argument("--spacing", type=float, default=0.0, help="with --stored: read the spacing of the sheets from the 128 numbers and count one turn for each; how much it counts that this alone gives the true turns")
    ask.add_argument("--own-lap", type=float, default=0.0, help="how much traced sheets' own word counts on where in its lap a place lies; turnfield's isn't asked there")
    ask.add_argument("--upload")
    ask = ask.parse_args()
    ask.out.mkdir(parents=True, exist_ok=True)
    views.ZOOM = ask.zoom
    device = "cuda" if torch.cuda.is_available() else "cpu"
    autocast = lambda: torch.autocast(device, torch.bfloat16, enabled=device == "cuda")
    torch.manual_seed(0)
    shelf = Shelf(ask.lessons, ask.judges)
    while (n := shelf.look()) < ask.least and not (ask.lessons / "DONE").exists():
        print(f"{n} lessons so far, waiting for {ask.least}", flush=True)
        time.sleep(20)

    long = LONG + MORE if ask.wide else LONG
    net, fill = Points(places=ask.places, turns=not ask.no_turns, facing=ask.facing, line=ask.line, stored=ask.stored, direct=ask.direct, spacing=ask.spacing > 0, far=ask.far, follow=ask.follow, doubt=ask.doubt > 0, own=ask.own, widths=WIDE if ask.wide else WIDTHS, long=long).to(device), Fill(long).to(device)
    around, facts = Around(long).to(device), Facts(ask.more, long).to(device)
    sharp = torch.nn.Parameter(torch.tensor([1.0, 2.0], device=device))  # how a distance turns into a chance: steepness, and where it is even
    both = torch.nn.ModuleDict(dict(net=net, fill=fill, around=around) | (dict(facts=facts) if ask.facts else {}) | (dict(air=Air().to(device)) if ask.air else {}) | (dict(between=faces.Between().to(device)) if ask.between_places else {}) | (dict(onward=onward.Onward().to(device)) if ask.onward else {}) | (dict(drawn=drawing.Drawn().to(device)) if ask.page else {}) | (dict(line=Line().to(device)) if ask.back else {}))
    if ask.start and not (ask.out / "last.pt").exists():
        first = {k: v.float() for k, v in torch.load(ask.start, map_location=device, weights_only=True).items()}
        if ask.stored and "net.count.6.weight" in first:  # its count was read from the layer before the numbers: carry it over to them
            from views import load

            some = random.Random(0).sample([f for v in shelf.learn.values() for f in v], min(24, sum(map(len, shelf.learn.values()))))
            blocks = ((s[None], r[None]) for f in some for s, r in zip(*view(load(f)[0], device, random.Random(f.stem))[:2]))
            first = {k: v for k, v in first.items() if not k.startswith("net.")} | {"net." + k: v for k, v in restored(fitting(first).to(device).eval(), blocks).state_dict().items()}
            print(f"the count is now read from the {LONG} numbers, fitted to the old one on {len(some)} places", flush=True)
        said = both.load_state_dict(grown_from(first, both.state_dict()), strict=False)
        print(f"beginning from {ask.start}; new here: {len(said.missing_keys)} pieces, not used: {said.unexpected_keys}", flush=True)
    ask.old, ask.open, ask.gentle = None, 0.0, 1.0
    if ask.hold:
        ask.old = fitting({k: v.float() for k, v in torch.load(ask.hold, map_location="cpu", weights_only=True).items()}).to(device).eval().requires_grad_(False)
        print(f"what {ask.hold} counts right is not to be lost", flush=True)
    guide = None
    if ask.guide and not ask.no_turns:
        guide = TurnField()
        guide.load_state_dict({k: v.float() for k, v in torch.load(ask.turnfield, map_location="cpu", weights_only=True).items()})
        guide.to(device).eval().requires_grad_(False)
    if ask.direct and guide is not None and not (ask.out / "last.pt").exists() and ask.start and "net.late.0.weight" not in first:
        from views import load

        every = [f for v in shelf.learn.values() for f in v]
        some = random.Random(1).sample(every, min(ask.warm, len(every)))
        blocks = [(s[None], r[None]) for f in some for s, r in zip(*view(load(f)[0], device, random.Random(f.stem))[:2])]
        warmed(net, guide, blocks)
        net.train()
    extra = [(folder, sorted(folder.glob("*.npz"))) for folder in ask.extra]
    asked_for = {Path(k): n for k, n in (e.rsplit("=", 1) for e in ask.expect)}
    if unknown := set(asked_for) - {*ask.extra, ask.taught}:
        sys.exit(f"not starting: --expect names {', '.join(map(str, unknown))}, which this run doesn't use")
    for folder, files in extra:
        wanted = asked_for.get(folder)
        if not files or (wanted and len(files) != int(wanted)):
            sys.exit(f"not starting: {folder} holds {len(files)} files" + (f", and {wanted} were expected" if wanted else ""))
    if ask.taught:
        wanted, held = asked_for.get(ask.taught), len(list(ask.taught.glob("*.npz")))
        if not held or (wanted and held != int(wanted)):
            sys.exit(f"not starting: {ask.taught} holds {held} files" + (f", and {wanted} were expected" if wanted else ""))
    aside = [f for _, files in extra for f in files if f.name.startswith(tuple(ask.aside))]
    extra = [(folder, [f for f in files if not f.name.startswith(tuple(ask.aside))]) for folder, files in extra]
    assert len(ask.share) in (1, len(extra)), "one share for all the folders, or one each"
    counts = [len(files) for _, files in extra]
    shares = ask.share if len(ask.share) > 1 or len(extra) == 1 else [ask.share[0] * n / max(sum(counts), 1) for n in counts]
    extra = [(share, files) for share, (_, files) in zip(shares, extra) if files]
    print("more lessons: " + (", ".join(f"{len(files)} files for {share:.0%} of places" for share, files in extra) or "none"), flush=True)
    learnt = [*both.parameters(), sharp]
    quick = [p for name, p in both.named_parameters() if name.startswith(("net.late.", "net.place.", "net.spacing.", "net.far.", "net.farther.", "net.follow.", "net.unsure.", "net.own."))]
    fresh = [p for name, p in both.named_parameters() if name.startswith(("net.follow.", "net.unsure.", "net.own.", "onward.", "drawn."))]
    among = lambda p, some: any(p is q for q in some)
    groups = [dict(params=[p for p in learnt if among(p, quick) == fast and among(p, fresh) == new], times=(ask.quick if fast else 1.0) * (1.0 if new else ask.settled)) for fast in (False, True) for new in (False, True)]
    groups = [g for g in groups if g["params"]]
    print("learning rates: " + ", ".join(f"{g['times'] * ask.rate:.1e} for {sum(p.numel() for p in g['params']):,} weights" for g in groups), flush=True)
    optimiser = torch.optim.AdamW([dict(g) for g in groups], ask.rate, weight_decay=0.02, betas=(0.9, 0.98))
    average = {k: v.clone() for k, v in both.state_dict().items()}
    step, spent, looks = 0, 0.0, ask.out / "looks.jsonl"
    if (ask.out / "last.pt").exists():
        saved = torch.load(ask.out / "last.pt", map_location=device, weights_only=True)
        both.load_state_dict(saved["both"])
        optimiser.load_state_dict(saved["optimiser"])
        for now, g in zip(optimiser.param_groups, groups):
            now["times"] = g["times"]  # as asked for this time, not as it was saved
        average, step, spent, sharp.data = saved["average"], saved["step"], saved["spent"], saved["sharp"]
        print(f"carrying on from step {step}, {spent / 60:.0f} minutes in", flush=True)

    pool = ThreadPoolExecutor(ask.readers)

    def tell(line):
        with open(looks, "a") as f:
            f.write(json.dumps(line) + "\n")
        print(json.dumps(line), flush=True)
        if ask.upload:
            pool.submit(sent, ask.out, ask.upload, "weights" in line)

    def save():
        state = dict(both=both.state_dict(), average=average, optimiser=optimiser.state_dict(), step=step, spent=spent, sharp=sharp.data)
        replaced(ask.out / "last.pt", lambda p: torch.save(state, p))
        replaced(ask.out / "weights.pt", lambda p: torch.save({k: v.half() for k, v in average.items()}, p))

    from views import load

    judges = shelf.judges() + [("kept aside " + f.stem.split("_")[0], load(f)[0]) for f in aside[:: max(len(aside) // 24, 1)]]

    numbered = [j for j in judges if not j[0].startswith("breaks")]  # there laps on either side of a break aren't numbered as turns
    test = joined.Test(judges, device)

    kept_places = {}
    if ask.between_places:  # scored on kept places of every scroll that has them, 8 apiece
        for name, lesson in numbered:
            if len(kept_places.setdefault(name, [])) < 8:
                kept_places[name].append(view(lesson, device))

    def compare():
        """What others get on the same pairs, turnfield's own count among them, and how long each takes."""
        if guide is not None:
            tell(dict(kind="compare", of="turnfield 1.0's count", step=step, scores=test(counting(guide, device), apart=joined.by_count)["all"], turns=joined.turns_right(counting(guide, device), numbered, device), facing={scroll: faces.facing_right(laps_of(guide, device), some) for scroll, some in kept_places.items()}))
            scan, ramp, _ = view(judges[0][1], device, random.Random(0))
            tell(dict(kind="speed", side=scan.shape[-1], ms=dict(ours=pace_of(net, scan[:1], ramp[:1]), turnfield=pace_of(guide, scan[:1], ramp[:1]))))
        depth = lambda scans, ramps, points: [joined.read(r, at) for r, (at, _) in zip(ramps, points)]
        tell(dict(kind="compare", of="the way out alone, which the network is given", step=step, scores=test(depth)["all"]))
        for name, describe in turnfields_own(ask.turnfield, device).items():
            tell(dict(kind="compare", of=name, step=step, scores=test(describe, apart=joined.angle)["all"]))

    def numbers(scan, ramp):
        with torch.no_grad(), torch.autocast(device, torch.bfloat16, enabled=device == "cuda"):
            return net(scan[None], ramp[None], count=False)[0, :LONG]

    def fallen():
        """Whether the exact count on the scroll that guards the run has been --fall under its first look at two looks running."""
        lines = [l for l in map(json.loads, looks.read_text().splitlines()) if l["kind"] == "look"]
        lines = [l for l, after in zip(lines, [*lines[1:], None]) if after is None or after["step"] > l["step"] + 100]  # a restart looks twice
        level = [np.mean([s[k] for k in ("1 apart", "2 apart")]) for l in lines for name, s in l["scores"].get("turns", {}).items() if ask.guard in name]
        if level:
            print(f"{ask.guard}, exact count 1 and 2 apart, look by look: " + " ".join(f"{v:.3f}" for v in level), flush=True)
        return len(level) > 2 and max(level[-2:]) < level[0] - ask.fall

    def opened_at():
        """The step from which drawing may teach the network too: that of the first trained look, if the newest look's exact count is no more than
        .02 under the first one's over the three scrolls that choose. None if it isn't so."""
        lines = [l for l in map(json.loads, looks.read_text().splitlines()) if l["kind"] == "look"] if looks.exists() else []
        level = [np.mean([s[k] for name, s in l["scores"].get("turns", {}).items() if any(n in name for n in ("0139", "0172", "0343P")) for k in ("1 apart", "2 apart")]) for l in lines]
        trained = [l["step"] for l in lines if l["step"] > 0]
        held = bool(trained) and level[-1] >= level[0] - 0.02
        if ask.through and trained:
            print(f"exact count at the first look {level[0]:.3f}, now {level[-1]:.3f}: drawing {'teaches the network too' if held else 'teaches only its own parts'}", flush=True)
        return trained[0] if held else None

    def finished():
        """No better over the last six looks than over the six before, at telling sheets apart and at filling in."""
        lines = [l for l in map(json.loads, looks.read_text().splitlines()) if l["kind"] == "look"]
        if ask.steps or ask.whole or spent < 2 * 3600 or len(lines) < 12:
            return False
        gain = lambda of: np.mean([of(l) for l in lines[-6:]]) - np.mean([of(l) for l in lines[-12:-6]])
        mean = lambda l: np.mean([s[k] for part in ("sheet", "count") for s in l["scores"].get(part, {}).values() for k in ("easy", "hard") if k in s])
        return gain(mean) < 0.003 and gain(lambda l: l["explained"]["long"]) < 0.002

    split_places = sorted(ask.split_judge.glob("*.npz")) if ask.split_judge else []
    if ask.split_judge and (not split_places or any(not (p.parent / "whole" / p.name).exists() for p in split_places)):
        sys.exit(f"not starting: {ask.split_judge} is empty or lacks whole/")
    if ask.split_judge:
        print(f"{len(split_places)} split places to judge by", flush=True)

    if step == 0:
        held = {"traced": sum(len(v) for v in shelf.learn.values())} | {str(folder): len(list(folder.glob("*.npz"))) for folder in [*ask.extra, *([ask.taught] if ask.taught else [])]} | {"of them kept aside": len(aside)}
        (ask.out / "ran-with.json").write_text(json.dumps(dict(asked={k: str(v) for k, v in vars(ask).items()}, places=held), indent=1))
        tell(dict(kind="ran with", places=held))
        compare()
    drawn = random.Random(step + 7)

    def opened(lesson, path):
        if found := taught(lesson, ask.taught):
            lesson, better = found
            lesson.better = better
            return lesson
        return fuller(lesson, ask.sides, path.parent / "sides")

    def coming():
        usual = 1 - sum(share for share, _ in extra)
        files = drawn.choices([None, *(f for _, f in extra)], [usual, *(share for share, _ in extra)])[0]
        path = drawn.choice(files or shelf.learn[drawn.choice(sorted(shelf.learn))])
        return pool.submit(lambda p: opened(load(p)[0], p), path)

    queue = [coming() for _ in range(max(8, 4 * ask.batch))]
    begun, before, looked, told, saved = time.time(), spent, spent, time.time(), time.time()
    if step == 0:
        looked = -1e9  # a first look before any training, to see what the start is worth
    tally = dict(sheets=0.0, laps=0.0, between=0.0, pace=0.0, guide=0.0, map=0.0, facts=0.0, gaps=0.0, around=0.0, air=0.0, told=0.0, joins=0.0, own_lap=0.0, doubt=0.0, onward=0.0, page=0.0, held=0.0, spacing=0.0, alike=0.0, wide=0.0, grey=0.0, grain=0.0, line=0.0, bend=0.0, hidden=0.0, seen=0.0)
    seen = dict.fromkeys(tally, 0)  # each loss is the mean over the places it was asked at
    looked_step, open_from = step if step else None, opened_at()
    limit, missed, begun_at = ask.hours * 3600, 0, step

    told_to_stop = []
    signal.signal(signal.SIGTERM, lambda *_: told_to_stop.append(1))  # kill PID saves and stops, as a file STOP does

    def back(loss):
        if not torch.isfinite(loss):
            raise ValueError("a loss that isn't a number")
        (loss / ask.batch).backward()

    while True:
        spent = before + time.time() - begun
        done = min(step / ask.steps if ask.steps else spent / limit, 1)  # by steps where they're given, so that a slow card learns the same as a quick one
        over = done >= 1 or spent > limit or (ask.out / "STOP").exists() or bool(told_to_stop)
        if over or spent - looked > ask.look * 60 or (ask.look_steps and (step % ask.look_steps == 0 or step == ask.first_look) and step != looked_step):
            looked, looked_step = spent, step
            now = {k: v.clone() for k, v in both.state_dict().items()}
            both.load_state_dict(average)
            parts = dict(sheet=slice(0, SHEET), free=slice(SHEET, SHORT), short=slice(0, SHORT), long=slice(0, LONG))
            scores = test(describing(net, device), parts)
            if net.turn is not None:
                scores["count"] = test(counting(net, device), apart=joined.by_count)["all"]
                scores["turns"] = joined.turns_right(counting(net, device), numbered, device, net=net)
                if ask.spacing:
                    scores["spacing"] = joined.spacing_followed(net, numbered, device, facts if ask.facts else None)
                if ask.doubt:
                    scores["doubt"] = joined.doubt_right(net, numbered, device)
                scores["two laps by spacing"] = joined.by_spacing(net, numbered, device)
                scores["plain"] = read_plainly(net, judges, device)
            if split_places:
                scores["split"] = splitjudge.told(net, split_places, device)
            if ask.keep or ask.back:
                scores["kept"] = given_back(net, both, judges, device)
            if ask.between_places:
                if net.turn is not None:
                    scores["facing"] = {scroll: faces.facing_right(laps_of(net, device), some) for scroll, some in kept_places.items()}
                scores["joins"] = {scroll: faces.right(numbers, both["between"], some) for scroll, some in kept_places.items()}
            if ask.onward:
                scores["onward"] = {scroll: onward.right(numbers, both["onward"], some) for scroll, some in kept_places.items()}
            if ask.page:
                scores["page"] = {scroll: drawing.right(numbers, both["drawn"], some) for scroll, some in kept_places.items()}
            line = dict(kind="look", places=ask.places, step=step, minutes=round(spent / 60, 1), **{k: round(v / seen[k], 4) for k, v in tally.items() if seen[k]}, scores=scores)
            named = f"weights-{step:06d}.pt"  # kept, look by look, to choose from
            replaced(ask.out / named, lambda p: torch.save({k: v.half() for k, v in average.items()}, p))
            if ask.upload:
                pool.submit(kept, ask.out, ask.upload, named)
            tell(line | dict(explained={k: explained(net, fill, judges, device, first) for k, first in dict(short=SHORT, long=LONG, **({"all": long} if long > LONG else {})).items()}, reach=reach(net), weights=True))
            both.load_state_dict(now)
            save()
            tally, seen = dict.fromkeys(tally, 0.0), dict.fromkeys(tally, 0)
            shelf.look()
            open_from = opened_at()
            if ask.guard and fallen():
                print(f"stopping: {ask.guard} is {ask.fall} under its first look at two looks running. Use the weights of an earlier look", flush=True)
                over = True
            if finished():
                print("stopping: no better over the last hour", flush=True)
                over = True
        if over:
            break
        if time.time() - saved > 300:
            saved = time.time()
            save()
        if device == "cuda" and step == begun_at:
            torch.cuda.reset_peak_memory_stats()
        step += 1
        for group in optimiser.param_groups:
            group["lr"] = group["times"] * ask.rate * min(1, step / 300) * (0.05 + 0.95 * (0.5 + 0.5 * math.cos(math.pi * done)))
        ask.gentle = min(1, step / 300)
        ask.open = 0.0 if open_from is None else ask.through * min(1, max(0, step - open_from) / 300)
        optimiser.zero_grad(set_to_none=True)
        for place in range(ask.batch):
            job, lesson = queue.pop(0), None
            queue.append(coming())
            try:
                lesson = job.result()
                loss, parts = asked(lesson, both, sharp, guide if (ask.always or (step + place) % 2 or not len(lesson.at) or hasattr(lesson, "better")) and not lesson.name.startswith(tuple(ask.unguided)) else None, ask, device, drawn, back)
                back(loss)
            except (RuntimeError, ValueError, IndexError, OSError) as wrong:  # a full card too: one crowded moment shouldn't end a night's training
                if device == "cuda":
                    torch.cuda.empty_cache()
                missed += 1
                print(f"left out {lesson.name if lesson else 'a file that would not open'}, {missed} so far: {str(wrong).splitlines()[0]}", flush=True)
                if missed > 50 and missed > 0.05 * step * ask.batch:
                    raise
                continue
            for k, v in parts.items():
                tally[k] += float(v)
                seen[k] += 1
        if math.isfinite(float(torch.nn.utils.clip_grad_norm_(learnt, 1.0))):
            optimiser.step()
        with torch.no_grad():
            torch._foreach_lerp_(list(average.values()), list(both.state_dict().values()), 1 - min(0.998, step / (step + 10)))
        if device == "cuda" and begun_at == step - 3:
            most, there = torch.cuda.max_memory_allocated() / 1e9, torch.cuda.get_device_properties(0).total_memory / 1e9
            print(f"at its most, three steps in, training took {most:.1f} GB of the card's {there:.1f}", flush=True)
            if most > there:
                sys.exit("stopping: that's more than the card holds, and it would crawl")
        if time.time() - told > 30 or step == begun_at + 1:
            told = time.time()
            memory = f", {torch.cuda.max_memory_allocated() / 1e9:.1f} GB of card" if device == "cuda" else ""
            print(f"step {step}, {spent / 60:.1f} of {limit / 60:.0f} minutes, {step / max(spent, 1) * 60:.0f} a minute, {done:.0%} through" + "".join(f", {k} {v / seen[k]:.3f}" for k, v in tally.items() if seen[k]) + memory, flush=True)
    pool.shutdown()
    print("finished", flush=True)


if __name__ == "__main__":
    main()
