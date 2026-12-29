"""The heads: what one small network reads out of the embeddings for two neighbouring patches. Nothing here looks at the scan.

For patches a and b, from both patches' 128 numbers and the step from one to the other:
    same face     both lie on the same papyrus-air face
    one turn      they face each other across clear air, one turn apart
    crack         there's air between them, but only a crack or split inside one sheet
    none of these nothing between them, or the labels wouldn't say
and, asked separately, same sheet: whether they're on the same turn at all.

Read by faces.py."""
import time
import numpy as np, torch, torch.nn as nn
F = nn.functional
PAIRS = 150_000  # kept of a box
SAYS = ("same face", "one turn", "crack", "none of these")

class Heads(nn.Module):
    """Both patches go through the same first layer, so either may come first."""
    def __init__(self, numbers=128, wide=96, deep=192):
        super().__init__()
        self.one = nn.Sequential(nn.LayerNorm(numbers), nn.Linear(numbers, wide), nn.SiLU())
        self.body = nn.Sequential(nn.Linear(4 * wide + 7, deep), nn.SiLU(), nn.Linear(deep, deep), nn.SiLU())
        self.air, self.sheet = nn.Linear(deep, len(SAYS)), nn.Linear(deep, 1)

    def forward(self, inner, outer, step):
        """inner, outer (n, 128): the patch nearer the scroll's middle first. step (n, 7) from steps(). Gives the four answers and same sheet, as logits."""
        a, b = self.one(inner), self.one(outer)
        x = self.body(torch.cat([a, b, (a - b).abs(), a * b, step], 1))
        return self.air(x), self.sheet(x)[:, 0]

def steps(xyz, normal, a, b):
    """The step between two patches, the way the scroll is turned taken out. Also which of them is further in."""
    na, nb = normal[a], normal[b]; mean = na + nb; mean = mean / np.maximum(np.linalg.norm(mean, axis=1, keepdims=True), 1e-6)
    gap = xyz[b] - xyz[a]; off = (gap * mean).sum(1); turn = off < 0
    sign = np.where(turn, -1, 1); gap = gap * sign[:, None]; off = abs(off); first, last = np.where(turn[:, None], nb, na), np.where(turn[:, None], na, nb)
    side = gap - off[:, None] * mean; up = abs(side[:, 2]); far = np.linalg.norm(side, axis=1)
    return np.c_[off / 10, (gap * first).sum(1) / 10, (gap * last).sum(1) / 10, up / 10, far / 10, np.log1p(np.linalg.norm(gap, axis=1)), (na * nb).sum(1)].astype("f4"), turn

def taught(d, v):
    """One box as pairs: which patches, the step, the answer and how much it counts."""
    e = d["edges"].astype("i8"); tie = d["tie"]; face = d["face"]
    assert len(v) == len(d["xyz"]) and len(tie) == len(e), "the box and its embeddings don't belong together"
    step, turn = steps(d["xyz"].astype("f8"), d["normal"].astype("f8"), e[:, 0], e[:, 1]); a, b = np.where(turn, e[:, 1], e[:, 0]), np.where(turn, e[:, 0], e[:, 1])
    fine = np.isfinite(v[:, 0]); ok = fine[a] & fine[b]
    lap = d["turn"] if "turn" in d else np.where(d["lap"] > -999, d["lap"].astype("f4"), np.nan); trust = d["trust"] if "trust" in d else np.ones(len(e), "f4")
    between = lap[b] - lap[a]; sure = np.isfinite(between) & ok; air = d["air"]; says = np.array([3, 0, 1, 2])[tie]
    # where the labels are silent though the turns are plain and there's air on the line, the turns say which it is
    more = np.where((tie == 0) & sure & (trust > .6), np.where((air >= 3) & (abs(between - 1) < .25), 1, np.where((air >= 1.5) & (abs(between) < .2), 2, 3)), 3); told = more < 3; says = np.where(told, more, says); bent = (says == 2) & (step[:, 0] * 10 < 5); says = np.where(bent, 3, says)  # along a sheet that bends, air on the line is no crack
    fa, fb = face[a], face[b]
    apart = ((fa >= 0) & (fb >= 0) & (fa != fb)).any(1)  # on faces, and not the same one: surely not the same face
    plain = (tie > 0) | apart | ((air < 1) & (step[:, 0] * 10 > 2.5))  # beside each other along a sheet with no face named: the labels don't say
    beside = (step[:, 0] < .25) & (step[:, 6] > .5)  # along a sheet, silence does teach: it's where a face stops
    few = np.flatnonzero(ok); few = few if len(few) <= PAIRS else np.sort(np.random.default_rng(0).choice(few, PAIRS, replace=False)); ok = few
    return dict(v=torch.from_numpy(np.nan_to_num(v).astype("f2")), a=a[ok], b=b[ok], step=step[ok], says=says[ok], weigh=np.where(bent, 0.0, np.where(plain | beside, 1.0, np.where(told, 0.5, 0.0)))[ok].astype("f4"), sheet=(abs(np.nan_to_num(between)) < 0.5)[ok].astype("f4"), sheet_weigh=(np.where(sure, trust, 0))[ok].astype("f4"), between=np.where(sure & (trust > .6), between, np.nan)[ok].astype("f4"))

def answers(net, v, xyz, normal, e, dev="cpu"):
    """The four chances and same sheet for every pair in e. Pairs with a patch the embeddings leave out can't tell."""
    e = e.astype("i8"); step, turn = steps(xyz.astype("f8"), normal.astype("f8"), e[:, 0], e[:, 1]); a, b = np.where(turn, e[:, 1], e[:, 0]), np.where(turn, e[:, 0], e[:, 1]); blind = ~(np.isfinite(v[a, 0]) & np.isfinite(v[b, 0])); V = torch.from_numpy(np.nan_to_num(v).astype("f4")).to(dev); P, S = [], []
    with torch.no_grad():
        for i in range(0, len(e), 65536): k = slice(i, i + 65536); say, sheet = net(V[a[k]], V[b[k]], torch.from_numpy(step[k]).to(dev)); P.append(say.softmax(1).cpu().numpy()); S.append(sheet.sigmoid().cpu().numpy())
    P, S = np.concatenate(P), np.concatenate(S); P[blind] = [0, 0, 0, 1]; S[blind] = .5; return P, S

def scored(net, boxes, dev):
    """On scrolls it never learned from. 'on the right turn' is the one to go by. 'agrees with a label' counts a label's silence as a no, so it reads low.
    found: how much of what the labels say it says at .5."""
    P, S, Y, H, W, T = [], [], [], [], [], []
    net.eval()
    with torch.no_grad():
        for d in boxes:
            for i in range(0, len(d["a"]), 65536):
                k = slice(i, i + 65536); say, sheet = net(d["v"][d["a"][k]].float().to(dev), d["v"][d["b"][k]].float().to(dev), torch.from_numpy(d["step"][k]).to(dev)); P.append(say.softmax(1).cpu().numpy()); S.append(sheet.sigmoid().cpu().numpy()); T.append(d["between"][k]); Y.append(d["says"][k]); H.append(d["sheet"][k]); W.append(d["sheet_weigh"][k])
    net.train(); P, S, Y, H, W, T = map(np.concatenate, (P, S, Y, H, W, T)); out = {}
    share = lambda hit, of: round(float(hit[of].mean()), 3) if of.sum() > 20 else None
    for j, name in enumerate(SAYS): out[name] = dict(pairs=int((Y == j).sum()), agrees_with_a_label_at_half=share(Y == j, P[:, j] > .5), agrees_with_a_label_at_ninety=share(Y == j, P[:, j] > .9), found=share(P[:, j] > .5, Y == j))
    for j, laps in ((0, 0), (1, 1), (2, 0)):  # and by the turns alone, where they're plain, whether or not the labels spoke
        for at in (.5, .9): m = np.isfinite(T) & (P[:, j] > at); out[SAYS[j]][f"on the right turn at {at}"] = [share(abs(T - laps) < .5, m), int(m.sum())]
    known = Y < 3; q = P[:, :3] / np.maximum(P[:, :3].sum(1, keepdims=True), 1e-6); out["which of the three, where the labels say"] = share(q.argmax(1) == Y, known); m = W > .5; out["same sheet"] = dict(pairs=int(m.sum()), right=share((S > .5) == (H > .5), m), right_at_ninety=share(H > .5, m & (S > .9)), not_at_ninety=share(H < .5, m & (S < .1)))
    return out

def learnt(boxes, rounds, dev, say, batch=8192):
    """The heads, taught on these boxes. Everything stays on the card if it fits there."""
    names = ("says", "weigh", "sheet", "sheet_weigh"); pairs = [len(d["a"]) for d in boxes]; total = int(rounds * sum(pairs) / batch); torch.manual_seed(0)
    size = sum(d["v"].nbytes + d["step"].nbytes + sum(d[n].nbytes for n in names) + 16 * len(d["a"]) for d in boxes); at = dev if dev == "cuda" and size * 1.3 < torch.cuda.mem_get_info()[0] - 2e9 else "cpu"
    first = np.cumsum([0] + [len(d["v"]) for d in boxes]); start = torch.tensor(np.cumsum([0] + pairs)[:-1], device=at); many = torch.tensor(pairs, device=at)
    V = torch.empty((int(first[-1]), boxes[0]["v"].shape[1]), dtype=torch.float16, device=at)
    for d, i in zip(boxes, first): V[i:i + len(d["v"])] = d["v"].to(at)
    A, B = (torch.from_numpy(np.concatenate([d[q] + i for d, i in zip(boxes, first)])).to(at) for q in "ab"); S, Y, W, H, HW = (torch.from_numpy(np.concatenate([d[n] for d in boxes])).to(at) for n in ("step", *names))
    net = Heads().to(dev); say(f"{sum(pairs):,} pairs, {size / 1e9:.1f} GB on the {at}, {total} steps"); opt = torch.optim.AdamW(net.parameters(), 2e-3, weight_decay=.02); chance = many.float().sqrt(); told = began = time.time(); seen = torch.zeros((), device=dev)
    for step in range(total):
        for g in opt.param_groups: g["lr"] = 2e-3 * min(1, (step + 1) / 100) * .5 * (1 + np.cos(np.pi * step / total))
        box = torch.multinomial(chance, 8, replacement=True).repeat_interleave(batch // 8); k = start[box] + (torch.rand(len(box), device=at, dtype=torch.float64) * many[box]).long()
        a, b, s, y, w, h, hw = (x.to(dev) for x in (V[A[k]].float(), V[B[k]].float(), S[k], Y[k], W[k], H[k], HW[k])); tell, sheet = net(a, b, s)
        loss = (F.cross_entropy(tell, y, reduction="none") * w).sum() / w.sum().clamp(min=1) + .5 * (F.binary_cross_entropy_with_logits(sheet, h, reduction="none") * hw).sum() / hw.sum().clamp(min=1); opt.zero_grad(); loss.backward(); opt.step(); seen = seen * .99 + loss.detach() * .01
        if time.time() - told > 15: told = time.time(); say(f"step {step} of {total}, about {(told - began) / (step + 1) * (total - step) / 60:.1f} min left of the learning, loss {float(seen):.3f}")
    return net.eval()
