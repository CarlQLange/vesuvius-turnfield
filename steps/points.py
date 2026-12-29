"""A small network that gives every point of papyrus 128 numbers, and learns for itself how far to look at each point.

The first 32 say which sheet a point is on. The rest are free to keep whatever else helps to carry the scan on: they are taught
by filling in hidden pieces of it, so nothing teaches them to forget what changes along a sheet.
The first 64 are taught to do without the rest, so 64 or 128 is a choice for whoever reads them, not another training."""

import sys
from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).parent / "parts"))
from turnfield.net import Attend, across_sheets, add_up, edges_of, lap_steps, profile

SHEET, SHORT, LONG = 32, 64, 128  # sheet numbers, the short version, the whole of it
LEVELS = ("fine", "middle", "coarse")
WIDTHS, WIDE = (24, 64, 128), (36, 96, 160)  # channels at each layer; the wide network has 64 more numbers, the first 128 as they were
MIDDLE = 0.15  # of a turn past the inner face, about the middle of a sheet: how far on in its lap a place is, is taken from here
MORE = 64  # those are taught by filling in hidden scan and nothing else, so what grows in them is up to them
ALIKE = 3, 8, 16  # channels levelled together at each layer, the same however wide it is, so that a network can grow and still answer as it did


def level(c, alike):
    return nn.GroupNorm(c // alike, c)


def shrunk(x, k):
    """Each k cells made one, the last ones too where the side isn't a whole number of k."""
    return F.avg_pool3d(x, k, ceil_mode=True, count_include_pad=False)


def far_line(scan, across):
    """The scan along the line across the sheet again, three times as far, 48 voxels each way, and coarser: a look every 4 voxels at a scan smoothed over 4.
    Where the sheets lie 25 voxels apart or more, the fine line spans barely one turn. This one spans three."""
    size = torch.tensor(scan.shape[2:], device=scan.device).float()
    places = [torch.arange(n, device=scan.device).float() * 2 + 0.5 for n in across.shape[2:]]
    base = torch.stack(torch.meshgrid(*places, indexing="ij"), 0)[None]
    soft = F.avg_pool3d(scan.float(), 4, 2, 1, count_include_pad=False)
    at = lambda t: ((base + t * across + 0.5) * 2 / size[None, :, None, None, None] - 1).permute(0, 2, 3, 4, 1).flip(-1)
    return torch.cat([F.grid_sample(soft, at(t), align_corners=False, padding_mode="border") for t in range(-48, 49, 4)], 1)


def grown(x, k, like, mode="nearest"):
    """Back to the size of `like`, every cell over the k it was made from."""
    z, y, x_ = like.shape[2:]
    smooth = dict(align_corners=False) if mode == "trilinear" else {}
    return F.interpolate(x, scale_factor=k, mode=mode, **smooth)[:, :, :z, :y, :x_]


class Reach(nn.Module):
    """One filter read on the picture as it is and on ones shrunk 2 and 4 times, blended point by point: how far to look is learned.
    The shrunk ones cost an eighth and a sixty-fourth as much, and whole filters are what graphics cards are quick at."""

    def __init__(self, c, alike, shrink=(1, 2, 4)):
        super().__init__()
        self.shrink, self.share = shrink, None
        self.norm = level(c, alike)
        self.near = nn.Conv3d(c, c, 3, padding=1)
        self.choose = nn.Conv3d(c, len(shrink), 1)
        self.mix = nn.Conv3d(c, c, 1)
        nn.init.zeros_(self.choose.weight)
        nn.init.zeros_(self.choose.bias)

    def forward(self, x):
        y = self.norm(x)
        share = self.choose(y).softmax(1)
        self.share = share.detach()
        seen = share[:, :1] * self.near(y)
        for i, k in enumerate(self.shrink[1:], 1):
            seen = seen + share[:, i : i + 1] * grown(self.near(shrunk(y, k)), k, x)
        return x + self.mix(F.silu(seen))


class Plain(nn.Module):
    def __init__(self, c, alike):
        super().__init__()
        self.norm, self.near, self.mix = level(c, alike), nn.Conv3d(c, c, 3, padding=1), nn.Conv3d(c, c, 1)

    def forward(self, x):
        return x + self.mix(F.silu(self.near(self.norm(x))))


class Look(nn.Module):
    """Each point picks its own places to look, no more than `far` cells off along each axis, and blends what it finds there."""

    def __init__(self, c, alike, places=8, far=6.0):
        super().__init__()
        self.places, self.far, self.gone = places, far, None
        self.norm = level(c, alike)
        self.where = nn.Conv3d(c, 3 * places, 3, padding=1)
        self.weigh = nn.Conv3d(c, places, 1)
        self.out = nn.Conv3d(c, c, 1)
        nn.init.normal_(self.where.weight, std=1e-3)
        nn.init.zeros_(self.weigh.weight)
        corners = torch.tensor([[x, y, z] for x in (-1.0, 1) for y in (-1.0, 1) for z in (-1.0, 1)])
        with torch.no_grad():
            self.where.bias.copy_((corners.repeat(places // 8 + 1, 1)[:places] * 0.3).flatten())

    def forward(self, x):
        b, c, *n = x.shape
        y = self.norm(x)
        w = self.weigh(y).softmax(1)
        with torch.autocast(x.device.type, enabled=False):
            go = torch.tanh(self.where.float()(y.float())).view(b, self.places, 3, *n) * self.far
            self.gone = go.detach()
            lines = [torch.arange(k, device=x.device).float() for k in n]
            base = torch.stack(torch.meshgrid(*lines, indexing="ij")[::-1], -1)
            size = torch.tensor(n[::-1], device=x.device).float()
            at = (base + go.permute(0, 1, 3, 4, 5, 2) + 0.5) * 2 / size - 1  # b, places, z, y, x, 3
            found = F.grid_sample(y.float(), at.flatten(1, 2), align_corners=False, padding_mode="border")
        return x + self.out((found.view(b, c, self.places, *n) * w[:, None]).sum(2))


class Follow(nn.Module):
    """Each point picks six places to look, that begin straight across its sheet and along it, and bend from there as it learns: so along a curved or
    creased sheet it looks at its own papyrus and not at what lies beside. In few channels, as sampling is what costs. Changes nothing until taught."""

    def __init__(self, c, alike, slim=4, away=(2.0, 4.0), far=4.0):
        super().__init__()
        self.away, self.far, self.gone, few = away, far, None, max(c // slim, 8)
        self.norm, self.few = level(c, alike), nn.Conv3d(c, few, 1)
        self.where = nn.Conv3d(few, 18, 3, padding=1)
        self.out = nn.Conv3d(7 * few, c, 1)
        nn.init.normal_(self.where.weight, std=1e-3)
        nn.init.zeros_(self.where.bias)
        nn.init.zeros_(self.out.weight)
        nn.init.zeros_(self.out.bias)

    def forward(self, x, across):
        """across: which way the sheet faces at each point of x, z, y, x."""
        b, _, *n = x.shape
        y = self.few(F.silu(self.norm(x)))
        with torch.autocast(x.device.type, enabled=False):
            face = F.normalize(across.float(), dim=1)
            up = torch.zeros_like(face)
            up[:, 0] = 1
            up = F.normalize(up - (up * face).sum(1, keepdim=True) * face + 1e-4, dim=1)
            side = torch.linalg.cross(face, up, dim=1)
            near, along = self.away
            begin = torch.stack([near * face, -near * face, along * up, -along * up, along * side, -along * side], 1)
            go = begin + torch.tanh(self.where.float()(y.float())).view(b, 6, 3, *n) * self.far
            self.gone = go.detach()
            base = torch.stack(torch.meshgrid(*(torch.arange(k, device=x.device).float() for k in n), indexing="ij"), 0)
            size = torch.tensor(n, device=x.device).float()[:, None, None, None]
            at = ((base + go + 0.5) * 2 / size - 1).permute(0, 1, 3, 4, 5, 2).flip(-1)
            found = F.grid_sample(y.float(), at.flatten(1, 2), align_corners=False, padding_mode="border").view(b, -1, 6, *n)
        return x + self.out(torch.cat([y, found.flatten(1, 2).to(y.dtype)], 1))


class Points(nn.Module):
    """scan (b, 1, z, y, x) about zero mean and ramp, how far outward, as turnfield takes them. Gives (b, 128) at half the resolution.
    Only the way outward is taken from the ramp, so nothing here knows where in its block a point lies.
    Three layers, of 2, 4 and 8 voxels a cell. places: the layers at which each point also picks its own places to look.
    turns: also count sheets, as turnfield does. Far corners of the block compare notes first, so a count can go round a fused place, and
    self.turn is then the turn each point is on, up to a constant for the block (b, z, y, x).
    facing: also given the direction across the sheet at each point, and how plain it is, read from the scan.
    line: also given the scan along that direction, 16 voxels each way, as turnfield is: how thick the sheet is and where the air lies.
    stored: the count is read from the 128 numbers themselves, and not from the layer before them, so whoever keeps the numbers can count from them.
    direct: the line across the sheet also goes straight to the 128 numbers, beside the layer before them, and where in its lap each point lies is read
    from the numbers by a part of its own. Otherwise most of what the line says about that is lost on the way.
    spacing: how far apart the sheets lie at each point is read from the 128 numbers by a part of its own, and the pace of the count is one turn for
    each spacing. self.rate is then one over it.
    own: the numbers past the first 128 also have a small way of their own from the scan, as otherwise they're drawn from the same layer as the first 128
    and hold little that those don't. Whoever doesn't need them can leave it out: net.own = None. The first 128 and the count never see it.
    follow: the layers at which each point also looks along its own sheet (Follow).
    doubt: how unsure the count is at each point is read from the 128 numbers by a part of its own. self.doubt is then what it's likely to be off by, in turns
    for each voxel gone straight across the sheets: joined.doubted adds it up between two places.
    far: also given a longer, coarser line across the sheet (far_line), at the start and on its way to the 128 numbers.
    long: how many numbers. The count, and all that a solver reads, is in the first 128 however many there are."""

    def __init__(self, widths=WIDTHS, depth=(1, 2, 3), places=("coarse",), turns=False, facing=False, line=False, stored=False, long=LONG, direct=False, spacing=False, far=False, own=False, follow=(), doubt=False):
        super().__init__()
        fine, middle, coarse = widths
        self.facing, self.stored = facing, stored
        self.stem = nn.Conv3d(8 + 3 + 4 * facing, fine, 3, padding=1)
        if line:
            self.see = nn.Sequential(nn.Conv3d(33, 32, 1), nn.SiLU(), nn.Conv3d(32, 32, 1), nn.SiLU(), nn.Conv3d(32, fine, 1))
            nn.init.zeros_(self.see[-1].weight)
            nn.init.zeros_(self.see[-1].bias)
        blocks = (Plain, Reach, Reach)
        self.down = nn.ModuleList(nn.Sequential(*(block(c, a) for _ in range(d))) for block, c, a, d in zip(blocks, widths, ALIKE, depth))
        self.join = nn.ModuleList(nn.Conv3d(a, b, 2, stride=2) for a, b in zip(widths, widths[1:]))
        self.look = nn.ModuleDict({name: Look(c, a) for name, c, a in zip(LEVELS, widths, ALIKE) if name in places})
        self.follow = nn.ModuleDict({name: Follow(c, a) for name, c, a in zip(LEVELS, widths, ALIKE) if name in follow})
        self.lift = nn.Conv3d(coarse, middle, 1)
        self.gather = nn.Sequential(level(middle, ALIKE[1]), nn.SiLU(), nn.Conv3d(middle, middle, 3, padding=1))
        self.last = nn.Sequential(level(fine + middle, sum(ALIKE[:2])), nn.SiLU(), nn.Conv3d(fine + middle, long, 1))
        self.turn = self.lap = self.rate = None
        if turns:
            self.notes = nn.Sequential(Attend(WIDTHS[2], 4), Attend(WIDTHS[2], 4))
            self.said = nn.Conv3d(WIDTHS[2], coarse, 1)
            first = [nn.Conv3d(LONG, 32, 1)] if stored else [nn.GroupNorm(8, fine + middle), nn.SiLU(), nn.Conv3d(fine + middle, 32, 1)]
            self.count = nn.Sequential(*first, nn.SiLU(), nn.Conv3d(32, 32, 3, padding=1), nn.SiLU(), nn.Conv3d(32, 7, 1))
            self.pace = nn.Parameter(torch.tensor(5.5))
            nn.init.zeros_(self.said.weight)
            nn.init.zeros_(self.count[-1].weight)
        if direct:
            self.late = nn.Sequential(nn.Conv3d(33 + 3 + fine + middle, 128, 1), nn.SiLU(), nn.Conv3d(128, 128, 1), nn.SiLU(), nn.Conv3d(128, LONG, 1))
            self.place = nn.Sequential(nn.Conv3d(LONG, 64, 1), nn.SiLU(), nn.Conv3d(64, 64, 1), nn.SiLU(), nn.Conv3d(64, 2, 1))
            for new in (self.late[-1], self.place[-1]):  # nothing changes until they've learned something
                nn.init.zeros_(new.weight)
                nn.init.zeros_(new.bias)

        if far:
            self.far = nn.Sequential(nn.Conv3d(25, 32, 1), nn.SiLU(), nn.Conv3d(32, fine, 1))
            self.farther = nn.Conv3d(25, 128, 1)
            for new in (self.far[-1], self.farther):
                nn.init.zeros_(new.weight)
                nn.init.zeros_(new.bias)
        if own:
            self.own = nn.Sequential(nn.Conv3d(8 + 33 + 3 + fine + middle, 32, 1), *(Plain(32, 8) for _ in range(3)), nn.SiLU(), nn.Conv3d(32, long - LONG, 1))
            nn.init.zeros_(self.own[-1].weight)
            nn.init.zeros_(self.own[-1].bias)
        if doubt:
            self.unsure = nn.Sequential(nn.Conv3d(LONG, 64, 1), nn.SiLU(), nn.Conv3d(64, 1, 1))
            nn.init.zeros_(self.unsure[-1].weight)
            nn.init.constant_(self.unsure[-1].bias, -4.0)  # about a third of a turn off after a lap of 18 voxels
        if spacing:
            self.spacing = nn.Sequential(nn.Conv3d(LONG, 64, 1), nn.SiLU(), nn.Conv3d(64, 64, 1), nn.SiLU(), nn.Conv3d(64, 1, 1))
            nn.init.zeros_(self.spacing[-1].weight)
            nn.init.zeros_(self.spacing[-1].bias)

    def counted(self, x, across, outward):
        """The turn, from how far on it is in its lap at each point where that's plain, and how fast turns go by where it isn't.
        Turns go by across the sheet as it lies at each point, read from the scan, and not along one way for the whole block."""
        out = self.count(x).float()
        lap = out[:, 4:6] + (self.place(x).float() if hasattr(self, "place") else 0)
        apart = self.spacing(x).float() if hasattr(self, "spacing") else 0  # the wider apart the sheets, the slower the pace
        with torch.autocast(x.device.type, enabled=False):
            way = across * outward.norm(dim=1)[:, None, None, None, None] / 40  # a cell is two voxels, and turns are paced by 80
            self.lap = lap = lap / (1 + (lap**2).sum(1, keepdim=True)).sqrt()
            faster = torch.exp((out[:, 3:4] - apart).clamp(-3, 3))
            self.rate = self.pace * way.norm(dim=1, keepdim=True) * faster / 2  # turns a voxel, straight across the sheets
            guess = edges_of(self.pace * way * faster + 0.1 * out[:, :3])
            return add_up([trust * seen + (1 - trust) * g for seen, trust, g in zip(*lap_steps(lap), guess)]) + out[:, 6]

    def beside(self):
        """The numbers past the first 128, for the block last read. What teaches them stops here: it reaches their own way and never the body."""
        seen, field = self.before
        return field[:, LONG:] + self.own(seen)

    def forward(self, scan, ramp, count=True):
        b, _, *n = scan.shape
        cells = scan.view(b, n[0] // 2, 2, n[1] // 2, 2, n[2] // 2, 2).permute(0, 2, 4, 6, 1, 3, 5).flatten(1, 3)
        r = ramp[:, 0].float()
        outward = 80 * torch.stack([r[:, 1, 0, 0] - r[:, 0, 0, 0], r[:, 0, 1, 0] - r[:, 0, 0, 0], r[:, 0, 0, 1] - r[:, 0, 0, 0]], 1)
        way = outward[:, :, None, None, None]
        given = [cells, way.expand(-1, -1, *cells.shape[2:])]
        if self.facing or hasattr(self, "notes") or hasattr(self, "see"):
            with torch.autocast(scan.device.type, enabled=False):
                across, plain = across_sheets(scan, way)
            self.across = across  # the direction across the sheet at each point: it's kept beside the numbers, as the count needs it too
            given += [across, plain] if self.facing else []
        x, kept = self.stem(torch.cat([g.to(cells.dtype) for g in given], 1)), []
        if hasattr(self, "see"):
            with torch.autocast(scan.device.type, enabled=False):
                line = self.line = profile(scan, across)
            x = x + self.see(line.to(cells.dtype))
        if hasattr(self, "far"):
            with torch.autocast(scan.device.type, enabled=False):
                longer = far_line(scan, across)
            x = x + self.far(longer.to(cells.dtype))
        for i, down in enumerate(self.down):
            x = down(x if i == 0 else self.join[i - 1](x))
            x = self.look[LEVELS[i]](x) if LEVELS[i] in self.look else x
            x = self.follow[LEVELS[i]](x, shrunk(across, 2**i)) if LEVELS[i] in self.follow else x
            kept.append(x)
        fine, middle, coarse = kept
        if hasattr(self, "notes"):
            told = self.said(self.notes(shrunk(coarse[:, : WIDTHS[2]], 2)))
            coarse = coarse + grown(told, 2, coarse, "trilinear")
        middle = self.gather(middle + F.interpolate(self.lift(coarse), scale_factor=2, mode="trilinear", align_corners=False))
        middle = F.interpolate(middle, scale_factor=2, mode="trilinear", align_corners=False)
        f, m, _ = WIDTHS
        x = torch.cat([fine[:, :f], middle[:, :m], fine[:, f:], middle[:, m:]], 1)
        field = self.last(x)
        if hasattr(self, "late"):
            more = self.late[0](torch.cat([line.to(x.dtype), across.to(x.dtype), x], 1))
            more = self.late[1:](more + self.farther(longer.to(x.dtype)) if hasattr(self, "far") else more)
            field = torch.cat([field[:, :LONG] + more, field[:, LONG:]], 1)
        if getattr(self, "own", None) is not None:
            self.before = torch.cat([cells, line.to(x.dtype), across.to(x.dtype), x], 1).detach(), field.detach()
            field = torch.cat([field[:, :LONG], self.beside()], 1)
        if hasattr(self, "notes") and count:
            self.turn = self.counted(field[:, :LONG] if self.stored else x, across, outward)
        if hasattr(self, "unsure") and count:
            self.doubt = F.softplus(self.unsure(field[:, :LONG]).float())
        return field.float()


def fitting(state, follow=None):
    """The network these weights belong to, filled with them, whichever parts it was made with. Takes a weights.pt as it was loaded.
    follow: the layers at which to look along the sheet, where they shouldn't be the ones it was made with (for timing)."""
    state = {k.removeprefix("net."): v.float() for k, v in state.items() if not k.startswith(("fill.", "around.", "facts.", "air.", "between.", "line.", "onward.", "drawn."))}
    if "numbers.0.2.weight" in state:
        from slim import refitted

        return refitted(state)
    places = {k.split(".")[1] for k in state if k.startswith("look.")}
    widths = state["stem.weight"].shape[0], *(state[f"join.{i}.weight"].shape[0] for i in (0, 1))
    net = Points(widths, long=state["last.2.weight"].shape[0], places=places, turns="pace" in state, facing=state["stem.weight"].shape[1] > 11, line="see.0.weight" in state, direct="late.0.weight" in state, spacing="spacing.0.weight" in state, doubt="unsure.0.weight" in state, far="far.0.weight" in state, own="own.0.weight" in state, follow={k.split(".")[1] for k in state if k.startswith("follow.")} if follow is None else follow, stored="count.4.weight" in state and "count.6.weight" not in state)
    net.load_state_dict(state, strict=follow is None)
    return net


@torch.no_grad()
def restored(net, blocks, many=20000):
    """The same network with its count read from the 128 numbers. The new first layer is the one that best gives back, from the numbers, what the old one
    made of the layer before them, on these blocks: (scan, ramp) of one block each."""
    held, device = {}, next(net.parameters()).device
    hooks = [net.last.register_forward_hook(lambda m, i, o: held.update(numbers=o)), net.count[2].register_forward_hook(lambda m, i, o: held.update(wanted=o))]
    A, B = torch.zeros(LONG + 1, LONG + 1, dtype=torch.float64), torch.zeros(LONG + 1, 32, dtype=torch.float64)
    for scan, ramp in blocks:
        net(scan.to(device), ramp.to(device))
        x, y = (held[k].float().movedim(1, -1).flatten(0, -2) for k in ("numbers", "wanted"))
        some = torch.randint(len(x), (many,), device=x.device)
        x, y = F.pad(x[some], (0, 1), value=1.0).double().cpu(), y[some].double().cpu()
        A, B = A + x.T @ x, B + x.T @ y
    for hook in hooks:
        hook.remove()
    fit = torch.linalg.solve(A + 1e-6 * A.diagonal().mean() * torch.eye(LONG + 1, dtype=torch.float64), B).float()
    state = {k: v for k, v in net.state_dict().items() if not k.startswith("count.")}
    state |= {f"count.{n - 2}.{part}": net.count[n].state_dict()[part] for n in (4, 6) for part in ("weight", "bias")}
    state |= {"count.0.weight": fit[:LONG].T[:, :, None, None, None].contiguous(), "count.0.bias": fit[LONG]}
    return fitting(state).to(device)


def warmed(net, guide, blocks, rounds=1500, many=4000, batch=4096):
    """The same network with its direct route started off: the new parts alone learn turnfield's map of where in its lap each point lies, one point at a
    time from what the rest of the network already makes of these blocks, (scan, ramp) of one block each. That's minutes of work for what takes the whole
    network hours. They're held to numbers the count reads as before. The rounds stop where a tenth of the blocks, kept back, do best."""
    held, device, rows, net = {}, next(net.parameters()).device, [], net.eval()
    hook = net.last.register_forward_hook(lambda m, i, o: held.update(before=i[0], numbers=o[:, :LONG]))
    for scan, ramp in blocks:
        with torch.no_grad(), torch.autocast(device.type, torch.bfloat16, enabled=device.type == "cuda"):
            net(scan.to(device), ramp.to(device))
            guide(scan.to(device), ramp.to(device))
        some = torch.randint(held["numbers"][0, 0].numel(), (many,), device=device)
        rows.append(torch.cat([x[0].flatten(1)[:, some].T.float() for x in (net.line, net.across, held["before"], held["numbers"], guide.lap)], 1))
    hook.remove()
    cut = max(len(rows) // 10, 1)
    rest, mine = torch.cat(rows[:cut]), torch.cat(rows[cut:])
    first, new = net.count[0], [*net.late.parameters(), *net.place.parameters()]
    optimiser = torch.optim.AdamW(new, 1e-3, weight_decay=0.05)

    def wrong(x):
        cells = x[:, :, None, None, None]
        more = net.late(cells[:, : -LONG - 2])
        lap = net.count(cells[:, -LONG - 2 : -2].expand(-1, -1, 3, 3, 3))[:, 4:6, 1:2, 1:2, 1:2] + net.place(cells[:, -LONG - 2 : -2] + more)
        lap = (lap / (1 + (lap**2).sum(1, keepdim=True)).sqrt())[:, :, 0, 0, 0]
        read, usual = F.conv3d(more, first.weight), F.conv3d(cells[:, -LONG - 2 : -2], first.weight, first.bias)
        return ((lap - x[:, -2:]) ** 2).sum(1).mean(), (read**2).mean() / usual.var().detach() + 0.01 * (more**2).mean()

    best, kept, start = float("inf"), None, None
    for k in range(rounds + 1):
        if k % 50 == 0:
            with torch.no_grad():
                now = float(wrong(rest)[0])
            start = now if start is None else start
            if now < best:
                best, kept = now, [p.detach().clone() for p in new]
        off, moved = wrong(mine[torch.randint(len(mine), (batch,), device=device)])
        optimiser.zero_grad()
        (off + 0.3 * moved).backward()
        optimiser.step()
    with torch.no_grad():
        for p, v in zip(new, kept):
            p.copy_(v)
    net.zero_grad(set_to_none=True)
    print(f"the new parts were started off on {len(blocks)} blocks: off turnfield's map by {start:.3f} before and {best:.3f} after, where an empty map is off by {float((rest[:, -2:] ** 2).sum(1).mean()):.3f}", flush=True)
    return net


def grown_from(old, new):
    """The weights of a bigger network, new as it was made, with an older one's inside it: whatever is new begins without a say in what was there."""
    out = {}
    for k, v in new.items():
        if k not in old:
            continue
        o, v = old[k], v.clone()
        if o.shape != v.shape:
            if v.dim() > 1:
                v[: len(o)] = 0
            v[tuple(slice(n) for n in o.shape)] = o.to(v)
        else:
            v = o
        out[k] = v
    return out | {k: v for k, v in old.items() if k not in new}


@torch.no_grad()
def record(net, scan, ramp):
    """All that is kept of a block, at every second voxel: the learned numbers (b, 128 or 192, z, y, x), then the direction across the sheet (z, y, x), then
    the eight voxels of scan each point stands for, just as the network was given them, so nothing in the scan is lost to whoever reads this later."""
    b, _, z, y, x = scan.shape
    cells = scan.view(b, z // 2, 2, y // 2, 2, x // 2, 2).permute(0, 2, 4, 6, 1, 3, 5).flatten(1, 3)
    field = net(scan, ramp)
    return torch.cat([field, net.across.float(), cells.float()], 1)


def on_from_middle(c, s):
    """How far on in its lap a place is, in turns from the middle of a sheet: from -.5 to .5, so a lap ends in the gap and not inside a thick sheet."""
    on = torch.atan2(s, c) / (2 * torch.pi) - MIDDLE
    return on - on.round()


@torch.no_grad()
def lapped(net):
    """What the count says at every point of the block just read, (b, 5, z, y, x) at half the resolution. The turn, up to a constant for the block; the cosine
    and sine of where in its lap the point lies, shorter the less sure; turns a voxel, straight across the sheets; and the sheet: the turn with the place in
    the lap, from the middle of a sheet, taken off, so its difference between two points of a block, rounded, is the laps between them. Average the cosine and sine over a patch,
    and take their angle after: an average of `sheet` over places on either side of a lap's end means nothing."""
    turn, (c, s) = net.turn.float(), net.lap.float().unbind(1)
    return torch.stack([turn, c, s, net.rate[:, 0].float(), turn - on_from_middle(c, s)], 1)


class Fill(nn.Module):
    """Used only in training: from a point's numbers, or the first so many of them, the eight voxels of scan it stands for."""

    def __init__(self, long=LONG):
        super().__init__()
        self.net = nn.Sequential(nn.Conv3d(long, 64, 1), nn.SiLU(), nn.Conv3d(64, 8, 1))

    def forward(self, field, first=None, held=SHEET):
        """held: how many of the first numbers are read but not taught by this."""
        first = first or field.shape[1]
        said = self.net(torch.cat([field[:, :held].detach(), field[:, held:first], torch.zeros_like(field[:, first:])], 1))
        b, _, z, y, x = said.shape
        return said.view(b, 2, 2, 2, z, y, x).permute(0, 4, 1, 5, 2, 6, 3).reshape(b, 1, 2 * z, 2 * y, 2 * x)


class Line(nn.Module):
    """Used only in training: from a point's numbers, the scan along the line straight across the sheet, 16 voxels each way, and how much the sheet bends."""

    def __init__(self):
        super().__init__()
        self.net = nn.Sequential(nn.Conv3d(LONG, 64, 1), nn.SiLU(), nn.Conv3d(64, 34, 1))

    def forward(self, field):
        said = self.net(field[:, :LONG]).float()
        return said[:, :33], said[:, 33:]


class Around(nn.Module):
    """Used only in training: from a point's numbers, how much papyrus there is 16 and 32 voxels off, up, down and to each side.
    Without this a point's numbers mostly keep its own spot, and little of its neighbours."""

    FAR = (8, 16)  # in cells of two voxels

    def __init__(self, long=LONG):
        super().__init__()
        self.net = nn.Conv3d(long, 6 * len(self.FAR), 1)

    def forward(self, field, scan, first=None):
        first = first or field.shape[1]
        said = self.net(torch.cat([field[:, :first], torch.zeros_like(field[:, first:])], 1)).float()
        soft = F.avg_pool3d(F.avg_pool3d(scan.float().clamp(-3, 4), 2), 5, 1, 2, count_include_pad=False)
        on, wrong, k = F.avg_pool3d(scan.float(), 2) > -1, [], 0
        for far in self.FAR:
            for axis in (2, 3, 4):
                n = soft.shape[axis] - far
                for here, there in ((0, far), (far, 0)):
                    gap = said[:, k : k + 1].narrow(axis, here, n) - soft.narrow(axis, there, n)
                    wrong.append((gap**2)[on.narrow(axis, here, n)].mean())
                    k += 1
        return sum(wrong) / len(wrong)


class Air(nn.Module):
    """Used only in training: from a point's numbers, how far off the air lies on each side of its sheet, straight across it, and how wide that air is:
    of any air, cracks inside the sheet included, and then of clear air alone."""

    def __init__(self):
        super().__init__()
        self.net = nn.Conv3d(LONG, 8, 1)

    def forward(self, field):
        return self.net(field[:, :LONG]).float()


class Facts(nn.Module):
    """Used only in training: from a point's numbers, how far off the next sheet lies, how thick its own is and how far it leans.
    more: also how far off the next sheet inward lies, and which way the fibres run (fibres.py says how that's written)."""

    SIZES = (16, 8, 0.3, 0.3, 0.3)  # what counts as one, in voxels for the first two
    MORE = (16,) + (0.25,) * 6

    def __init__(self, more=False, long=LONG):
        super().__init__()
        self.sizes = self.SIZES + self.MORE * more
        self.net = nn.Conv3d(long, len(self.sizes), 1)

    def forward(self, field, first=None):
        first = first or field.shape[1]
        return self.net(torch.cat([field[:, :first], torch.zeros_like(field[:, first:])], 1)).float()

    @classmethod
    def fitting(cls, state):
        """The one trained along with these weights, or None if there wasn't one."""
        mine = {k.removeprefix("facts."): v.float() for k, v in state.items() if k.startswith("facts.")}
        if not mine:
            return None
        head = cls(more=len(mine["net.bias"]) > len(cls.SIZES), long=mine["net.weight"].shape[1])
        head.load_state_dict(mine)
        return head

    def measured(self, field):
        """(b, 5, z, y, x): voxels to the next sheet out, voxels of thickness, and the lean off the block's way outward as x, y, z.
        With more, 7 further ones: voxels to the next sheet in, and the fibres as xx yy zz xy xz yz."""
        return self(field) * torch.tensor(self.sizes, device=field.device)[:, None, None, None]
