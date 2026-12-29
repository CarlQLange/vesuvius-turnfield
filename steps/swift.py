"""The embedding network read quicker, for reading only: the same weights and the same sums, with less moved about in the card's memory.

    net = swift.Swift(points.fitting(torch.load(WEIGHTS)).cuda().eval())
    net(scan, ramp)              as Points takes them. No autocast round it.
    net.turn, net.lap            (b, z, y, x) and (b, 2, z, y, x), as Points leaves them
    net.numbers(k, where)        the numbers of window k at some places only: where (n, places, 3), as grid_sample takes it; gives (n, long), the mean over each patch's places

Points makes its numbers at every cell of a window, which is most of what the card has to write, though only those on patches are kept.
Here they are made at the patches. The count is read from the 128 numbers by a straight sum, so that sum is folded into the one that makes them."""
import torch
import torch.nn.functional as F

import points
import quick
from points import LEVELS, LONG, WIDTHS, grown
from turnfield.net import add_up, edges_of, lap_steps


def shrunk(x, k):
    return points.shrunk(x if x.is_cuda else x.float(), k).to(x.dtype)  # a processor can't do this at half precision


KNOWN = {"stem", "see", "down", "join", "look", "lift", "gather", "last", "notes", "said", "count", "late", "place", "spacing", "far", "farther", "follow", "own"}  # the parts of Points that are done here
LEFT = {"unsure"}  # and those that change none of the answers given here: the count's own stated doubt


def folded(first, *then):
    """Two straight sums of channels, one after the other, as one. Several second ones side by side are done together. All but the second ones' own offset."""
    V = torch.cat([t.weight.float()[:, :, 0, 0, 0] for t in then])
    out = torch.nn.Conv3d(first.in_channels, len(V), 1)
    out.weight.data = (V @ first.weight.float()[: V.shape[1], :, 0, 0, 0])[:, :, None, None, None]
    out.bias.data = V @ first.bias.float()[: V.shape[1]]
    return out


def flat(conv, x, onto=None):
    """A 1 x 1 x 1 convolution as one plain product of matrices, which a card is far better at. onto: a finished sum of the same shape, to be added to."""
    weight, out = conv.weight[:, :, 0, 0, 0], x.new_empty((len(x), len(conv.weight), *x.shape[2:])) if onto is None else onto
    for one, into in zip(x.flatten(2), out.view(*out.shape[:2], -1)):
        torch.mm(weight, one, out=into) if onto is None else into.addmm_(weight, one)
        into.add_(conv.bias[:, None])
    return out


class Either(torch.nn.Conv3d):
    """A 1 x 1 x 1 convolution of the network's own, done flat or not as `way` says."""

    def forward(self, x):
        return flat(self, x) if self.way["flat"] else super().forward(x)


class Swift:
    def __init__(self, net, kind=torch.bfloat16, geometry=quick, last=False):
        unknown = {name for name, _ in net.named_children()} - KNOWN - LEFT
        if unknown:
            raise SystemExit(f"STOPPED: this network has parts that swift.py doesn't know, and would leave out: {', '.join(sorted(unknown))}")
        self.net, self.kind, self.geometry = net, kind, geometry
        self.way = dict(flat=False)  # sums at one place at a time done by flat(). The answers are the same but for rounding
        self.order = torch.channels_last_3d if last else torch.contiguous_format  # last: a cell's channels side by side in memory
        self.long = net.last[2].out_channels
        self.make = net.last[2].weight.float()[:, :, 0, 0, 0], net.last[2].bias.float()
        self.device = next(net.parameters()).device
        self.direct = hasattr(net, "late")  # the line goes straight to the numbers as well
        self.own = getattr(net, "own", None) is not None  # the numbers past the first 128 have a way of their own from the scan
        self.also = [name for name in ("place", "spacing") if hasattr(net, name)]
        if self.also and not net.stored:
            raise SystemExit("STOPPED: swift.py reads these parts only where the count comes from the first 128 numbers")
        read = [net.count[0], *(getattr(net, name)[0] for name in self.also)]  # what's made of the 128 numbers, each beginning with a straight sum of them
        self.first = self.second = None
        if net.stored:
            self.shares = [r.out_channels for r in read]
            self.first = folded(net.last[2], *read).to(self.device)
            self.first.bias.data += torch.cat([r.bias.float() for r in read])
        if self.direct:
            self.second = folded(net.late[4], *read).to(self.device).requires_grad_(False).to(kind)
            self.more = net.late[4].weight.float()[:, :, 0, 0, 0], net.late[4].bias.float()
        self.pace = net.pace.float().detach()
        self.mark = lambda what: None  # told what has just been done, for whoever keeps the time
        net.requires_grad_(False)
        net.to(kind)
        for part in net.modules():
            if type(part) is torch.nn.Conv3d and part.kernel_size == (1, 1, 1) and part.bias is not None and last is False:
                part.__class__, part.way = Either, self.way
        net.to(memory_format=self.order)
        if self.first is not None:
            self.first.requires_grad_(False).to(kind)
            self.first.__class__, self.first.way = Either, self.way
        for look in (*net.look.values(), *getattr(net, "follow", {}).values()):
            look.where.float()

    @torch.no_grad()
    def __call__(self, scan, ramp, count=True, beyond=True):
        """beyond: whether the numbers past the first 128 are wanted, where they have a way of their own. The count never sees them."""
        net, kind = self.net, self.kind
        scan = scan.float()
        b, _, *n = scan.shape
        cells = scan.view(b, n[0] // 2, 2, n[1] // 2, 2, n[2] // 2, 2).permute(0, 2, 4, 6, 1, 3, 5).flatten(1, 3)
        r = ramp[:, 0].float()
        outward = 80 * torch.stack([r[:, 1, 0, 0] - r[:, 0, 0, 0], r[:, 0, 1, 0] - r[:, 0, 0, 0], r[:, 0, 0, 1] - r[:, 0, 0, 0]], 1)
        way = outward[:, :, None, None, None]
        self.across = across = plain = None
        if net.facing or hasattr(net, "notes") or hasattr(net, "see"):
            across, plain = self.geometry.across_sheets(scan, way)
            self.across = across
        self.mark("direction")
        given = [cells, way.expand(-1, -1, *cells.shape[2:])] + ([across, plain] if net.facing else [])
        x = net.stem(torch.cat([g.to(kind) for g in given], 1).contiguous(memory_format=self.order))
        if hasattr(net, "see"):
            line = self.geometry.profile(scan, across).to(kind).contiguous(memory_format=self.order)
            x += self.run(net.see, line)
        if hasattr(net, "far"):
            longer = getattr(self.geometry, "far_line", points.far_line)(scan, across).to(kind).contiguous(memory_format=self.order)  # turnfield's own geometry has no such line
            x += self.run(net.far, longer)
        self.mark("first layer and the lines across")
        kept = []
        for i, down in enumerate(net.down):
            for block in down if i == 0 else [net.join[i - 1], *down]:
                x = self.reach(block, x) if isinstance(block, points.Reach) else block(x)
            x = self.look(net.look[LEVELS[i]], x) if LEVELS[i] in net.look else x
            x = self.follow(net.follow[LEVELS[i]], x, shrunk(across, 2**i)) if LEVELS[i] in getattr(net, "follow", {}) else x
            kept.append(x)
            self.mark(f"layers, {('fine', 'middle', 'coarse')[i]}")
        fine, middle, coarse = kept
        if hasattr(net, "notes"):
            told = net.said(net.notes(shrunk(coarse[:, : WIDTHS[2]], 2)))
            coarse = coarse + grown(told, 2, coarse, "trilinear")
        up = lambda v: F.interpolate(v, scale_factor=2, mode="trilinear", align_corners=False)
        middle = up(net.gather(middle + up(net.lift(coarse))))
        f, m, _ = WIDTHS
        x = torch.cat([fine, middle] if fine.shape[1] == f else [fine[:, :f], middle[:, :m], fine[:, f:], middle[:, m:]], 1)
        del fine, middle, coarse, kept
        # From here on nothing reaches across windows or shrinks them, so it's done a window at a time: all at once takes nearly twice the memory.
        self.before = torch.empty_like(x)  # a straight sum away from the numbers
        self.beside = x.new_empty((b, net.late[4].in_channels, *x.shape[2:])) if self.direct else None  # and so is this, which is added to them
        self.beyond = x.new_empty((b, self.long - LONG, *x.shape[2:])) if self.own and beyond else None
        told = []
        self.mark("bringing them together")
        for k in range(b):
            one = x[k : k + 1]
            self.before[k] = F.silu(net.last[0](one), inplace=True)[0]
            if self.direct:
                more = self.run(net.late[:1], torch.cat([line[k : k + 1], across[k : k + 1].to(kind), one], 1))
                if hasattr(net, "far"):
                    more = flat(net.farther, longer[k : k + 1], more) if self.way["flat"] else more.add_(net.farther(longer[k : k + 1]))
                self.beside[k] = self.run(net.late[1:4], more)[0]
            if self.beyond is not None:
                self.beyond[k] = net.own(torch.cat([cells[k : k + 1].to(kind), line[k : k + 1], across[k : k + 1].to(kind), one], 1))[0]
            if count and hasattr(net, "notes"):
                told.append(self.read(k, one))
        self.mark("what goes to the numbers and the count")
        if told:
            del x, one
            out, *more = (torch.cat(v) for v in zip(*told))
            self.counted(out, across, outward, **dict(zip(self.also, more)))
            self.mark("adding up")

    def run(self, layers, x):
        """Layers one after the other. Writes over x where the first of them is a SiLU."""
        for layer in layers:
            if isinstance(layer, torch.nn.SiLU):
                x = F.silu(x, inplace=True)
            else:
                x = layer(x)
        return x

    def read(self, k, x):
        """What's read at every cell of window k: the count's own answers, then those of the parts beside it."""
        net = self.net
        if not net.stored:
            return [net.count(x).float()]
        x = self.run([self.first], self.before[k : k + 1])
        if self.direct:
            x = flat(self.second, self.beside[k : k + 1], x) if self.way["flat"] else x.add_(self.second(self.beside[k : k + 1]))
        return [self.run(part[1:], v).float() for part, v in zip([net.count, *(getattr(net, name) for name in self.also)], x.split(self.shares, 1))]

    def forget(self):
        self.before = self.beside = self.beyond = self.turn = self.lap = self.rate = self.across = None

    def reach(self, block, x):
        """Reach, with nothing kept for training."""
        y = block.norm(x)
        share = block.choose(y).softmax(1)
        seen = block.near(y).mul_(share[:, :1])
        for i, k in enumerate(block.shrink[1:], 1):
            seen.addcmul_(share[:, i : i + 1], grown(block.near(shrunk(y, k)), k, x))
        return x + block.mix(F.silu(seen, inplace=True))

    def look(self, block, x):
        b, c, *n = x.shape
        y = block.norm(x)
        w = block.weigh(y).softmax(1)
        go = torch.tanh(block.where(y.float())).view(b, block.places, 3, *n) * block.far
        lines = [torch.arange(k, device=x.device).float() for k in n]
        base = torch.stack(torch.meshgrid(*lines, indexing="ij")[::-1], -1)
        at = (base + go.permute(0, 1, 3, 4, 5, 2) + 0.5) * 2 / torch.tensor(n[::-1], device=x.device).float() - 1
        found = F.grid_sample(y.float(), at.flatten(1, 2), align_corners=False, padding_mode="border")
        return x + block.out((found.view(b, c, block.places, *n) * w[:, None]).sum(2).to(x.dtype))

    def follow(self, block, x, across):
        """Follow, a window at a time, as the places it looks at take much more room than what's found there."""
        for k in range(len(x)):
            x[k : k + 1] = block(x[k : k + 1], across[k : k + 1])
        block.gone = None
        return x

    def counted(self, out, across, outward, place=0, spacing=0):
        """Points.counted."""
        way = across * outward.norm(dim=1)[:, None, None, None, None] / 40
        lap = out[:, 4:6] + place
        self.lap = lap = lap / (1 + (lap**2).sum(1, keepdim=True)).sqrt()
        faster = torch.exp((out[:, 3:4] - spacing).clamp(-3, 3))
        self.rate = self.pace * way.norm(dim=1, keepdim=True) * faster / 2
        guess = edges_of(self.pace * way * faster + 0.1 * out[:, :3])
        self.turn = add_up([trust * seen + (1 - trust) * g for seen, trust, g in zip(*lap_steps(lap), guess)]) + out[:, 6]

    @torch.no_grad()
    def numbers(self, k, where):
        """Made where they're wanted. Each patch's places are averaged first, which comes to the same, as the numbers are a straight sum of what lies before them."""
        def read(x, weight, bias):
            found = F.grid_sample(x[k : k + 1].float(), where[None, None].float(), align_corners=False, padding_mode="border")[0, :, 0].mean(2)
            return found.T @ weight.T.to(found) + bias.to(found)

        out = read(self.before, *self.make)
        if self.direct:
            out[:, :LONG] += read(self.beside, *self.more)
        if self.own:
            if self.beyond is None:
                raise SystemExit("STOPPED: the numbers past the first 128 are wanted, but this window was read without them")
            found = F.grid_sample(self.beyond[k : k + 1].float(), where[None, None].float(), align_corners=False, padding_mode="border")
            out[:, LONG:] += found[0, :, 0].mean(2).T
        return out
