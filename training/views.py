"""Lessons as the network sees them: the two blocks of a place, turned and stretched alike, greyed and shifted each by itself."""

import math
from dataclasses import dataclass, replace

import numpy as np
import torch
import torch.nn.functional as F

ZOOM = (-0.35, 0.2)  # how far a view may be drawn larger (below 0) or smaller, as a power of e
SIDE = 160  # how big a block the pipeline reads; judging uses the same


@dataclass
class Lesson:
    name: str
    blocks: torch.Tensor
    way: torch.Tensor  # x, y, z
    at: torch.Tensor  # x, y, z in voxels
    block: torch.Tensor
    lap: torch.Tensor


def load(path):
    with np.load(path) as d:
        flip = lambda v: torch.from_numpy(v).flip(-1)
        return Lesson(path.stem, torch.from_numpy(d["blocks"]), flip(d["way"]), flip(d["at"]), torch.from_numpy(d["block"]).long(), torch.from_numpy(d["lap"]).long()), bool(d["aside"])


def turned(a, tilt, b):
    about = lambda t: torch.tensor([[math.cos(t), -math.sin(t), 0], [math.sin(t), math.cos(t), 0], [0, 0, 1.0]])
    lean = torch.tensor([[1.0, 0, 0], [0, math.cos(tilt), -math.sin(tilt)], [0, math.sin(tilt), math.cos(tilt)]])
    return about(a) @ lean @ about(b - a)


def placed(lesson, b, turn, shift, crop):
    """Where a block's points come to lie in a turned and shifted view of it (from -1 to 1), their laps, and the matrix that does it."""
    side, mine = lesson.blocks.shape[1], lesson.block == b
    matrix = torch.cat([turn * crop / side, shift[:, None]], 1)
    at = ((lesson.at[mine] + 0.5) / (side / 2) - 1 - shift) @ torch.linalg.inv(matrix[:, :3]).T
    inside = (at.abs() < 0.97).all(1)
    return at[inside], lesson.lap[mine][inside], matrix


def shown(raw, way, turn, matrix, crop, device):
    """The view itself, and how far outward each of its voxels lies."""
    v = raw.to(device, non_blocking=True)[None, None].float()
    on = v > 0
    level = torch.where(on, (v - v[on].mean()) / (v[on].std() + 1), torch.full_like(v, -2.0))
    grid = F.affine_grid(matrix[None].to(device), (1, 1, crop, crop, crop), align_corners=False)
    x, y, z = (turn.T @ way / (turn.T @ way).norm()).tolist()
    line = (torch.arange(crop, device=device) + 0.5 - crop / 2) / 80
    ramp = line[None, None] * x + line[None, :, None] * y + line[:, None, None] * z
    return F.grid_sample(level, grid, align_corners=False, padding_mode="border"), ramp[None, None]


def shared_laps(points, least=20):
    """The laps plainly there in both of two blocks."""
    many = [torch.unique(lap, return_counts=True) for _, lap in points]
    laps = [l[n >= least] for l, n in many]
    return laps[0][torch.isin(laps[0], laps[1])]


def soften(x, width):
    r = torch.arange(-3, 4, device=x.device).float()
    line = torch.exp(-(r**2) / 2 / width**2)
    line = line / line.sum()
    for shape in ((7, 1, 1), (1, 7, 1), (1, 1, 7)):
        x = F.conv3d(x, line.view(1, 1, *shape), padding=tuple(n // 2 for n in shape))
    return x


def drawn(lesson, rng, crop):
    """Turns and shifts for a place's two blocks: alike but for a little, as two places on a roll are, and shifted each by itself."""
    room = (lesson.blocks.shape[1] - crop) / lesson.blocks.shape[1]
    shared = turned(rng.uniform(0, 2 * math.pi), rng.uniform(-0.2, 0.2), rng.uniform(0, 2 * math.pi)) * math.exp(rng.uniform(*ZOOM))
    flips = torch.tensor([rng.choice((-1.0, 1.0)) for _ in range(3)])
    for _ in lesson.blocks:
        turn = shared @ turned(0, rng.uniform(-0.1, 0.1), rng.uniform(-0.3, 0.3)) * flips
        yield turn, torch.tensor([rng.uniform(-1, 1) for _ in range(3)]) * room


def view_at(lesson, device, larger, crop=128):
    """The middle of a place's blocks, shown so many times larger, and nothing else changed. As from view()."""
    ways = [(torch.eye(3) / larger, torch.zeros(3))] * len(lesson.blocks)
    points = [placed(lesson, b, *w, crop) for b, w in enumerate(ways)]
    shows = [shown(raw, way, torch.eye(3), p[2], crop, device) for raw, way, p in zip(lesson.blocks, lesson.way, points)]
    return torch.cat([s for s, _ in shows]), torch.cat([r for _, r in shows]), [(at.to(device), lap.to(device)) for at, lap, _ in points]


def twice(lesson, device, rng, crop=128):
    """One of a place's blocks shown at two sizes, 1.35 to 2 times apart, as if it were the place's two blocks. Also the matrix that takes a spot of the
    second view (x, y, z from -1 to 1) to where it is in the first, and by how much smaller the second is drawn, as a power of e."""
    b, side = rng.randrange(len(lesson.blocks)), lesson.blocks.shape[1]
    mine = lesson.block == b
    n = int(mine.sum())
    only = replace(lesson, blocks=lesson.blocks[[b, b]], way=lesson.way[[b, b]], at=lesson.at[mine].repeat(2, 1), lap=lesson.lap[mine].repeat(2), block=torch.arange(2).repeat_interleave(n))
    turn, shift = next(drawn(replace(only, blocks=only.blocks[:1]), rng, crop))
    size = float(torch.linalg.vector_norm(turn[:, 0]).log())  # below 0 is drawn larger
    by = rng.uniform(0.3, 0.7)
    by = -by if size - by >= ZOOM[0] and (size + by > ZOOM[1] or rng.random() < 0.5) else by
    ways = [(turn, shift), (turn @ turned(0, rng.uniform(-0.1, 0.1), rng.uniform(-0.3, 0.3)) * math.exp(by), shift)]
    points = [placed(only, k, *w, crop) for k, w in enumerate(ways)]
    shows = [shown(raw, way, w[0], p[2], crop, device) for raw, way, w, p in zip(only.blocks, only.way, ways, points)]
    first, second = (torch.cat([p[2], torch.tensor([[0.0, 0, 0, 1]])]) for p in points)
    link = (torch.linalg.inv(first) @ second)[:3].to(device)
    return torch.cat([s for s, _ in shows]), torch.cat([r for _, r in shows]), [(at.to(device), lap.to(device)) for at, lap, _ in points], link, by


def view(lesson, device, rng=None, crop=128, tries=8):
    """Scans and ramps of a place's blocks, and for each block its points and their laps. Without rng, their middles as they are."""
    if rng:  # of a few draws, the first that shows enough laps in both
        best = -1
        for _ in range(tries):
            ways = list(drawn(lesson, rng, crop))
            points = [placed(lesson, b, *w, crop) for b, w in enumerate(ways)]
            if (n := len(shared_laps([p[:2] for p in points]))) > best:
                best, kept = n, (ways, points)
            if n >= 5:
                break
        ways, points = kept
    else:
        crop = SIDE
        ways = [(torch.eye(3), torch.zeros(3))] * len(lesson.blocks)
        points = [placed(lesson, b, *w, crop) for b, w in enumerate(ways)]
    scans, ramps = [], []
    for raw, way, (turn, _), (*_, matrix) in zip(lesson.blocks, lesson.way, ways, points):
        scan, ramp = shown(raw, way, turn, matrix, crop, device)
        if rng:
            if rng.random() < 0.5:
                scan = soften(scan, rng.uniform(0.4, 1.2))
            scan = scan * math.exp(rng.uniform(-0.35, 0.35)) + rng.uniform(-0.3, 0.3)
            scan = scan + torch.randn_like(scan) * rng.uniform(0, 0.3)
        scans.append(scan)
        ramps.append(ramp)
    return torch.cat(scans), torch.cat(ramps), [(at.to(device), lap.to(device)) for at, lap, _ in points]
