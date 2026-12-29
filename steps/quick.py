"""Two things the embedding network is given, worked out quicker on the card: the direction across the sheet at every point, and the scan along that line.

The same sums as across_sheets and profile in turnfield/net.py, so weights trained with those read the same. For reading only: nothing is learned through it."""
import contextlib
import math

import torch
import torch.nn.functional as F
import warp as wp

wp.config.quiet = True
REACH = 16  # voxels each way along the line, as in turnfield/net.py
six = wp.types.vector(6, wp.float32)


@wp.kernel(enable_backward=False)
def halved(scan: wp.array3d(dtype=float), out: wp.array3d(dtype=float)):
    z, y, x = wp.tid()
    s = float(0.0)
    for i in range(8):
        s += scan[2 * z + i // 4, 2 * y + i // 2 % 2, 2 * x + i % 2]
    out[z, y, x] = s / 8.0


@wp.func
def held(at: wp.vec3i, axis: int, k: int, n: int):
    to = wp.vec3i(at[0], at[1], at[2])
    to[axis] = wp.clamp(at[axis] + k, 0, n - 1)
    return to


def soft(kind):
    """A blur along one axis, with the edge carried on. The block is taken as one long row: n places along the axis, `stride` apart."""

    @wp.kernel(enable_backward=False, module="unique")
    def blur(x: wp.array(dtype=kind), w: wp.array(dtype=float), n: int, stride: int, out: wp.array(dtype=kind)):
        i = wp.tid()
        at, reach = (i // stride) % n, w.shape[0] // 2
        s = w[reach] * x[i]
        for t in range(1, reach + 1):
            s += w[reach + t] * (x[i + (wp.min(at + t, n - 1) - at) * stride] + x[i + (wp.max(at - t, 0) - at) * stride])
        out[i] = s

    return blur


soft_one, soft_six = soft(float), soft(six)


@wp.func
def slope(x: wp.array3d(dtype=float), at: wp.vec3i, axis: int):
    n = x.shape[axis]
    a, b = held(at, axis, -1, n), held(at, axis, 1, n)
    return (x[b[0], b[1], b[2]] - x[a[0], a[1], a[2]]) / float(b[axis] - a[axis])


@wp.kernel(enable_backward=False)
def tensors(x: wp.array3d(dtype=float), out: wp.array3d(dtype=six)):
    i, j, k = wp.tid()
    at = wp.vec3i(i, j, k)
    z, y, u = slope(x, at, 0), slope(x, at, 1), slope(x, at, 2)
    out[i, j, k] = six(z * z, y * y, u * u, z * y, z * u, y * u)


@wp.kernel(enable_backward=False)
def facing(J: wp.array3d(dtype=six), start: wp.vec3f, across: wp.array4d(dtype=float), plain: wp.array3d(dtype=float)):
    z, y, x = wp.tid()
    j = J[z, y, x]
    j = j / (j[0] + j[1] + j[2] + 1e-6)
    v, size = start, float(0.0)
    for i in range(12):
        v = wp.vec3f(j[0] * v[0] + j[3] * v[1] + j[4] * v[2], j[3] * v[0] + j[1] * v[1] + j[5] * v[2], j[4] * v[0] + j[5] * v[1] + j[2] * v[2]) + 1e-4 * start
        size = wp.length(v)
        v = v / size
    v = v * wp.sign(wp.dot(v, start) + 1e-6)
    for i in range(3):
        across[i, z, y, x] = v[i]
    plain[z, y, x] = size


@wp.kernel(enable_backward=False)
def lines(scan: wp.array3d(dtype=float), across: wp.array4d(dtype=float), wide: float, first: float, step: float, out: wp.array4d(dtype=float)):
    """wide: how many places of `scan` a cell is, first: where the first cell's middle lies, step: how many places a look."""
    t, z, y, x = wp.tid()
    far, top = step * float(t - out.shape[0] // 2), wp.vec3i(scan.shape[0] - 1, scan.shape[1] - 1, scan.shape[2] - 1)
    p = wp.vec3f(wide * float(z) + first + far * across[0, z, y, x], wide * float(y) + first + far * across[1, z, y, x], wide * float(x) + first + far * across[2, z, y, x])
    p = wp.vec3f(wp.clamp(p[0], 0.0, float(top[0])), wp.clamp(p[1], 0.0, float(top[1])), wp.clamp(p[2], 0.0, float(top[2])))
    a = wp.vec3i(int(p[0]), int(p[1]), int(p[2]))
    r = wp.vec3f(p[0] - float(a[0]), p[1] - float(a[1]), p[2] - float(a[2]))
    s = float(0.0)
    for i in range(8):
        u, v, w = i // 4, i // 2 % 2, i % 2
        share = wp.where(u == 1, r[0], 1.0 - r[0]) * wp.where(v == 1, r[1], 1.0 - r[1]) * wp.where(w == 1, r[2], 1.0 - r[2])
        s += share * scan[wp.min(a[0] + u, top[0]), wp.min(a[1] + v, top[1]), wp.min(a[2] + w, top[2])]
    out[t, z, y, x] = s


@wp.kernel(enable_backward=False)
def agreeing(turn: wp.array3d(dtype=float), lap: wp.array4d(dtype=float), many: wp.array(dtype=float), out: wp.array4d(dtype=wp.vec2f)):
    m, z, y, x = wp.tid()
    c, s = float(0.0), float(0.0)
    for i in range(64):
        a, b, d = 4 * z + i // 16, 4 * y + i // 4 % 4, 4 * x + i % 4
        t = 2.0 * wp.pi * many[m] * turn[a, b, d]
        u, v, p, q = wp.cos(t), wp.sin(t), lap[0, a, b, d], lap[1, a, b, d]
        c += p * u + q * v
        s += q * u - p * v
    out[m, z, y, x] = wp.vec2f(c, s) / 64.0


@torch.no_grad()
def turned_back_small(turn, lap, many):
    """turnfield's turned_back of a lap map (2, z, y, x) by each multiple of a count (z, y, x), averaged over cubes of 4."""
    turn, lap, many = turn.contiguous(), lap.contiguous(), many.contiguous()
    out = torch.empty((len(many), *(k // 4 for k in turn.shape), 2), device=turn.device)
    with in_turn(turn):
        wp.launch(agreeing, dim=out.shape[:4], inputs=[wp.from_torch(turn), wp.from_torch(lap), wp.from_torch(many), wp.from_torch(out, dtype=wp.vec2f)], device=wp.device_from_torch(turn.device))
    return out.movedim(-1, 1)


def in_turn(x):
    """Warp's work goes in torch's own queue on the card, so neither reads what the other hasn't finished."""
    wp.init()
    return wp.ScopedStream(wp.stream_from_torch(torch.cuda.current_stream(x.device))) if x.is_cuda else contextlib.nullcontext()


def bell(width, device):
    r = math.ceil(3 * width)
    w = torch.exp(-(torch.arange(-r, r + 1).float() ** 2) / 2 / width**2)
    return wp.array((w / w.sum()).numpy(), dtype=float, device=device)


@torch.no_grad()
def across_sheets(scan, outward):
    b, _, *n = scan.shape
    n = [k // 2 for k in n]
    scan = scan.float().contiguous()
    across, plain = torch.empty((b, 3, *n), device=scan.device), torch.empty((b, 1, *n), device=scan.device)
    outward = outward.reshape(b, 3)
    starts = (outward / outward.norm(dim=1, keepdim=True)).tolist()
    with in_turn(scan):
        device = wp.device_from_torch(scan.device)
        run = lambda kernel, takes, gives: wp.launch(kernel, dim=n, inputs=[*takes, *gives], device=device)
        along = lambda kernel, x, w, axis, to: wp.launch(kernel, dim=math.prod(n), inputs=[x.flatten(), w, n[axis], math.prod(n[axis + 1 :]), to.flatten()], device=device)
        one, two, J, K = (wp.empty(n, dtype=kind, device=device) for kind in (float, float, six, six))
        fine, wide = bell(0.7, device), bell(2.5, device)
        for k in range(b):
            run(halved, [wp.from_torch(scan[k, 0])], [one])
            for axis in range(3):
                along(soft_one, one, fine, axis, two)
                one, two = two, one
            run(tensors, [one], [J])
            for axis in range(3):
                along(soft_six, J, wide, axis, K)
                J, K = K, J
            run(facing, [J, wp.vec3f(*starts[k])], [wp.from_torch(across[k]), wp.from_torch(plain[k, 0])])
    return across, plain


@torch.no_grad()
def profile(scan, across, looks=2 * REACH + 1, wide=2.0, first=0.5, step=1.0):
    b, _, *n = across.shape
    scan, across = scan.float().contiguous(), across.contiguous()
    out = torch.empty((b, looks, *n), device=scan.device)
    with in_turn(scan):
        for k in range(b):
            wp.launch(lines, dim=out.shape[1:], inputs=[wp.from_torch(scan[k, 0]), wp.from_torch(across[k]), wide, first, step, wp.from_torch(out[k])], device=wp.device_from_torch(scan.device))
    return out


def far_line(scan, across):
    """The longer, coarser line: 25 looks, 4 voxels apart, at the scan averaged over 4, which has a place for every second voxel."""
    return profile(F.avg_pool3d(scan.float(), 4, 2, 1, count_include_pad=False), across, 25, 1.0, 0.0, 2.0)


def given_quicker():
    """Has the network's own file use these."""
    import points

    points.across_sheets = across_sheets
    if hasattr(points, "profile"):
        points.profile = profile
    if hasattr(points, "far_line"):
        points.far_line = far_line
