"""The scan's grey level at any place, from chunks fetched as they're needed and kept on disk for every lap to share.

A chunk that's on disk as it is, not packed, isn't read: it's mapped, and only the parts that are looked at are ever fetched."""

import os
from collections import OrderedDict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numba as nb
import numpy as np

from ..scan import Scan, mapped

ROOM = 12e9  # bytes of scan kept on disk; the oldest chunks go when they pass it
HELD = 300  # chunks held in memory
MAPPED = 800  # chunks mapped from disk
LOT = 4096  # places looked up at once
TILE = 64  # nodes along the side of the pieces a sheet is looked up in, so that a chunk is wanted once and not for every row
SIDE = 128


class Kept(Scan):
    """A scan whose chunks stay in a folder once fetched from the web. An empty file is a chunk the scan doesn't have."""

    def __init__(self, place, folder=None, room=ROOM):
        super().__init__(place)
        self.keeps = folder is not None and "://" in self.place
        if self.keeps:
            self.folder, self.room, self.fetches = Path(folder) / self.place.split("//")[-1].replace("/", "_"), room, 0
            self.tidy()

    def fetch(self, name):
        if not self.keeps:
            return super().fetch(name)
        file = self.folder / name.replace("/", "_")
        if file.exists():
            try:
                os.utime(file)
                return file.read_bytes() or None
            except FileNotFoundError:  # another lap has just cleared it out
                pass
        raw = super().fetch(name)
        self.fetches += 1
        if self.fetches % 400 == 0:
            self.tidy()
        file.parent.mkdir(parents=True, exist_ok=True)
        fresh = file.with_name(f"{file.name}.{os.getpid()}")
        fresh.write_bytes(raw or b"")
        fresh.replace(file)
        return raw

    def tidy(self):
        """Removes the chunks used longest ago until what's kept, of all scans, fits in the room."""
        found = []
        for file in self.folder.parent.rglob("*"):
            try:
                about = file.stat()
                if file.is_file():
                    found.append((about.st_mtime, about.st_size, file))
            except FileNotFoundError:
                pass
        over = sum(size for _, size, _ in found) - self.room
        for _, size, file in sorted(found):
            if over <= 0:
                break
            over -= size
            file.unlink(missing_ok=True)


@nb.extending.intrinsic
def pointer(typingctx, address):
    """An address as something numba can read from."""

    def code(context, builder, sig, args):
        return builder.inttoptr(args[0], nb.core.cgutils.voidptr_t)

    return nb.types.voidptr(nb.types.int64), code


UNKNOWN, NONE = -1, 0


@nb.njit(fastmath=True, cache=True)
def along(table, places, ways, first, step, mirror, out, wanted):
    """The grey `first`, `first` + `step`... along `ways` from each place, from the eight voxels round it. Nought where there is no scan.

    table: where each chunk is in memory. Those not known yet are put in `wanted`; returns how many, and unless that's none, `out` isn't whole."""
    nz, ny, nx = table.shape
    row, layer, missing = 128, 128 * 128, 0
    for i in range(len(places)):
        px, py, pz, wx, wy, wz = places[i, 0], places[i, 1], places[i, 2], ways[i, 0], ways[i, 1], ways[i, 2]
        for k in range(out.shape[1]):
            far = first + k * step
            x, y, z = px + far * wx, py + far * wy, pz + far * wz
            if not (z >= 0 and y >= 0 and x >= 0):
                out[i, k] = 0
                continue
            if mirror > 0:
                x = mirror - x
                if x < 0:
                    out[i, k] = 0
                    continue
            z0, y0, x0 = int(z), int(y), int(x)
            fz, fy, fx = np.float32(z - z0), np.float32(y - y0), np.float32(x - x0)
            a, b, c, p, q, r = z0 >> 7, y0 >> 7, x0 >> 7, z0 & 127, y0 & 127, x0 & 127
            if a >= nz or b >= ny or c >= nx:
                out[i, k] = 0
                continue
            if p < 127 and q < 127 and r < 127:
                at = table[a, b, c]
                if at == UNKNOWN:
                    if missing < len(wanted):
                        wanted[missing] = (a * ny + b) * nx + c
                        missing += 1
                        table[a, b, c] = NONE
                    continue
                if at == NONE:
                    out[i, k] = 0
                    continue
                g, o = nb.carray(pointer(at), 2097152, np.uint8), p * layer + q * row + r
                one = np.float32(1)
                s = ((g[o] * (one - fx) + g[o + 1] * fx) * (one - fy) + (g[o + row] * (one - fx) + g[o + row + 1] * fx) * fy) * (one - fz)
                o += layer
                s += ((g[o] * (one - fx) + g[o + 1] * fx) * (one - fy) + (g[o + row] * (one - fx) + g[o + row + 1] * fx) * fy) * fz
            else:
                s = np.float32(0)
                for u in (0, 1):
                    for v in (0, 1):
                        for w in (0, 1):
                            zz, yy, xx = z0 + u, y0 + v, x0 + w
                            a, b, c = zz >> 7, yy >> 7, xx >> 7
                            if a >= nz or b >= ny or c >= nx:
                                continue
                            at = table[a, b, c]
                            if at == UNKNOWN:
                                if missing < len(wanted):
                                    wanted[missing] = (a * ny + b) * nx + c
                                    missing += 1
                                    table[a, b, c] = NONE
                            elif at != NONE:
                                s += nb.carray(pointer(at), 2097152, np.uint8)[(zz & 127) * layer + (yy & 127) * row + (xx & 127)] * (fz if u else 1 - fz) * (fy if v else 1 - fy) * (fx if w else 1 - fx)
            out[i, k] = int(s + np.float32(0.5))
    return missing


class Grey:
    def __init__(self, scroll):
        self.scroll, self.scan = scroll, Kept(scroll.place, scroll.kept)
        if list(self.scan.meta["chunks"]) != [SIDE] * 3 or np.dtype(self.scan.meta["dtype"]) != np.uint8:
            raise ValueError("the scan must be 8-bit grey in chunks of 128 voxels")
        self.table = np.full([-(-n // SIDE) for n in self.scan.shape], UNKNOWN, np.int64)
        self.held, self.pool = OrderedDict(), ThreadPoolExecutor(8)  # each chunk's bytes, so that they stay where the table says
        self.most = MAPPED if self.scan.meta["codec"] is None else HELD

    def take(self, index):
        chunk = mapped(self.scan, index) if not self.scan.keeps else None
        return self.scan.chunk(index) if chunk is None else chunk

    def fill(self, wanted, now):
        """Puts these chunks where the table can point at them, in place of those held longest. None of `now` may go, and these join it."""
        indexes = [tuple(int(v) for v in np.unravel_index(k, self.table.shape)) for k in dict.fromkeys(wanted.tolist())]
        while len(self.held) + len(indexes) > self.most and self.held and next(iter(self.held)) not in now:
            self.table[self.held.popitem(last=False)[0]] = UNKNOWN
        now.update(indexes)
        for index, chunk in zip(indexes, self.pool.map(self.take, indexes)):
            if chunk is None or not chunk.size:
                self.table[index] = NONE
            else:
                self.held[index] = chunk
                self.table[index] = chunk.ctypes.data

    def through(self, places, ways, first, last, step=1):
        """Grey from `first` to `last` voxels along `ways` from places (n x 3: x y z on the working side), a row for each. Nought where there's no scan.

        Quickest when places that lie together come together."""
        places, ways = np.ascontiguousarray(places, np.float32), np.ascontiguousarray(ways, np.float32)
        out, wanted = np.zeros((len(places), (last - first) // step + 1), np.uint8), np.empty(200, np.int64)
        mirror = float(self.scroll.width) if self.scroll.roll.winding == 1 else 0.0
        for i in range(0, len(places), LOT):
            here, now = slice(i, i + LOT), set()
            while missing := along(self.table, places[here], ways[here], float(first), float(step), mirror, out[here], wanted):
                self.fill(wanted[:missing], now)
        return out

    def sample(self, places):
        """Grey at places (..., 3). Nought where a place isn't a number, or is below zero."""
        flat = np.ascontiguousarray(places, np.float32).reshape(-1, 3)
        return self.through(flat, np.zeros_like(flat), 0, 0).reshape(places.shape[:-1])


def tiles(shape, side=TILE):
    """Slices that cut a grid into squares."""
    return [(slice(i, i + side), slice(j, j + side)) for i in range(0, shape[0], side) for j in range(0, shape[1], side)]
