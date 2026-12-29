"""A box out of a scan: an uncompressed or compressed zarr v2 level, on disk or on the web."""

import itertools
import json
import mmap
import os
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from contextlib import suppress
from functools import cached_property
from pathlib import Path

import numcodecs
import numpy as np
import requests

BUCKET = "https://vesuvius-challenge-open-data.s3.us-east-1.amazonaws.com/"
MISSING = (403, 404)


def patiently(path, tries=6):
    """The bytes of a file others may be putting in place just now, when Windows won't let it be read. Not found if that goes on for long."""
    for attempt in range(tries):
        try:
            return path.read_bytes()
        except PermissionError:
            time.sleep(0.05 * 2**attempt)
    raise FileNotFoundError(path)


def mapped(scan, index):
    """A chunk mapped from the shared copy on disk, or None if it's packed or isn't there yet. An empty array is a chunk the scan doesn't have."""
    if scan.shut(index) == 1:
        return np.empty(0, np.uint8)
    path = scan.shared(scan.name(index))
    if path is None or scan.meta["codec"] or scan.shut(index):
        return None
    try:
        with open(path, "rb") as file:
            if not os.fstat(file.fileno()).st_size:
                return np.empty(0, np.uint8)
            return np.frombuffer(mmap.mmap(file.fileno(), 0, access=mmap.ACCESS_READ), np.uint8)
    except (FileNotFoundError, PermissionError):
        return None


class Scan:
    def __init__(self, place, workers=24, tries=6):
        self.place = place if Path(place).exists() or "://" in place else BUCKET + place
        self.workers, self.tries = workers, tries

    @cached_property
    def session(self):
        session = requests.Session()
        session.mount("https://", requests.adapters.HTTPAdapter(pool_maxsize=self.workers))
        return session

    @cached_property
    def meta(self):
        meta = json.loads(self.fetch(".zarray"))
        codec = meta.get("compressor")
        return {**meta, "codec": numcodecs.get_codec(codec) if codec else None}

    @property
    def shape(self):
        return tuple(self.meta["shape"])

    def shared(self, name):
        """Where a file of the scan is on this disk, if it's kept in one place for every process."""
        if "://" not in self.place:
            return Path(self.place, name)
        return Path(os.environ["TURNFIELD_KEEP"], *self.place.rstrip("/").split("/")[-2:], name.replace("/", "_")) if os.environ.get("TURNFIELD_KEEP") else None

    def fetch(self, name):
        """A file of the scan. With TURNFIELD_KEEP set, every process shares one copy on disk; an empty file is one the scan doesn't have.

        Each use is marked, as what was used longest ago is deleted first when the disk runs short."""
        if "://" not in self.place:
            path = Path(self.place, name)
            return path.read_bytes() if path.exists() else None
        if not os.environ.get("TURNFIELD_KEEP"):
            return self.fetched(name)
        kept = self.shared(name)
        try:
            raw = patiently(kept)
            with suppress(OSError):
                os.utime(kept)
        except FileNotFoundError:
            raw = self.fetched(name)
            kept.parent.mkdir(parents=True, exist_ok=True)
            fresh = kept.with_name(f"{kept.name}.{os.getpid()}.{threading.get_ident()}")
            fresh.write_bytes(raw or b"")
            try:
                fresh.replace(kept)
            except PermissionError:  # Windows, when another process has just put it there and is reading it
                with suppress(OSError):
                    fresh.unlink()
        return raw or None

    def fetched(self, name):
        for attempt in range(self.tries):
            try:
                reply = self.session.get(f"{self.place.rstrip('/')}/{name}", timeout=90)
                if reply.status_code in MISSING:
                    return None
                reply.raise_for_status()
                return reply.content
            except requests.RequestException:
                if attempt == self.tries - 1:
                    raise
                time.sleep(2**attempt)

    def name(self, index):
        return self.meta.get("dimension_separator", ".").join(map(str, index))

    @cached_property
    def open(self):
        """The heights that may be read, at this level of the scan. TURNFIELD_ONLY gives them as LEVEL,FROM,TO."""
        level, lo, hi = map(int, os.environ["TURNFIELD_ONLY"].split(","))
        larger = 2.0 ** (level - int(self.place.rstrip("/\\").replace("\\", "/").split("/")[-1]))
        return int(np.ceil(lo * larger)), int(hi * larger)

    def shut(self, index):
        """How much of a chunk lies at heights that mustn't be read: 0 for none, 1 for all, .5 for some."""
        if not os.environ.get("TURNFIELD_ONLY"):
            return 0
        side, (lo, hi) = self.meta["chunks"][0], self.open
        a, b = index[0] * side, (index[0] + 1) * side
        return 1 if b <= lo or a >= hi else 0 if a >= lo and b <= hi else 0.5

    def chunk(self, index):
        shut = self.shut(index)
        raw = None if shut == 1 else self.fetch(self.name(index))
        if raw is None:
            return None
        codec = self.meta["codec"]
        chunk = np.frombuffer(codec.decode(raw) if codec else raw, self.meta["dtype"]).reshape(self.meta["chunks"])
        if shut:
            z = index[0] * len(chunk) + np.arange(len(chunk))
            chunk = np.where(((z >= self.open[0]) & (z < self.open[1]))[:, None, None], chunk, 0).astype(chunk.dtype)
        return chunk

    def box(self, lo, hi):
        """Voxels lo to hi (z, y, x). Places outside the scan are 0."""
        lo, hi, side = np.array(lo), np.array(hi), np.array(self.meta["chunks"])
        out = np.zeros(hi - lo, self.meta["dtype"])
        first, last = np.maximum(lo, 0) // side, (np.minimum(hi, self.shape) - 1) // side

        def place(index):
            chunk = self.chunk(index)
            if chunk is None:
                return
            corner = np.array(index) * side
            a, b = np.maximum(corner, lo), np.minimum(corner + side, hi)
            out[tuple(map(slice, a - lo, b - lo))] = chunk[tuple(map(slice, a - corner, b - corner))]

        with ThreadPoolExecutor(self.workers) as pool:
            list(pool.map(place, itertools.product(*(range(a, b + 1) for a, b in zip(first, last)))))
        return out
