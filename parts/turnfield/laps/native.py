"""The C++ parts, compiled the first time each is needed and kept in the user's cache."""

import ctypes
import hashlib
import os
import subprocess
from functools import cache
from pathlib import Path

HERE = Path(__file__).parent


@cache
def built(name, *flags):
    if os.name == "nt":
        return ctypes.CDLL(str(HERE.parents[1] / "bin" / f"{name}.dll"))
    made_from = b"".join(p.read_bytes() for p in sorted(HERE.glob("*.cpp")) + sorted(HERE.glob("*.h"))) + repr(flags).encode()
    folder = Path(os.environ.get("XDG_CACHE_HOME", Path.home() / ".cache")) / "turnfield"
    library = folder / f"{name}-{hashlib.sha256(made_from).hexdigest()[:12]}.so"
    if not library.exists():
        folder.mkdir(parents=True, exist_ok=True)
        fresh = library.with_suffix(f".{os.getpid()}")
        try:
            subprocess.run(["g++", "-O3", *flags, "-shared", "-fPIC", str(HERE / f"{name}.cpp"), "-o", str(fresh)], check=True, capture_output=True, text=True)
        except FileNotFoundError:
            raise RuntimeError("drawing laps needs g++") from None
        except subprocess.CalledProcessError as failed:
            raise RuntimeError(f"g++ could not build {name}.cpp:\n{failed.stderr}") from None
        fresh.replace(library)
    return ctypes.CDLL(str(library))


def tracer():
    library = built("trace", "-ffast-math", "-fopenmp")
    library.crests.restype = library.patches.restype = ctypes.c_int64
    return library


def merger():
    return built("mws").mws
