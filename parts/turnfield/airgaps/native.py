"""The C++ parts, compiled the first time each is needed and kept in the user's cache. Windows uses the ones in bin/."""

import ctypes
import hashlib
import os
import platform
import subprocess
import threading
from functools import cache
from pathlib import Path

HERE = Path(__file__).parent
FLAGS = ["-O3", "-fopenmp-simd", "-fno-math-errno", "-fno-trapping-math", "-ffp-contract=off", "-shared", "-fPIC"]  # none of them changes an answer
FLAGS += ["-march=x86-64-v3"] if platform.machine().lower() in ("x86_64", "amd64") else []


def built(name):
    if os.name == "nt":
        return ctypes.CDLL(str(HERE / "bin" / f"{name}.dll"))
    source = HERE / f"{name}.cpp"
    folder = Path(os.environ.get("XDG_CACHE_HOME", Path.home() / ".cache")) / "airgaps"
    library = folder / f"{name}-{hashlib.sha256(source.read_bytes() + repr(FLAGS).encode()).hexdigest()[:12]}.so"
    if not library.exists():
        folder.mkdir(parents=True, exist_ok=True)
        fresh = library.with_suffix(f".{os.getpid()}-{threading.get_ident()}")
        try:
            subprocess.run(["g++", *FLAGS, str(source), "-o", str(fresh)], check=True, capture_output=True, text=True)
        except FileNotFoundError:
            raise RuntimeError("following air gaps needs g++") from None
        except subprocess.CalledProcessError as failed:
            raise RuntimeError(f"g++ could not build {name}.cpp:\n{failed.stderr}") from None
        fresh.replace(library)
    return ctypes.CDLL(str(library))


@cache
def tiler():
    library = built("tile")
    library.patches.restype = library.label.restype = library.hold.restype = library.finish.restype = ctypes.c_void_p
    return library


@cache
def merger():
    call = built("merge").agg
    call.restype = ctypes.c_int64
    return call
