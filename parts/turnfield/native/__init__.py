"""Our turn solver, turns.c, compiled the first time it's needed. The same price as the one in Python, many times faster."""

import ctypes
import hashlib
import os
import subprocess
from functools import cache
from pathlib import Path

import numpy as np

HERE = Path(__file__).parent
SOLVER = "ours, 6"  # change it with turns.c, or to have every count made again
WATCH = ctypes.CFUNCTYPE(None, ctypes.POINTER(ctypes.c_int32), ctypes.c_int64, ctypes.c_double)
FLAGS = ["-O3", "-march=native", "-fopenmp", "-shared", "-fPIC"]


@cache
def library():
    """None where there's no C compiler."""
    if os.name == "nt":
        return ctypes.CDLL(str(HERE.parents[1] / "bin" / "turns.dll"))
    made_from = b"".join(p.read_bytes() for p in sorted(HERE.glob("*.[ch]"))) + repr(FLAGS).encode()
    folder = Path(os.environ.get("XDG_CACHE_HOME", Path.home() / ".cache")) / "turnfield"
    built = folder / f"turns-{hashlib.sha256(made_from).hexdigest()[:12]}.so"
    if not built.exists():
        folder.mkdir(parents=True, exist_ok=True)
        fresh = built.with_suffix(f".{os.getpid()}")
        try:
            subprocess.run(["cc", *FLAGS, str(HERE / "all.c"), "-o", str(fresh), "-lm"], check=True, capture_output=True)
        except (OSError, subprocess.CalledProcessError):
            return None
        fresh.replace(built)
    return ctypes.CDLL(str(built))


@cache
def turn_solver():
    if library() is None:
        return None
    call = library().turns_least
    ints = np.ctypeslib.ndpointer(np.int32, flags="C")
    call.restype = ctypes.c_int64
    call.argtypes = [ctypes.c_int64, ctypes.c_int64, *[ints] * 6, WATCH]
    return call
