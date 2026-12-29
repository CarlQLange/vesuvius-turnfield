"""Working in less memory than an answer needs: what doesn't fit lives in files, for numpy's arrays and the compiled solver's alike."""

import ctypes

from .native import library

SET_HANDLER = 304  # its place in numpy's table of functions, which numpy keeps fixed


class Handler(ctypes.Structure):
    _fields_ = [("name", ctypes.c_char * 127), ("version", ctypes.c_uint8), *[(k, ctypes.c_void_p) for k in ("own", "malloc", "calloc", "realloc", "free")]]


def beyond(gigabytes, folder):
    """From here on, big arrays past this much go to files in the folder. False where there's no compiled solver to do it."""
    from numpy._core import _multiarray_umath as numpy_core

    ours = library()
    if ours is None:
        return False
    folder.mkdir(parents=True, exist_ok=True)
    ours.spill_past.argtypes = [ctypes.c_char_p, ctypes.c_int64]
    ours.spill_past(str(folder).encode(), int(gigabytes * 1e9))
    calls = [ctypes.cast(getattr(ours, f"spill_numpy_{k}"), ctypes.c_void_p).value for k in ("malloc", "calloc", "realloc", "free")]
    beyond.kept = handler = Handler(b"mem_handler", 1, None, *calls)
    python = ctypes.pythonapi
    python.PyCapsule_New.restype, python.PyCapsule_New.argtypes = ctypes.py_object, [ctypes.c_void_p, ctypes.c_char_p, ctypes.c_void_p]
    python.PyCapsule_GetPointer.restype, python.PyCapsule_GetPointer.argtypes = ctypes.c_void_p, [ctypes.py_object, ctypes.c_char_p]
    table = ctypes.cast(python.PyCapsule_GetPointer(numpy_core._ARRAY_API, None), ctypes.POINTER(ctypes.c_void_p))
    beyond.name = ctypes.c_char_p(b"mem_handler")  # the capsule keeps only the address
    ctypes.PYFUNCTYPE(ctypes.py_object, ctypes.py_object)(table[SET_HANDLER])(python.PyCapsule_New(ctypes.addressof(handler), beyond.name, None))
    return True


def most_filed():
    """GB that lived in files at the fullest moment."""
    if library() is None:
        return 0
    call = library().spill_most
    call.restype = ctypes.c_int64
    return call() / 1e9
