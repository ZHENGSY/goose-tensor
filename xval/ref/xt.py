"""ref/xt.py -- ctypes binding to the `xt_*` exports of xval/capi.goose.

Every call passes the base pointer, the shape and the strides of a NumPy array,
so a transposed or broadcast array is handed over exactly as it lies in memory:
no copy, no repacking, and the strides the library sees are NumPy's own.

The slice length sent across the ABI is the view's `span` -- the number of
elements the layout can reach (max offset + 1), not the array's logical size. A
library that reads outside its declared span therefore reads garbage rather than
staying inside a larger buffer, which is what makes the harness able to catch an
over-read at all.

Opcodes mirror the tables at the top of xval/capi.goose. Keep them in step.
"""

import ctypes as C
import glob
import os

import numpy as np

BUILD = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "build")


def _lib_path():
    """The built library; XT_LIB=soft picks the one with the f16 fallback."""
    if os.environ.get("XT_LIB") == "soft":
        for pat in ("libxt_soft.dylib", "libxt_soft.so"):
            hit = os.path.join(BUILD, pat)
            if os.path.exists(hit):
                return hit
        raise SystemExit("ref/xt.py: XT_LIB=soft but no software build; run `sh xval/run.sh`")
    for pat in ("libxt.dylib", "libxt.so"):
        hit = os.path.join(BUILD, pat)
        if os.path.exists(hit):
            return hit
    matches = sorted(glob.glob(os.path.join(BUILD, "libxt.*")))
    if not matches:
        raise SystemExit("ref/xt.py: no built library; run `sh xval/run.sh` first")
    return matches[0]


# --- C types -----------------------------------------------------------------

class Sl_f32(C.Structure):
    _fields_ = [("data", C.POINTER(C.c_float)), ("len", C.c_int64)]


class Sl_f64(C.Structure):
    _fields_ = [("data", C.POINTER(C.c_double)), ("len", C.c_int64)]


class Sl_i64(C.Structure):
    _fields_ = [("data", C.POINTER(C.c_int64)), ("len", C.c_int64)]


_PTR = {np.dtype(np.float32): C.POINTER(C.c_float),
        np.dtype(np.float64): C.POINTER(C.c_double),
        np.dtype(np.int64): C.POINTER(C.c_int64)}
_SL = {np.dtype(np.float32): Sl_f32,
       np.dtype(np.float64): Sl_f64,
       np.dtype(np.int64): Sl_i64}

lib = C.CDLL(_lib_path())
lib.goose_init.argtypes = [C.c_int, C.c_void_p]
lib.goose_init.restype = None
lib.goose_init(0, None)

UNI = dict(neg=0, abs=1, relu=2, sqrt=3, exp=4, log=5, tanh=6, clamp=7,
           fill=8, add_scalar=9, mul_scalar=10)
BIN = dict(add=0, sub=1, mul=2, div=3, maximum=4, minimum=5)
RED = dict(sum=0, mean=1, max=2, min=3)
MAT = dict(nn=0, nt=1, bmm=2)


# --- argument packing --------------------------------------------------------

def span(a):
    """Elements the layout can reach: max offset + 1, as tensor::span computes it."""
    if a.size == 0 or any(d == 0 for d in a.shape):
        return 0
    steps = [s // a.itemsize for s in a.strides]
    return 1 + sum((d - 1) * s for d, s in zip(a.shape, steps))


def _desc(a, keep):
    """(data, shape, strides) as three ABI arguments; `keep` pins the temporaries."""
    dt = a.dtype
    keep.append(a)
    data = _SL[dt](a.ctypes.data_as(_PTR[dt]), span(a))
    shape = np.ascontiguousarray(a.shape, dtype=np.int64)
    steps = np.ascontiguousarray([s // a.itemsize for s in a.strides], dtype=np.int64)
    keep.extend((shape, steps))
    return (data,
            Sl_i64(shape.ctypes.data_as(C.POINTER(C.c_int64)), shape.size),
            Sl_i64(steps.ctypes.data_as(C.POINTER(C.c_int64)), steps.size))


def _axes(axes, keep):
    a = np.ascontiguousarray(axes, dtype=np.int64)
    if a.ndim == 0:
        a = a.reshape(1)
    keep.append(a)
    return Sl_i64(a.ctypes.data_as(C.POINTER(C.c_int64)), a.size)


def _dt(dtype):
    return np.dtype(dtype)


def _call(name, *args):
    fn = getattr(lib, name)
    rc = fn(*args)
    if rc != 0:
        raise RuntimeError("%s returned %d" % (name, rc))


# --- operators ---------------------------------------------------------------

def _uni(name, op, a, out, p0=0.0, p1=0.0):
    keep = []
    a = None if a is None else np.asarray(a, dtype=out.dtype)
    if a is None:
        a = np.zeros(0, dtype=out.dtype)
    _call(name, C.c_int32(op), *_desc(a, keep), *_desc(out, keep),
          C.c_float(p0) if out.dtype == np.float32 else C.c_double(p0),
          C.c_float(p1) if out.dtype == np.float32 else C.c_double(p1))


def uni_f32(op, a, out, p0=0.0, p1=0.0):
    _uni("xt_uni_f32", UNI[op] if isinstance(op, str) else op, a, out, p0, p1)


def uni_f64(op, a, out, p0=0.0, p1=0.0):
    _uni("xt_uni_f64", UNI[op] if isinstance(op, str) else op, a, out, p0, p1)


def _bin(name, op, a, b, out):
    keep = []
    _call(name, C.c_int32(op), *_desc(a, keep), *_desc(b, keep), *_desc(out, keep))


def bin_f32(op, a, b, out):
    _bin("xt_bin_f32", BIN[op] if isinstance(op, str) else op, a, b, out)


def bin_f64(op, a, b, out):
    _bin("xt_bin_f64", BIN[op] if isinstance(op, str) else op, a, b, out)


def _reduce(name, op, src, axes, keepdims, out):
    keep = []
    _call(name, C.c_int32(op), *_desc(src, keep), _axes(axes, keep),
          C.c_int32(1 if keepdims else 0), *_desc(out, keep))


def reduce_f32(op, src, axes, keepdims, out):
    _reduce("xt_reduce_f32", RED[op] if isinstance(op, str) else op, src, axes, keepdims, out)


def reduce_f64(op, src, axes, keepdims, out):
    _reduce("xt_reduce_f64", RED[op] if isinstance(op, str) else op, src, axes, keepdims, out)


def all_f32(op, src):
    keep = []
    out = np.zeros(1, dtype=np.float32)
    _call("xt_all_f32", C.c_int32(RED[op]), *_desc(src, keep), *_desc(out, keep))
    return float(out[0])


def all_f64(op, src):
    keep = []
    out = np.zeros(1, dtype=np.float64)
    _call("xt_all_f64", C.c_int32(RED[op]), *_desc(src, keep), *_desc(out, keep))
    return float(out[0])


def argmax_f32(src):
    keep = []
    out = np.zeros(1, dtype=np.int64)
    _call("xt_argmax_f32", *_desc(src, keep), *_desc(out, keep))
    return int(out[0])


def _matmul(name, op, a, b, out):
    keep = []
    _call(name, C.c_int32(op), *_desc(a, keep), *_desc(b, keep), *_desc(out, keep))


def matmul_f32(op, a, b, out):
    _matmul("xt_matmul_f32", MAT[op] if isinstance(op, str) else op, a, b, out)


def matmul_f64(op, a, b, out):
    _matmul("xt_matmul_f64", MAT[op] if isinstance(op, str) else op, a, b, out)


def softmax_f32(src, axis, out):
    keep = []
    _call("xt_softmax_f32", *_desc(src, keep), C.c_int32(axis), *_desc(out, keep))


def concat_f32(a, b, axis, out):
    keep = []
    _call("xt_concat_f32", *_desc(a, keep), *_desc(b, keep), C.c_int32(axis), *_desc(out, keep))


def copy_f32(dst, src):
    keep = []
    _call("xt_copy_f32", *_desc(dst, keep), *_desc(src, keep))


def dot_f32(a, b):
    keep = []
    out = np.zeros(1, dtype=np.float32)
    _call("xt_dot_f32", *_desc(a, keep), *_desc(b, keep), *_desc(out, keep))
    return float(out[0])


def dot_f64(a, b):
    keep = []
    out = np.zeros(1, dtype=np.float64)
    _call("xt_dot_f64", *_desc(a, keep), *_desc(b, keep), *_desc(out, keep))
    return float(out[0])
