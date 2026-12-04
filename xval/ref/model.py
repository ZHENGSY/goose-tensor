"""ref/model.py -- the reference semantics, in NumPy, written independently.

This is the other side of the cross-validation: each function states what the
operator is *supposed* to compute, using the NumPy primitive that definition
corresponds to. Nothing here calls into the Goose library, and nothing is copied
from its kernels -- if the two agree, they agree for a reason.

Sources the definitions follow:
  elementwise  IEEE-754 f32/f64 arithmetic, IEEE sqrt/exp/log, tanh
  clamp        np.clip (lo <= x <= hi; lo > hi yields hi for every x, which is
               np.clip's documented behaviour and not tested against)
  reduce       np.sum / np.mean / np.max / np.min over a tuple of axes
  softmax      max-shifted exp, normalised -- the definition every framework uses
  matmul       np.matmul, and for `nt` np.matmul(a, b.T)
  bmm          the batched form of matmul
  concat       np.concatenate
  argmax       np.argmax: the first occurrence of the maximum, C order
"""

import numpy as np

UNARY = {
    "neg": lambda a, p0, p1: -a,
    "abs": lambda a, p0, p1: np.abs(a),
    "relu": lambda a, p0, p1: np.maximum(a, np.zeros((), a.dtype)),
    "sqrt": lambda a, p0, p1: np.sqrt(a),
    "exp": lambda a, p0, p1: np.exp(a),
    "log": lambda a, p0, p1: np.log(a),
    "tanh": lambda a, p0, p1: np.tanh(a),
    "clamp": lambda a, p0, p1: np.clip(a, p0, p1),
    "add_scalar": lambda a, p0, p1: a + p0,
    "mul_scalar": lambda a, p0, p1: a * p0,
}

BINARY = {
    "add": lambda a, b: a + b,
    "sub": lambda a, b: a - b,
    "mul": lambda a, b: a * b,
    "div": lambda a, b: a / b,
    "maximum": lambda a, b: np.maximum(a, b),
    "minimum": lambda a, b: np.minimum(a, b),
}


def uni(op, a, p0=0.0, p1=0.0):
    return UNARY[op](a, p0, p1)


def fill(shape, value, dtype=np.float32):
    return np.full(shape, value, dtype=dtype)


def binary(op, a, b):
    return BINARY[op](a, b)


def reduce(op, src, axes, keepdims):
    """Axes are a set; the caller passes them sorted and unique."""
    axes = tuple(axes)
    fn = {"sum": np.sum, "mean": np.mean, "max": np.max, "min": np.min}[op]
    out = fn(src, axis=axes if axes else None, keepdims=keepdims)
    out = np.asarray(out)
    if out.ndim == 0:
        # The library's full reduction writes one element shaped [1].
        out = out.reshape(1)
    return out


def all_of(op, src):
    fn = {"sum": np.sum, "mean": np.mean, "max": np.max, "min": np.min}[op]
    return float(fn(src))


def softmax(src, axis):
    m = np.max(src, axis=axis, keepdims=True)
    e = np.exp(src - m)
    return e / np.sum(e, axis=axis, keepdims=True)


def matmul(op, a, b):
    if op == "nn":
        return np.matmul(a, b)
    if op == "nt":
        return np.matmul(a, np.swapaxes(b, -1, -2))
    if op == "bmm":
        return np.einsum("qmk,qkn->qmn", a, b)
    raise ValueError(op)


def concat(a, b, axis):
    return np.concatenate((a, b), axis=axis)


def dot(a, b):
    return float(np.sum(np.asarray(a, dtype=np.float64) * np.asarray(b, dtype=np.float64)))


def argmax(src):
    return int(np.argmax(src))
