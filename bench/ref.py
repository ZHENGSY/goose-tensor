#!/usr/bin/env python3
"""bench/ref.py -- the same cases as tensor_bench.goose, in NumPy.

Same shapes, same byte accounting, same "best of several rounds", so the two
columns are comparable. Prints `name value unit`, one case per line.

Two caveats that the comparison table repeats:

* NumPy's matmul goes to Accelerate, which on an Apple CPU dispatches to AMX --
  a matrix coprocessor this library cannot reach from a scalar C loop. A 10x
  gap there is the hardware, not the code; compare against a NEON FMA peak
  instead (4 lanes x 2 flops x clock ~ 28 GFLOP/s on an M3).
* Everything here runs with the BLAS thread count forced to 1, since the Goose
  side is single-threaded.
"""

import os

# Before numpy is imported, so the BLAS picks it up.
os.environ.setdefault("VECLIB_MAXIMUM_THREADS", "1")
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")

import sys
import time

import numpy as np

REPEAT = 5


def best(fn, iters):
    """Seconds for one call, best of REPEAT rounds."""
    fn()
    b = float("inf")
    for _ in range(REPEAT):
        t = time.perf_counter()
        for _ in range(iters):
            fn()
        b = min(b, time.perf_counter() - t)
    return b / iters


def out(name, value, unit):
    print("%s %.4f %s" % (name, value, unit))


def main():
    np.random.seed(0)
    n = 1 << 20
    a = np.full(n, 0.5, np.float32)
    b = np.full(n, 0.25, np.float32)
    c = np.zeros(n, np.float32)

    dt = best(lambda: np.add(a, b, out=c), 20)
    out("add_1m", 12.0 * n / dt / 1e9, "GB/s")

    r = np.full((1024, 1024), 0.5, np.float32)
    rc = np.zeros((1024, 1024), np.float32)
    row = np.full(1024, 1.0, np.float32)
    dt = best(lambda: np.add(r, row, out=rc), 5)
    out("add_bcast_1024", 12.0 * r.size / dt / 1e9, "GB/s")

    sm = np.zeros(1024, np.float32)
    dt = best(lambda: np.sum(r, axis=1, out=sm), 10)
    out("sum_rows_1024", 4.0 * r.size / dt / 1e9, "GB/s")

    dt = best(lambda: np.dot(a, b), 20)
    out("dot_1m", 8.0 * n / dt / 1e9, "GB/s")

    def gemm(m, iters, tag):
        A = np.random.rand(m, m).astype(np.float32)
        B = np.random.rand(m, m).astype(np.float32)
        O = np.zeros((m, m), np.float32)
        dt = best(lambda: np.matmul(A, B, out=O), iters)
        out(tag, 2.0 * m**3 / dt / 1e9, "GFLOP/s")

    gemm(128, 20, "matmul_128")
    gemm(256, 5, "matmul_256")
    gemm(512, 2, "matmul_512")

    def gemm_t(m, iters, tag):
        A = np.random.rand(m, m).astype(np.float32)
        B = np.random.rand(m, m).astype(np.float32)
        O = np.zeros((m, m), np.float32)
        dt = best(lambda: np.matmul(A, B.T, out=O), iters)
        out(tag, 2.0 * m**3 / dt / 1e9, "GFLOP/s")

    gemm_t(256, 5, "transb_256")
    gemm_t(512, 2, "transb_512")

    s = np.random.rand(256, 256).astype(np.float32)
    o = np.zeros((256, 256), np.float32)

    def softmax():
        # `o /= ...` would make `o` local to this function and shadow the array
        # above; the out= form keeps it the same object.
        m = s.max(1, keepdims=True)
        np.exp(s - m, out=o)
        np.divide(o, o.sum(1, keepdims=True), out=o)

    dt = best(softmax, 10)
    out("softmax_256", 20.0 * s.size / dt / 1e9, "GB/s")

    # A batch of products: the shape attention produces.
    def bmm(q, m, k, n, iters, tag, transposed):
        a = np.random.rand(q, m, k).astype(np.float32)
        b = np.random.rand(q, n, k).astype(np.float32) if transposed \
            else np.random.rand(q, k, n).astype(np.float32)
        o = np.zeros((q, m, n), np.float32)
        if transposed:
            dt = best(lambda: np.matmul(a, np.swapaxes(b, 1, 2), out=o), iters)
        else:
            dt = best(lambda: np.matmul(a, b, out=o), iters)
        out(tag, 2.0 * q * m * k * n / dt / 1e9, "GFLOP/s")

    bmm(8, 256, 256, 256, 2, "bmm_8x256", False)
    bmm(8, 256, 256, 256, 2, "bmm_transb_8x256", True)

    # exp / sqrt: a libm call per element, so this is the operator's rate on both
    # sides rather than a bandwidth number.
    ex = np.full(1 << 20, 0.5, np.float32)
    eo = np.zeros(1 << 20, np.float32)
    dt = best(lambda: np.exp(ex, out=eo), 10)
    out("exp_1m", 8.0 * (1 << 20) / dt / 1e9, "GB/s")
    dt = best(lambda: np.sqrt(ex, out=eo), 10)
    out("sqrt_1m", 8.0 * (1 << 20) / dt / 1e9, "GB/s")

    # f16 storage: decode, encode, and a projection with half weights. NumPy has
    # float16 as an element type, so these are the same arithmetic.
    n = 1 << 20
    half = np.full(n, 0.5, np.float16)
    dst = np.zeros(n, np.float32)
    dt = best(lambda: np.copyto(dst, half, casting="unsafe"), 20)
    out("half_decode_1m", 6.0 * n / dt / 1e9, "GB/s")
    src = np.full(n, 0.5, np.float32)
    hout = np.zeros(n, np.float16)
    dt = best(lambda: np.copyto(hout, src, casting="unsafe"), 20)
    out("half_encode_1m", 6.0 * n / dt / 1e9, "GB/s")
    dt = best(lambda: np.dot(half, half), 20)
    out("half_dot_1m", 4.0 * n / dt / 1e9, "GB/s")

    def half_gemm(m, iters, tag):
        A = np.random.rand(m, m).astype(np.float32)
        W = np.random.rand(m, m).astype(np.float16)
        O = np.zeros((m, m), np.float32)
        Wf = W.astype(np.float32)
        dt = best(lambda: np.matmul(A, Wf.T, out=O), iters)
        out(tag, 2.0 * m**3 / dt / 1e9, "GFLOP/s")

    half_gemm(256, 5, "half_matmul_256")
    half_gemm(512, 2, "half_matmul_512")

    # A decode step: one token against the whole weight matrix, m = 1. This is
    # the only matrix case where the gap to BLAS is a bandwidth question rather
    # than a coprocessor one -- both sides read the same 67 MB and neither can
    # use a matrix unit to avoid it.
    k = n = 4096
    x = np.random.rand(1, k).astype(np.float32)
    w = np.random.rand(n, k).astype(np.float32)
    y = np.zeros((1, n), np.float32)
    dt = best(lambda: np.matmul(x, w.T, out=y), 5)
    out("transb_token", 2.0 * k * n / dt / 1e9, "GFLOP/s")


if __name__ == "__main__":
    sys.exit(main())
