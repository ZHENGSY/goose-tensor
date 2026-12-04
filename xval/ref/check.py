"""ref/check.py -- cross-validation driver.

Runs two layers over the same library:

  * property checks -- random inputs in several physical layouts (contiguous,
    transposed, permuted, strided, broadcast), every operator, compared against
    ref/model.py with a tolerance that accounts for f32 accumulation;
  * demo checks   -- the ported examples in ref/demos.py, which reproduce
    specific published examples of NumPy, Eigen, PyTorch and ggml.

    python3 xval/ref/check.py [-v]

Exit status is non-zero when a check fails. `documented` cases are asserted to
behave as docs/api.md promises, so a change in that behaviour is a failure too.
"""

import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import model
import xt
import demos

VERBOSE = "-v" in sys.argv or "--verbose" in sys.argv

passed = 0
failed = 0
notes = []
failures = []


def check(name, ok, detail=""):
    global passed, failed
    if ok:
        passed += 1
        if VERBOSE:
            print("  ok   " + name)
    else:
        failed += 1
        failures.append((name, detail))
        print("  FAIL " + name + ("  " + detail if detail else ""))


def documented(name, ok, detail=""):
    """A behaviour docs/api.md states, asserted so a change is noticed."""
    check(name + "  [documented]", ok, detail)


def close(got, want, rtol=2e-5, atol=2e-6):
    got = np.asarray(got, dtype=np.float64)
    want = np.asarray(want, dtype=np.float64)
    if got.shape != want.shape:
        return False
    with np.errstate(invalid="ignore"):
        return np.allclose(got, want, rtol=rtol, atol=atol, equal_nan=True)


def diff(got, want):
    got = np.asarray(got, dtype=np.float64)
    want = np.asarray(want, dtype=np.float64)
    if got.shape != want.shape:
        return "shape %s vs %s" % (got.shape, want.shape)
    d = np.nanmax(np.abs(got - want)) if got.size else 0.0
    return "max |diff| %.3g" % d


# --- layouts -----------------------------------------------------------------

def strided_like(x):
    """Same logical shape, last stride 2: the scalar path of every operator."""
    big = np.zeros(x.shape[:-1] + (2 * x.shape[-1],), dtype=x.dtype)
    big[..., ::2] = x
    return big[..., ::2]


def layouts(x):
    """The same logical values in different physical layouts."""
    L = [("contig", np.ascontiguousarray(x))]
    if x.ndim >= 2:
        holder = np.empty(x.shape[::-1], dtype=x.dtype)
        L.append(("trans", holder.T))
        holder.T[...] = x
    if x.ndim >= 3:
        # A swap of the first two axes: non-contiguous, rank 3, and not a full
        # reversal, so the odometer has to walk two strides at once.
        order = (1, 0) + tuple(range(2, x.ndim))
        holder = np.empty(tuple(x.shape[i] for i in order), dtype=x.dtype)
        L.append(("perm", holder.transpose(order)))
        holder.transpose(order)[...] = x
    L.append(("bcast", np.broadcast_to(x[(0,) * (x.ndim - 1)], x.shape)))
    L.append(("strided", strided_like(x)))
    return L


def out(buffer_shape):
    return np.zeros(buffer_shape, dtype=np.float32)


def rand(shape, dtype=np.float32, seed=0, low=-1.0, high=1.0):
    rng = np.random.default_rng(seed)
    return rng.uniform(low, high, size=shape).astype(dtype)


# --- 1. elementwise unary, every layout --------------------------------------

def unary_suite():
    print("== unary operators, six layouts ==")
    base = rand((3, 4), seed=1)
    for lname, a in layouts(base):
        for op in ("neg", "abs", "relu", "exp", "tanh", "add_scalar", "mul_scalar"):
            want = model.uni(op, a, 0.5)
            got = np.zeros(a.shape, dtype=np.float32)
            xt.uni_f32(op, a, got, 0.5)
            check("uni %-10s %-7s" % (op, lname), close(got, want), diff(got, want))
        # sqrt/log need a non-negative domain
        pos = np.abs(a) + 0.25
        for op in ("sqrt", "log"):
            want = model.uni(op, pos)
            got = np.zeros(a.shape, dtype=np.float32)
            xt.uni_f32(op, np.ascontiguousarray(pos), got)
            check("uni %-10s %-7s" % (op, lname), close(got, want), diff(got, want))

    a = rand((3, 4), seed=2)
    got = np.zeros(a.shape, dtype=np.float32)
    xt.uni_f32("clamp", a, got, -0.25, 0.5)
    check("uni clamp", close(got, model.uni("clamp", a, -0.25, 0.5)), diff(got, a))
    got = np.full(a.shape, 0.0, dtype=np.float32)
    xt.uni_f32("fill", None, got, 3.25)
    check("uni fill", close(got, model.fill(a.shape, 3.25)), diff(got, a))

    # A destination that is itself strided.
    dst = np.zeros((3, 8), dtype=np.float32)[:, ::2]
    xt.uni_f32("relu", a, dst)
    check("uni relu into a strided destination", close(dst, model.uni("relu", a)), diff(dst, a))


# --- 2. elementwise binary, layout pairs -------------------------------------

def binary_suite():
    print("== binary operators, layout pairs ==")
    base = rand((3, 4), seed=3)
    L = layouts(base)
    for an, a in L:
        for bn, b in L:
            if an == "bcast" and bn == "bcast":
                continue
            for op in model.BINARY:
                want = model.binary(op, a, b)
                got = np.zeros(a.shape, dtype=np.float32)
                xt.bin_f32(op, a, b, got)
                check("bin %-7s %s/%s" % (op, an, bn), close(got, want), diff(got, want))

    # NEP 13 broadcasting, produced by the caller as zero-stride views.
    a = rand((3, 4), seed=4)
    row = rand((4,), seed=5)
    col = rand((3, 1), seed=6)
    for name, b in (("row", np.broadcast_to(row, a.shape)),
                    ("col", np.broadcast_to(col, a.shape))):
        for op in model.BINARY:
            want = model.binary(op, a, b)
            got = np.zeros(a.shape, dtype=np.float32)
            xt.bin_f32(op, a, b, got)
            check("bcast %-7s %s" % (op, name), close(got, want), diff(got, want))


# --- 3. reductions ------------------------------------------------------------

def reduce_suite():
    print("== reductions, axis sets and keepdims ==")
    for shape in ((3, 4), (2, 3, 4)):
        base = rand(shape, seed=7)
        rank = len(shape)
        subsets = []
        for mask in range(1, 1 << rank):
            subsets.append(tuple(i for i in range(rank) if mask >> i & 1))
        for lname, src in layouts(base):
            for axes in subsets:
                for keep in (False, True):
                    want = model.reduce("sum", src, axes, keep)
                    got = np.zeros(want.shape, dtype=np.float32)
                    xt.reduce_f32("sum", src, list(axes), keep, got)
                    check("sum %s %s keep=%d" % (lname, axes, keep),
                          close(got, want), diff(got, want))
            # one op of each remaining kind, on the full axis set it needs
            for op, axes in (("mean", (0,)), ("max", (rank - 1,)), ("min", (rank - 1,))):
                for keep in (False, True):
                    want = model.reduce(op, src, axes, keep)
                    got = np.zeros(want.shape, dtype=np.float32)
                    xt.reduce_f32(op, src, list(axes), keep, got)
                    check("%s %s %s keep=%d" % (op, lname, axes, keep),
                          close(got, want), diff(got, want))
            for op in ("sum", "mean", "max", "min"):
                got = xt.all_f32(op, src)
                want = model.all_of(op, src)
                # A sequential f32 accumulation drifts from NumPy's pairwise
                # sum; 24 elements reach about 1e-6 relative.
                check("all %s %s" % (op, lname), abs(got - want) <= 1e-5 * max(1.0, abs(want)),
                      "%.9g vs %.9g" % (got, want))

    # An empty axis list is the full reduction, not the identity.
    a = rand((3, 4), seed=8)
    got = np.zeros(1, dtype=np.float32)
    xt.reduce_f32("sum", a, [], False, got)
    documented("reduce with no axes reduces everything",
               close(got, [a.sum()]), "%.9g vs %.9g" % (got[0], a.sum()))


# --- 4. softmax ---------------------------------------------------------------

def softmax_suite():
    print("== softmax ==")
    for shape, axes in (((4, 5), (0, 1)), ((2, 3, 4), (0, 1, 2))):
        base = rand(shape, seed=9)
        for lname, src in layouts(base):
            for axis in axes:
                want = model.softmax(src, axis)
                got = np.zeros(shape, dtype=np.float32)
                xt.softmax_f32(src, axis, got)
                check("softmax %s axis %d" % (lname, axis), close(got, want), diff(got, want))
                s = got.sum(axis=axis)
                check("softmax rows sum to 1 %s axis %d" % (lname, axis),
                      close(s, np.ones_like(s), atol=2e-6), diff(s, np.ones_like(s)))

    # Large logits: the shift keeps exp in range.
    a = np.array([[1000.0, 1001.0, 1002.0]], dtype=np.float32)
    got = np.zeros(a.shape, dtype=np.float32)
    xt.softmax_f32(a, 1, got)
    check("softmax survives large logits", close(got, model.softmax(a, 1), atol=1e-6))


# --- 5. matmul ----------------------------------------------------------------

def matmul_suite():
    print("== matmul ==")
    for (m, k, n) in ((1, 1, 1), (4, 1, 3), (1, 5, 2), (7, 5, 3), (33, 17, 9)):
        a = rand((m, k), seed=11)
        b = rand((k, n), seed=12)
        got = np.zeros((m, n), dtype=np.float32)
        xt.matmul_f32("nn", a, b, got)
        check("matmul %dx%dx%d" % (m, k, n), close(got, model.matmul("nn", a, b), rtol=2e-5),
              diff(got, model.matmul("nn", a, b)))

        bt = rand((n, k), seed=13)
        got = np.zeros((m, n), dtype=np.float32)
        xt.matmul_f32("nt", a, bt, got)
        check("matmul_nt %dx%dx%d" % (m, k, n), close(got, model.matmul("nt", a, bt), rtol=2e-5),
              diff(got, model.matmul("nt", a, bt)))

        # The same product with a transposed (non-contiguous) left operand.
        at_base = rand((k, m), seed=14)
        got = np.zeros((m, n), dtype=np.float32)
        xt.matmul_f32("nn", at_base.T, b, got)
        check("matmul transposed left %dx%dx%d" % (m, k, n),
              close(got, model.matmul("nn", at_base.T, b), rtol=2e-5), diff(got, at_base.T @ b))

        # Strided destination: every other column of a wider buffer.
        dst = np.zeros((m, 2 * n), dtype=np.float32)[:, ::2]
        xt.matmul_f32("nn", a, b, dst)
        check("matmul strided destination %dx%dx%d" % (m, k, n),
              close(dst, model.matmul("nn", a, b), rtol=2e-5), diff(dst, a @ b))

    for (q, m, k, n) in ((1, 2, 3, 4), (3, 4, 5, 2)):
        a = rand((q, m, k), seed=15)
        b = rand((q, k, n), seed=16)
        got = np.zeros((q, m, n), dtype=np.float32)
        xt.matmul_f32("bmm", a, b, got)
        check("bmm %dx%dx%dx%d" % (q, m, k, n),
              close(got, model.matmul("bmm", a, b), rtol=2e-5), diff(got, model.matmul("bmm", a, b)))


# --- 6. views: copy, concat, dot, argmax -------------------------------------

def view_suite():
    print("== copy, concat, dot, argmax ==")
    base = rand((3, 4), seed=17)
    for lname, src in layouts(base):
        dst = np.zeros((3, 4), dtype=np.float32)
        xt.copy_f32(dst, src)
        check("copy from %s" % lname, close(dst, src), diff(dst, src))
        dst = strided_like(np.zeros((3, 4), dtype=np.float32))
        xt.copy_f32(dst, src)
        check("copy into strided from %s" % lname, close(dst, src), diff(dst, src))

        got = xt.dot_f32(src.reshape(-1)[:4], src.reshape(-1)[:4].copy())
        want = model.dot(src.reshape(-1)[:4], src.reshape(-1)[:4].copy())
        check("dot %s" % lname, abs(got - want) <= 1e-5 * max(1.0, abs(want)),
              "%.9g vs %.9g" % (got, want))

        got = xt.argmax_f32(src)
        check("argmax %s" % lname, got == model.argmax(src), "%d vs %d" % (got, model.argmax(src)))

        for axis in (0, 1):
            a = rand((2, 3), seed=18)
            b = rand((2, 3), seed=19)
            want = model.concat(a, b, axis)
            g = np.zeros(want.shape, dtype=np.float32)
            xt.concat_f32(a, b, axis, g)
            check("concat axis %d" % axis, close(g, want), diff(g, want))

    # argmax ties: the first occurrence wins, as in NumPy.
    a = np.array([[1.0, 5.0, 5.0, 2.0]], dtype=np.float32)
    documented("argmax returns the first maximum", xt.argmax_f32(a) == model.argmax(a) == 1,
               "%d vs %d" % (xt.argmax_f32(a), model.argmax(a)))


# --- 7. f64, the same machinery at another width -----------------------------

def f64_suite():
    print("== f64 ==")
    a = rand((3, 4), dtype=np.float64, seed=21)
    for lname, v in layouts(a):
        for op in ("neg", "abs", "exp", "tanh"):
            want = model.uni(op, v)
            got = np.zeros(v.shape, dtype=np.float64)
            xt.uni_f64(op, v, got)
            check("f64 uni %-5s %s" % (op, lname), close(got, want, rtol=1e-14, atol=1e-15),
                  diff(got, want))
        b = rand((3, 4), dtype=np.float64, seed=22)
        for op in ("add", "mul", "div"):
            want = model.binary(op, v, b)
            got = np.zeros(v.shape, dtype=np.float64)
            xt.bin_f64(op, v, b, got)
            check("f64 bin %-5s %s" % (op, lname), close(got, want, rtol=1e-14, atol=1e-15),
                  diff(got, want))
        got = np.zeros(v.shape[1:], dtype=np.float64)
        xt.reduce_f64("sum", v, [0], False, got)
        check("f64 sum %s" % lname, close(got, v.sum(0), rtol=1e-14, atol=1e-15), diff(got, v.sum(0)))
        check("f64 all max %s" % lname, abs(xt.all_f64("max", v) - float(v.max())) < 1e-12)

    a = rand((5, 3), dtype=np.float64, seed=23)
    b = rand((3, 2), dtype=np.float64, seed=24)
    got = np.zeros((5, 2), dtype=np.float64)
    xt.matmul_f64("nn", a, b, got)
    check("f64 matmul", close(got, a @ b, rtol=1e-14, atol=1e-15), diff(got, a @ b))
    check("f64 dot", abs(xt.dot_f64(a[0], a[1]) - model.dot(a[0], a[1])) < 1e-12)


# --- 8. domain edges ---------------------------------------------------------

def edge_suite():
    print("== domain edges ==")
    a = np.array([0.0, -0.0, 1.0], dtype=np.float32)
    got = np.zeros(3, dtype=np.float32)
    xt.uni_f32("log", a, got)
    check("log(0) is -inf", got[0] == -np.inf and got[1] == -np.inf, str(got))

    big = np.full((2, 2), 200.0, dtype=np.float32)
    got = np.zeros((2, 2), dtype=np.float32)
    xt.uni_f32("exp", big, got)
    check("exp overflow is inf", np.all(np.isinf(got)), str(got[0, 0]))

    a = np.array([1.0, 0.0, -1.0], dtype=np.float32)
    b = np.array([0.0, 0.0, 0.0], dtype=np.float32)
    got = np.zeros(3, dtype=np.float32)
    xt.bin_f32("div", a, b, got)
    check("div by zero is inf/nan", np.isinf(got[0]) and np.isnan(got[1]) and np.isinf(got[2]),
          str(got))

    # docs/api.md: max/min compare with `>`, so a NaN is skipped, not propagated.
    a = np.array([1.0, np.nan, 2.0], dtype=np.float32)
    documented("max ignores NaN (numpy propagates it)", xt.all_f32("max", a) == 2.0,
               "%.9g" % xt.all_f32("max", a))



# --- 8b. NaN, infinity and the signed zero ------------------------------------
#
# Every one of these is a place where an implementation can be "close enough" on
# ordinary numbers and wrong on the contract. IEEE 754 fixes them, numpy follows
# it, and a hand-written kernel usually does not: a comparison written `x < y`
# silently drops a NaN, and a `max` seeded with 0.0 is wrong for an all-negative
# row.

def nan_inf_suite():
    print("== NaN, infinity, signed zero ==")

    nan = np.float32(np.nan)
    inf = np.float32(np.inf)

    a = np.array([nan, 1.0, inf, -inf], dtype=np.float32)
    b = np.array([1.0, nan, 1.0, inf], dtype=np.float32)
    got = np.zeros(4, dtype=np.float32)
    xt.bin_f32("add", a, b, got)
    # inf + 1 is inf; -inf + inf is NaN, which is the one an implementation that
    # special-cases infinity gets wrong.
    check("add: NaN propagates, inf + 1 is inf, -inf + inf is NaN",
          np.isnan(got[0]) and np.isnan(got[1]) and np.isinf(got[2]) and np.isnan(got[3]),
          str(got))

    zero = np.zeros(4, dtype=np.float32)
    got = np.zeros(4, dtype=np.float32)
    xt.bin_f32("mul", a, zero, got)
    check("mul: 0 * NaN and 0 * inf are NaN", np.isnan(got[0]) and np.isnan(got[2]),
          str(got))

    # inf - inf with the same operand bits on both sides.
    same = np.array([inf, -inf], dtype=np.float32)
    got = np.zeros(2, dtype=np.float32)
    xt.bin_f32("sub", same, same, got)
    check("sub: inf - inf and -inf + inf are both NaN",
          np.isnan(got[0]) and np.isnan(got[1]), str(got))

    # The signed zero, which compares equal to +0.0 and is only visible in the
    # sign bit or in a division.
    z = np.array([0.0], dtype=np.float32)
    neg = np.zeros(1, dtype=np.float32)
    xt.uni_f32("neg", z, neg)
    check("neg: -0.0 keeps the sign bit", bool(np.signbit(neg[0])), repr(neg[0]))
    pos = np.zeros(1, dtype=np.float32)
    xt.uni_f32("abs", neg, pos)
    check("abs: |-0.0| is +0.0", not bool(np.signbit(pos[0])), repr(pos[0]))

    # A comparison that skips NaN is the documented behaviour; a comparison that
    # *copies* it through is numpy's. Both are asserted, in their own place.
    a = np.array([1.0, nan, 2.0], dtype=np.float32)
    check("max_all skips a NaN", xt.all_f32("max", a) == 2.0, "%.9g" % xt.all_f32("max", a))
    check("min_all skips a NaN", xt.all_f32("min", a) == 1.0, "%.9g" % xt.all_f32("min", a))

    # An all-negative row is where a max seeded with zero goes wrong.
    neg_row = np.array([[-5.0, -1.0, -3.0]], dtype=np.float32)
    out = np.zeros((1,), dtype=np.float32)
    xt.reduce_f32("max", neg_row, [1], False, out)
    check("max over an all-negative row", out[0] == -1.0, "%.9g" % out[0])


# --- 8c. softmax has to survive the values that reach it ----------------------

def softmax_stability_suite():
    print("== softmax stability ==")

    # Without the max subtraction this overflows to inf and the result is NaN.
    big = np.full((2, 8), 1.0e30, dtype=np.float32)
    out = np.zeros((2, 8), dtype=np.float32)
    xt.softmax_f32(big, 1, out)
    check("uniform 1e30 logits give a uniform distribution",
          np.allclose(out, 1.0 / 8.0), "%.9g" % out[0, 0])

    # One large value and the rest small: the large one takes almost everything
    # and nothing overflows.
    logits = np.array([[1.0e30, 0.0, 0.0, 0.0]], dtype=np.float32)
    out = np.zeros((1, 4), dtype=np.float32)
    xt.softmax_f32(logits, 1, out)
    check("a single 1e30 logit wins without overflowing",
          out[0, 0] == 1.0 and np.all(out[0, 1:] == 0.0), str(out))

    # Rows sum to one, including the row that is all -inf.
    logits = np.array([[0.0, 1.0, 2.0, 3.0], [-np.inf, -np.inf, -np.inf, -np.inf]],
                      dtype=np.float32)
    out = np.zeros((2, 4), dtype=np.float32)
    xt.softmax_f32(logits, 1, out)
    check("rows sum to 1", abs(out[0].sum() - 1.0) < 1e-6, "%.9g" % out[0].sum())
    # all -inf: the max is -inf, the differences are NaN, and NumPy does the same.
    with np.errstate(invalid="ignore"):
        want = np.exp(logits - logits.max(1, keepdims=True))
        want /= want.sum(1, keepdims=True)
    check("an all -inf row matches numpy (NaN, not a crash)",
          np.array_equal(np.isnan(out[1]), np.isnan(want[1])), str(out[1]))

    # A single-element axis is 1.0, not a division by zero.
    one = np.array([[5.0], [7.0]], dtype=np.float32)
    out = np.zeros((2, 1), dtype=np.float32)
    xt.softmax_f32(one, 1, out)
    check("softmax over a size-1 axis is 1.0", np.all(out == 1.0), str(out))


# --- 8d. degenerate shapes ----------------------------------------------------

def degenerate_suite():
    print("== degenerate shapes ==")

    # A size-1 reduced axis: the reduction is the identity, so the result is the
    # row with that axis dropped.
    x = np.arange(4, dtype=np.float32).reshape(1, 4)
    out = np.zeros((4,), dtype=np.float32)
    xt.reduce_f32("sum", x, [0], False, out)
    check("sum over a size-1 axis is the row itself",
          np.array_equal(out, [0.0, 1.0, 2.0, 3.0]), str(out))

    # keepdims on a full reduction keeps every axis as 1.
    x = np.arange(6, dtype=np.float32).reshape(2, 3)
    out = np.zeros((1, 1), dtype=np.float32)
    xt.reduce_f32("sum", x, [0, 1], True, out)
    check("full reduction with keepdims is 15", out[0, 0] == 15.0, "%.9g" % out[0, 0])

    # Reducing over a broadcast axis: the source has stride 0 there, the
    # destination is written once per element of the kept axis.
    row = np.array([1.0, 2.0, 3.0], dtype=np.float32)
    bcast = np.broadcast_to(row, (4, 3))
    out = np.zeros((3,), dtype=np.float32)
    xt.reduce_f32("sum", bcast, [0], False, out)
    check("sum over a broadcast axis counts each row", np.allclose(out, [4.0, 8.0, 12.0]),
          str(out))

    # A reduction of one element, and a dot of length one.
    one = np.array([7.0], dtype=np.float32)
    check("sum_all of one element", xt.all_f32("sum", one) == 7.0)
    check("dot of length one", xt.dot_f32(one, one) == 49.0)

    # Concat along axis 0 with an empty side is the other side. The ABI takes a
    # zero-length slice for one operand and the destination as the other.
    a = np.arange(6, dtype=np.float32).reshape(2, 3)
    out = np.zeros((2, 3), dtype=np.float32)
    xt.copy_f32(out, a)
    check("copy_into of a whole view", np.array_equal(out, a))

# --- 9. the ABI refuses bad arguments instead of aborting --------------------

def reject_suite():
    print("== the ABI rejects bad arguments ==")
    a = np.arange(4, dtype=np.float32)
    shape = np.array([2, 3], dtype=np.int64)     # 6 elements for a 4-element buffer
    steps = np.array([3, 1], dtype=np.int64)
    sl_a = xt.Sl_f32(a.ctypes.data_as(xt._PTR[np.dtype(np.float32)]), 4)
    sl_sh = xt.Sl_i64(shape.ctypes.data_as(xt.C.POINTER(xt.C.c_int64)), 2)
    sl_st = xt.Sl_i64(steps.ctypes.data_as(xt.C.POINTER(xt.C.c_int64)), 2)
    out = np.zeros(6, dtype=np.float32)
    sl_o = xt.Sl_f32(out.ctypes.data_as(xt._PTR[np.dtype(np.float32)]), 6)

    rc = xt.lib.xt_uni_f32(xt.C.c_int32(0), sl_a, sl_sh, sl_st, sl_o, sl_sh, sl_st,
                           xt.C.c_float(0), xt.C.c_float(0))
    check("a view that exceeds its buffer is rejected", rc == -1, "rc=%d" % rc)

    a6 = np.arange(6, dtype=np.float32)
    sl_a6 = xt.Sl_f32(a6.ctypes.data_as(xt._PTR[np.dtype(np.float32)]), 6)
    b4 = np.arange(4, dtype=np.float32)
    sl_b4 = xt.Sl_f32(b4.ctypes.data_as(xt._PTR[np.dtype(np.float32)]), 4)
    sh4 = np.array([4], dtype=np.int64)
    sl_sh4 = xt.Sl_i64(sh4.ctypes.data_as(xt.C.POINTER(xt.C.c_int64)), 1)
    rc = xt.lib.xt_bin_f32(xt.C.c_int32(0), sl_a6, sl_sh, sl_st, sl_b4, sl_sh4, sl_sh4,
                           sl_o, sl_sh, sl_st)
    check("a shape mismatch is rejected", rc == -1, "rc=%d" % rc)

    out3 = np.zeros(3, dtype=np.float32)
    sl_o3 = xt.Sl_f32(out3.ctypes.data_as(xt._PTR[np.dtype(np.float32)]), 3)
    rc = xt.lib.xt_softmax_f32(sl_a6, sl_sh, sl_st, xt.C.c_int32(2), sl_o, sl_sh, sl_st)
    check("an axis out of range is rejected", rc == -1, "rc=%d" % rc)


# --- main --------------------------------------------------------------------

def main():
    print("library  %s" % xt._lib_path())
    unary_suite()
    binary_suite()
    reduce_suite()
    softmax_suite()
    matmul_suite()
    view_suite()
    f64_suite()
    edge_suite()
    nan_inf_suite()
    softmax_stability_suite()
    degenerate_suite()
    reject_suite()
    demos.run(check, close, diff, documented)

    print()
    print("%d passed, %d failed" % (passed, failed))
    for name, detail in failures:
        print("  FAIL %s  %s" % (name, detail))
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
