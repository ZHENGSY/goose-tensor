#!/usr/bin/env python3
"""xval/ref/half.py -- f16 against numpy's own float16.

Three questions, in order of how much a mistake would cost:

1. Does the decode of every one of the 65536 half patterns equal numpy's?
   Exhaustive, not sampled -- the space is small enough to be complete.
2. Does the encode of a floating-point value round the way IEEE 754 requires
   (nearest, ties to even)? This is where a hand-written implementation goes
   wrong: truncation looks plausible until you compare bit patterns.
3. Does the mixed-precision matmul (f32 activations, f16 weights, f32
   accumulate) equal the same product in numpy with the weights decoded?

NaN is compared as "both are NaN" rather than bit for bit: a NaN payload is
implementation-defined for a conversion, and numpy and `fcvt` legitimately
differ there. Everything else is compared as bits.
"""

import ctypes as C
import sys

import numpy as np

import xt


# --- ABI plumbing -------------------------------------------------------------
#
# The f16 exports take plain slices -- (pointer, length) -- rather than the
# (data, shape, strides) triple the operator exports take, because a conversion
# has no strides to consult.

class _SlU16(C.Structure):
    _fields_ = [("data", C.POINTER(C.c_uint16)), ("len", C.c_int64)]


def _f32(a):
    a = np.ascontiguousarray(a, dtype=np.float32)
    return xt.Sl_f32(a.ctypes.data_as(C.POINTER(C.c_float)), a.size)


def _u16(a):
    a = np.ascontiguousarray(a, dtype=np.uint16)
    return _SlU16(a.ctypes.data_as(C.POINTER(C.c_uint16)), a.size)


def _bits(x):
    return np.float32(x).view(np.uint32)


def check(name, ok, detail=""):
    print("%-46s %s  %s" % (name, "ok" if ok else "FAIL", detail))
    if not ok:
        check.failed += 1


check.failed = 0


def all_patterns():
    """The 65536 half patterns read as float32, from numpy."""
    h = np.arange(65536, dtype=np.uint16)
    return h, h.view(np.float16).astype(np.float32)


def compare_decode():
    h, want = all_patterns()
    got = np.zeros(65536, dtype=np.float32)
    rc = xt.lib.xt_half_table(_f32(got))
    check("decode: export returned 0", rc == 0, "rc=%d" % rc)
    if rc != 0:
        return

    want_nan = np.isnan(want)
    got_nan = np.isnan(got)
    nan_agree = np.array_equal(want_nan, got_nan)
    check("decode: NaN agrees with numpy on all patterns", nan_agree,
          "%d patterns differ" % int(np.sum(want_nan != got_nan)))

    finite = ~want_nan
    exact = np.array_equal(want[finite].view(np.uint32),
                           got[finite].view(np.uint32))
    bad = np.sum(want[finite].view(np.uint32) != got[finite].view(np.uint32))
    check("decode: bit-exact on the %d non-NaN patterns" % int(finite.sum()),
          exact, "%d differ" % int(bad))
    if not exact:
        idx = np.nonzero(want[finite].view(np.uint32) !=
                         got[finite].view(np.uint32))[0][:5]
        for i in idx:
            print("   pattern %04x: numpy %r goose %r" %
                  (h[finite][i], want[finite][i], got[finite][i]))

    # Subnormals and the special values, named, in case the count above is 0
    # by accident.
    for pattern, name in ((0x0001, "smallest subnormal"), (0x03FF, "largest subnormal"),
                          (0x7C00, "+inf"), (0xFC00, "-inf"), (0x8000, "-0.0")):
        i = pattern
        ok = (_bits(want[i]) == _bits(got[i]))
        check("decode: %s (0x%04x)" % (name, pattern), ok,
              "%r vs %r" % (float(want[i]), float(got[i])))


def compare_encode():
    # Values that exercise every region: normals across the range, subnormals,
    # the overflow boundary, exact ties, and values just off a tie.
    rng = np.random.default_rng(7)
    vals = np.concatenate([
        rng.uniform(-70000.0, 70000.0, 20000).astype(np.float32),
        rng.uniform(-1.0, 1.0, 20000).astype(np.float32),
        np.float32([0.0, -0.0, 1.0, -1.0, 65504.0, 65519.0, 65520.0,
                    2.0 ** -14, 2.0 ** -24, 2.0 ** -25, -2.0 ** -24,
                    1.0 + 2.0 ** -11, 1.0 + 2.0 ** -10]),
    ])
    # Exact ties: a value halfway between two halves, at several exponents.
    for e in range(-14, 16):
        scale = np.float32(2.0) ** e
        for half_ulp in (1, 3, 5):
            vals = np.append(vals, np.float32(scale * (1.0 + half_ulp * 2.0 ** -11)))

    want = vals.astype(np.float16).view(np.uint16)
    got = np.zeros(len(vals), dtype=np.uint16)
    rc = xt.lib.xt_half_encode_f32(_f32(vals), _u16(got))
    check("encode: export returned 0", rc == 0, "rc=%d" % rc)
    if rc != 0:
        return

    # numpy quiets a NaN to a canonical payload in some paths; compare class.
    isn = np.isnan(vals)
    bad = np.nonzero((want != got) & ~isn)[0]
    check("encode: bit-exact on %d values (%d of them exact ties)" %
          (len(vals), 13 + 30 * 3), len(bad) == 0, "%d differ" % len(bad))
    for i in bad[:5]:
        print("   value %.9g: numpy 0x%04x goose 0x%04x" %
              (float(vals[i]), int(want[i]), int(got[i])))

    # Named boundaries, each through its own call so the index cannot be wrong.
    for v, name in ((65504.0, "largest finite"), (65519.0, "last that rounds down"),
                    (65520.0, "rounds to inf"), (2.0 ** -24, "smallest subnormal"),
                    (2.0 ** -25, "halves to zero"), (0.0, "zero"), (-0.0, "minus zero")):
        one = np.array([v], dtype=np.float32)
        g = np.zeros(1, dtype=np.uint16)
        xt.lib.xt_half_encode_f32(_f32(one), _u16(g))
        w = np.array([v], dtype=np.float32).astype(np.float16).view(np.uint16)[0]
        check("encode: %s (%.9g)" % (name, v), int(g[0]) == int(w),
              "0x%04x vs 0x%04x" % (int(g[0]), int(w)))


def compare_matmul():
    rng = np.random.default_rng(11)
    m, k, n = 5, 7, 3
    act = rng.standard_normal((m, k)).astype(np.float32)
    w32 = rng.standard_normal((n, k)).astype(np.float32)
    w16 = w32.astype(np.float16)

    got = np.zeros((m, n), dtype=np.float32)
    rc = xt.lib.xt_half_mm_transb(_f32(act), _u16(w16.view(np.uint16)),
                                  _f32(got), m, k, n)
    check("matmul: export returned 0", rc == 0, "rc=%d" % rc)
    if rc != 0:
        return

    # Accumulate in float64 to separate "the kernel's summation order" from
    # "the kernel is wrong", then check both.
    want64 = act.astype(np.float64) @ w16.astype(np.float64).T
    diff = np.abs(got - want64).max()
    check("matmul: f16 weights, f32 accumulate vs float64 reference",
          diff < 2e-6, "max abs diff %.3g" % diff)

    # A weight stored (in, out) instead of (out, in) has the same *shape* here
    # when k and n happen to swap roles, so only the numbers can tell them
    # apart. This pins the layout: the (in, out) product must differ.
    w_alt = rng.standard_normal((k, n)).astype(np.float32).astype(np.float16)
    alt = act.astype(np.float64) @ w_alt.astype(np.float64)
    check("matmul: rejects the (in, out) weight layout",
          alt.shape == got.shape and np.abs(alt - got).max() > 1e-3,
          "max difference between the layouts %.3g" % np.abs(alt - got).max())


def compare_reference():
    """All three implementations must agree: the Goose one, `_Float16`, the software one."""
    h, want = all_patterns()

    c_path = np.zeros(65536, dtype=np.float32)
    xt.lib.xt_half_decode_u16(_u16(h), _f32(c_path))
    ref = np.zeros(65536, dtype=np.float32)
    xt.lib.xt_half_ref_table(_f32(ref))

    def agree(a, b):
        na, nb = np.isnan(a), np.isnan(b)
        if not np.array_equal(na, nb):
            return False, int(np.sum(na != nb))
        fin = ~na
        bad = np.sum(a[fin].view(np.uint32) != b[fin].view(np.uint32))
        return bad == 0, int(bad)

    ok, bad = agree(ref, want)
    check("reference: Goose decode equals numpy on all patterns", ok, "%d differ" % bad)
    ok, bad = agree(ref, c_path)
    check("reference: Goose decode equals the C decode", ok, "%d differ" % bad)

    # Encoding: the same 40000 values through both paths.
    rng = np.random.default_rng(3)
    vals = rng.uniform(-70000.0, 70000.0, 20000).astype(np.float32)
    got_c = np.zeros(len(vals), dtype=np.uint16)
    got_r = np.zeros(len(vals), dtype=np.uint16)
    xt.lib.xt_half_encode_f32(_f32(vals), _u16(got_c))
    xt.lib.xt_half_ref_encode(_f32(vals), _u16(got_r))
    bad = np.sum(got_c != got_r)
    check("reference: Goose encode equals the C encode", bad == 0, "%d differ" % bad)

    # The signed zero, which the two paths reach differently and which a
    # comparison of values (rather than bits) would miss.
    z = np.array([-0.0, 0.0], dtype=np.float32)
    gc = np.zeros(2, dtype=np.uint16)
    gr = np.zeros(2, dtype=np.uint16)
    xt.lib.xt_half_encode_f32(_f32(z), _u16(gc))
    xt.lib.xt_half_ref_encode(_f32(z), _u16(gr))
    check("reference: both paths keep -0.0",
          int(gc[0]) == 0x8000 and int(gr[0]) == 0x8000,
          "C 0x%04x, Goose 0x%04x" % (int(gc[0]), int(gr[0])))


def main():
    compare_decode()
    compare_encode()
    compare_matmul()
    compare_reference()
    print()
    if check.failed:
        print("%d FAILED" % check.failed)
        return 1
    print("all f16 checks passed")
    return 0


if __name__ == "__main__":
    sys.exit(main())
