// tensor/kernels.goose -- flat-slice kernels: the innermost loop of every
// operator, written once, over `T[:]` with no shape or stride arithmetic.
//
// Two properties matter here.
//
// `checkfree` is a compiler-checked promise that no bounds check survives in
// the body. Each kernel states its length precondition once with `assert`, and
// the loops then index without a check per element. This is why the kernels take
// slices rather than views: a slice carries the length the promise needs.
//
// Elementwise kernels are `simd`, so the backend builds one copy per supported
// instruction-set level. Reduction kernels are not: `simd` lets the backend use
// FMA where the target has it, which changes the low bits of a sum. A reduction
// keeps the plain build so that a result depends on the element order and not on
// the machine's ISA. Elementwise arithmetic is unaffected (a single `a * b` has
// nothing to contract).
//
// The kernels are public: a caller with a flat buffer can use them directly,
// and they are the seam a C or hand-written vector implementation replaces
// without touching the view layer.
//
// Every read-only parameter is `const T[:]`. That is what lets a layer built on
// this package call a kernel with a slice out of a `const` value -- a mutable
// `T[:]` parameter cannot be filled from one. A `const T[:]` parameter still
// accepts a mutable slice, so no caller is restricted by it.

namespace tensor;

import std;

// --- elementwise binary ------------------------------------------------------

checkfree simd fn add_k<T>(dst: T[:], a: const T[:], b: const T[:]) {
    assert(dst.len == a.len);
    assert(a.len == b.len);
    for i in dst.len { dst[i] = a[i] + b[i]; }
}

checkfree simd fn sub_k<T>(dst: T[:], a: const T[:], b: const T[:]) {
    assert(dst.len == a.len);
    assert(a.len == b.len);
    for i in dst.len { dst[i] = a[i] - b[i]; }
}

checkfree simd fn mul_k<T>(dst: T[:], a: const T[:], b: const T[:]) {
    assert(dst.len == a.len);
    assert(a.len == b.len);
    for i in dst.len { dst[i] = a[i] * b[i]; }
}

checkfree simd fn div_k<T>(dst: T[:], a: const T[:], b: const T[:]) {
    assert(dst.len == a.len);
    assert(a.len == b.len);
    for i in dst.len { dst[i] = a[i] / b[i]; }
}

checkfree simd fn maximum_k<T>(dst: T[:], a: const T[:], b: const T[:]) {
    assert(dst.len == a.len);
    assert(a.len == b.len);
    for i in dst.len {
        let x = a[i];
        let y = b[i];
        dst[i] = if x > y { x } else { y };
    }
}

checkfree simd fn minimum_k<T>(dst: T[:], a: const T[:], b: const T[:]) {
    assert(dst.len == a.len);
    assert(a.len == b.len);
    for i in dst.len {
        let x = a[i];
        let y = b[i];
        dst[i] = if x < y { x } else { y };
    }
}

// --- elementwise unary, scalar, and in-place ---------------------------------

checkfree simd fn fill_k<T>(dst: T[:], v: T) {
    for i in dst.len { dst[i] = v; }
}

checkfree simd fn copy_k<T>(dst: T[:], src: const T[:]) {
    assert(dst.len == src.len);
    for i in dst.len { dst[i] = src[i]; }
}

checkfree simd fn neg_k<T>(dst: T[:], a: const T[:]) {
    assert(dst.len == a.len);
    for i in dst.len { dst[i] = -a[i]; }
}

checkfree simd fn abs_k<T>(dst: T[:], a: const T[:]) {
    assert(dst.len == a.len);
    for i in dst.len { dst[i] = abs(a[i]); }
}

checkfree simd fn add_scalar_k<T>(dst: T[:], a: const T[:], s: T) {
    assert(dst.len == a.len);
    for i in dst.len { dst[i] = a[i] + s; }
}

checkfree simd fn sub_scalar_k<T>(dst: T[:], a: const T[:], s: T) {
    assert(dst.len == a.len);
    for i in dst.len { dst[i] = a[i] - s; }
}

checkfree simd fn mul_scalar_k<T>(dst: T[:], a: const T[:], s: T) {
    assert(dst.len == a.len);
    for i in dst.len { dst[i] = a[i] * s; }
}

checkfree simd fn div_scalar_k<T>(dst: T[:], a: const T[:], s: T) {
    assert(dst.len == a.len);
    for i in dst.len { dst[i] = a[i] / s; }
}

checkfree simd fn max_scalar_k<T>(dst: T[:], a: const T[:], s: T) {
    assert(dst.len == a.len);
    for i in dst.len {
        let x = a[i];
        dst[i] = if x > s { x } else { s };
    }
}

checkfree simd fn min_scalar_k<T>(dst: T[:], a: const T[:], s: T) {
    assert(dst.len == a.len);
    for i in dst.len {
        let x = a[i];
        dst[i] = if x < s { x } else { s };
    }
}

checkfree simd fn clamp_k<T>(dst: T[:], a: const T[:], lo: T, hi: T) {
    assert(dst.len == a.len);
    for i in dst.len {
        let x = a[i];
        dst[i] = if x < lo { lo } else if x > hi { hi } else { x };
    }
}

// dst += alpha * x, in place: the update at the base of every accumulation loop.
checkfree simd fn axpy_k<T>(dst: T[:], x: const T[:], alpha: T) {
    assert(dst.len == x.len);
    for i in dst.len { dst[i] += x[i] * alpha; }
}

// --- reductions --------------------------------------------------------------

// Four accumulators, fixed tree: the C compiler can vectorize the body, and the
// summation order is a function of the length alone, so a result is reproducible
// run to run. `sum_k` stays sequential; `dot` is the hot path and is not.
//
// The loop condition is `i + 3 < n`, not `i < n / 4 * 4`: `checkfree` proves a
// bounds check away only from a fact it can see, and the condition states
// exactly the fact the four loads need.
checkfree fn dot_k<T>(a: const T[:], b: const T[:]) -> T {
    assert(a.len == b.len);
    let n = a.len;
    var s0 = default<T>();
    var s1 = default<T>();
    var s2 = default<T>();
    var s3 = default<T>();
    var i: i64 = 0;
    while i + 3 < n {
        s0 += a[i] * b[i];
        s1 += a[i + 1] * b[i + 1];
        s2 += a[i + 2] * b[i + 2];
        s3 += a[i + 3] * b[i + 3];
        i += 4;
    }
    while i < n {
        s0 += a[i] * b[i];
        i += 1;
    }
    return (s0 + s1) + (s2 + s3);
}

// Four accumulators over four fixed streams: one dependency chain per stream,
// so the adds do not serialise into one add every four cycles. The tree is
// fixed, so the sum is a function of the length alone and reproduces run to run.
checkfree fn sum_k<T>(a: const T[:]) -> T {
    let n = a.len;
    var s0 = default<T>();
    var s1 = default<T>();
    var s2 = default<T>();
    var s3 = default<T>();
    var i: i64 = 0;
    while i + 3 < n {
        s0 += a[i];
        s1 += a[i + 1];
        s2 += a[i + 2];
        s3 += a[i + 3];
        i += 4;
    }
    while i < n {
        s0 += a[i];
        i += 1;
    }
    return (s0 + s1) + (s2 + s3);
}

// The same four-way split for max and min. Unlike the sums, no reassociation
// can change a max, so this is exact and needs no caveat.
checkfree fn max_k<T>(a: const T[:]) -> T {
    assert(a.len > 0);
    let n = a.len;
    var m0 = a[0];
    var m1 = a[0];
    var m2 = a[0];
    var m3 = a[0];
    var i: i64 = 0;
    while i + 3 < n {
        let x0 = a[i];
        let x1 = a[i + 1];
        let x2 = a[i + 2];
        let x3 = a[i + 3];
        if x0 > m0 { m0 = x0; }
        if x1 > m1 { m1 = x1; }
        if x2 > m2 { m2 = x2; }
        if x3 > m3 { m3 = x3; }
        i += 4;
    }
    while i < n {
        let x = a[i];
        if x > m0 { m0 = x; }
        i += 1;
    }
    if m1 > m0 { m0 = m1; }
    if m2 > m0 { m0 = m2; }
    if m3 > m0 { m0 = m3; }
    return m0;
}

checkfree fn min_k<T>(a: const T[:]) -> T {
    assert(a.len > 0);
    let n = a.len;
    var m0 = a[0];
    var m1 = a[0];
    var m2 = a[0];
    var m3 = a[0];
    var i: i64 = 0;
    while i + 3 < n {
        let x0 = a[i];
        let x1 = a[i + 1];
        let x2 = a[i + 2];
        let x3 = a[i + 3];
        if x0 < m0 { m0 = x0; }
        if x1 < m1 { m1 = x1; }
        if x2 < m2 { m2 = x2; }
        if x3 < m3 { m3 = x3; }
        i += 4;
    }
    while i < n {
        let x = a[i];
        if x < m0 { m0 = x; }
        i += 1;
    }
    if m1 < m0 { m0 = m1; }
    if m2 < m0 { m0 = m2; }
    if m3 < m0 { m0 = m3; }
    return m0;
}

// Index of the largest element; the first one wins on a tie.
checkfree fn argmax_k<T>(a: const T[:]) -> i64 {
    assert(a.len > 0);
    var best: i64 = 0;
    var m = a[0];
    for i in 1..a.len {
        let x = a[i];
        if x > m {
            m = x;
            best = i;
        }
    }
    return best;
}
