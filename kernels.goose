// kernels.goose -- flat-slice kernels: the innermost loop of every
// operator, written once, over `T[:]` with no shape or stride arithmetic.
//
// Two layers, and the split is the point.
//
// `*_k` is the entry point the operators call. It states the precondition and
// hands the loop to `*_run`.
//
// `*_run` has a concrete overload for f32 and for f64 in `simd.goose`, which
// calls the hand-written vector kernel in `include/simd.h`; and a generic
// fallback here, in plain Goose, for every other element type. Goose
// monomorphises before overload resolution, so the choice is made at compile
// time from `T` alone: nothing is tested at run time and there is no vtable.
//
// The fallbacks are also the reference implementations. `tests/simd_check.c`
// compares the C kernels with an exact copy of these loops, bit for bit, so a
// "faster" path cannot quietly mean a different answer.
//
// Why the elementwise kernels are no longer `simd`: that qualifier makes the
// backend emit one copy of a function body per instruction set, but the body
// stays scalar C, and what makes it fast is the loop vectoriser. That works for
// a map and not for a reduction with a fixed summation tree, and on arm64 Goose
// emits no per-ISA copies at all. The explicit kernels replace it.
//
// `checkfree` stays on the fallbacks: each states its length precondition once
// with `assert`, and the loops then index without a check per element. This is
// why the kernels take slices rather than views -- a slice carries the length
// the promise needs. The `*_k` entries keep the `assert` too, so a caller that
// violates a precondition still aborts with the operation's name whether the
// element type is f32 or i32.
//
// Every read-only parameter is `const T[:]`. That is what lets a layer built on
// this package call a kernel with a slice out of a `const` value -- a mutable
// `T[:]` parameter cannot be filled from one. A `const T[:]` parameter still
// accepts a mutable slice, so no caller is restricted by it.

namespace tensor;

import std;
import vecops;

// --- elementwise binary ------------------------------------------------------

fn add_k<T>(dst: T[:], a: const T[:], b: const T[:]) {
    assert(dst.len == a.len);
    assert(a.len == b.len);
    add_run(dst, a, b);
}

checkfree fn add_run<T>(dst: T[:], a: const T[:], b: const T[:]) {
    assert(dst.len == a.len);
    assert(a.len == b.len);
    for i in dst.len { dst[i] = a[i] + b[i]; }
}

fn sub_k<T>(dst: T[:], a: const T[:], b: const T[:]) {
    assert(dst.len == a.len);
    assert(a.len == b.len);
    sub_run(dst, a, b);
}

checkfree fn sub_run<T>(dst: T[:], a: const T[:], b: const T[:]) {
    assert(dst.len == a.len);
    assert(a.len == b.len);
    for i in dst.len { dst[i] = a[i] - b[i]; }
}

fn mul_k<T>(dst: T[:], a: const T[:], b: const T[:]) {
    assert(dst.len == a.len);
    assert(a.len == b.len);
    mul_run(dst, a, b);
}

checkfree fn mul_run<T>(dst: T[:], a: const T[:], b: const T[:]) {
    assert(dst.len == a.len);
    assert(a.len == b.len);
    for i in dst.len { dst[i] = a[i] * b[i]; }
}

fn div_k<T>(dst: T[:], a: const T[:], b: const T[:]) {
    assert(dst.len == a.len);
    assert(a.len == b.len);
    div_run(dst, a, b);
}

checkfree fn div_run<T>(dst: T[:], a: const T[:], b: const T[:]) {
    assert(dst.len == a.len);
    assert(a.len == b.len);
    for i in dst.len { dst[i] = a[i] / b[i]; }
}

// `if x > y { x } else { y }` -- not `max`. An unordered compare is false, so a
// NaN operand keeps the right-hand one, and both the C kernel and the fallback
// reproduce that rather than a hardware MAXPS.
fn maximum_k<T>(dst: T[:], a: const T[:], b: const T[:]) {
    assert(dst.len == a.len);
    assert(a.len == b.len);
    maximum_run(dst, a, b);
}

checkfree fn maximum_run<T>(dst: T[:], a: const T[:], b: const T[:]) {
    assert(dst.len == a.len);
    assert(a.len == b.len);
    for i in dst.len {
        let x = a[i];
        let y = b[i];
        dst[i] = if x > y { x } else { y };
    }
}

fn minimum_k<T>(dst: T[:], a: const T[:], b: const T[:]) {
    assert(dst.len == a.len);
    assert(a.len == b.len);
    minimum_run(dst, a, b);
}

checkfree fn minimum_run<T>(dst: T[:], a: const T[:], b: const T[:]) {
    assert(dst.len == a.len);
    assert(a.len == b.len);
    for i in dst.len {
        let x = a[i];
        let y = b[i];
        dst[i] = if x < y { x } else { y };
    }
}

// --- elementwise unary, scalar, and in-place ---------------------------------

fn fill_k<T>(dst: T[:], v: T) {
    fill_run(dst, v);
}

checkfree fn fill_run<T>(dst: T[:], v: T) {
    for i in dst.len { dst[i] = v; }
}

fn copy_k<T>(dst: T[:], src: const T[:]) {
    assert(dst.len == src.len);
    copy_run(dst, src);
}

checkfree fn copy_run<T>(dst: T[:], src: const T[:]) {
    assert(dst.len == src.len);
    for i in dst.len { dst[i] = src[i]; }
}

fn neg_k<T>(dst: T[:], a: const T[:]) {
    assert(dst.len == a.len);
    neg_run(dst, a);
}

checkfree fn neg_run<T>(dst: T[:], a: const T[:]) {
    assert(dst.len == a.len);
    for i in dst.len { dst[i] = -a[i]; }
}

fn abs_k<T>(dst: T[:], a: const T[:]) {
    assert(dst.len == a.len);
    abs_run(dst, a);
}

checkfree fn abs_run<T>(dst: T[:], a: const T[:]) {
    assert(dst.len == a.len);
    for i in dst.len { dst[i] = abs(a[i]); }
}

fn add_scalar_k<T>(dst: T[:], a: const T[:], s: T) {
    assert(dst.len == a.len);
    add_scalar_run(dst, a, s);
}

checkfree fn add_scalar_run<T>(dst: T[:], a: const T[:], s: T) {
    assert(dst.len == a.len);
    for i in dst.len { dst[i] = a[i] + s; }
}

fn sub_scalar_k<T>(dst: T[:], a: const T[:], s: T) {
    assert(dst.len == a.len);
    sub_scalar_run(dst, a, s);
}

checkfree fn sub_scalar_run<T>(dst: T[:], a: const T[:], s: T) {
    assert(dst.len == a.len);
    for i in dst.len { dst[i] = a[i] - s; }
}

fn mul_scalar_k<T>(dst: T[:], a: const T[:], s: T) {
    assert(dst.len == a.len);
    mul_scalar_run(dst, a, s);
}

checkfree fn mul_scalar_run<T>(dst: T[:], a: const T[:], s: T) {
    assert(dst.len == a.len);
    for i in dst.len { dst[i] = a[i] * s; }
}

fn div_scalar_k<T>(dst: T[:], a: const T[:], s: T) {
    assert(dst.len == a.len);
    div_scalar_run(dst, a, s);
}

checkfree fn div_scalar_run<T>(dst: T[:], a: const T[:], s: T) {
    assert(dst.len == a.len);
    for i in dst.len { dst[i] = a[i] / s; }
}

fn max_scalar_k<T>(dst: T[:], a: const T[:], s: T) {
    assert(dst.len == a.len);
    max_scalar_run(dst, a, s);
}

checkfree fn max_scalar_run<T>(dst: T[:], a: const T[:], s: T) {
    assert(dst.len == a.len);
    for i in dst.len {
        let x = a[i];
        dst[i] = if x > s { x } else { s };
    }
}

fn min_scalar_k<T>(dst: T[:], a: const T[:], s: T) {
    assert(dst.len == a.len);
    min_scalar_run(dst, a, s);
}

checkfree fn min_scalar_run<T>(dst: T[:], a: const T[:], s: T) {
    assert(dst.len == a.len);
    for i in dst.len {
        let x = a[i];
        dst[i] = if x < s { x } else { s };
    }
}

fn clamp_k<T>(dst: T[:], a: const T[:], lo: T, hi: T) {
    assert(dst.len == a.len);
    clamp_run(dst, a, lo, hi);
}

checkfree fn clamp_run<T>(dst: T[:], a: const T[:], lo: T, hi: T) {
    assert(dst.len == a.len);
    for i in dst.len {
        let x = a[i];
        dst[i] = if x < lo { lo } else if x > hi { hi } else { x };
    }
}

// dst += alpha * x, in place: the update at the base of every accumulation loop.
fn axpy_k<T>(dst: T[:], x: const T[:], alpha: T) {
    assert(dst.len == x.len);
    axpy_run(dst, x, alpha);
}

checkfree fn axpy_run<T>(dst: T[:], x: const T[:], alpha: T) {
    assert(dst.len == x.len);
    for i in dst.len { dst[i] += x[i] * alpha; }
}

// --- reductions --------------------------------------------------------------

// Four accumulators, fixed tree: one dependency chain per stream, and the
// summation order is a function of the length alone, so a result is reproducible
// run to run and the same on every ISA the C kernels cover. `sum_k` stays
// sequential; `dot` is the hot path and is not.
//
// The loop condition is `i + 3 < n`, not `i < n / 4 * 4`: `checkfree` proves a
// bounds check away only from a fact it can see, and the condition states
// exactly the fact the four loads need.
fn dot_k<T>(a: const T[:], b: const T[:]) -> T {
    assert(a.len == b.len);
    return dot_run(a, b);
}

checkfree fn dot_run<T>(a: const T[:], b: const T[:]) -> T {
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

fn sum_k<T>(a: const T[:]) -> T {
    return sum_run(a);
}

checkfree fn sum_run<T>(a: const T[:]) -> T {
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
fn max_k<T>(a: const T[:]) -> T {
    assert(a.len > 0);
    return max_run(a);
}

checkfree fn max_run<T>(a: const T[:]) -> T {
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

fn min_k<T>(a: const T[:]) -> T {
    assert(a.len > 0);
    return min_run(a);
}

checkfree fn min_run<T>(a: const T[:]) -> T {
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

// Index of the largest element; the first one wins on a tie. Scalar only: the
// result is an index, and a vector kernel would have to reduce (value, index)
// pairs, which is more machinery than the operator is worth.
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

// --- transcendental ----------------------------------------------------------
//
// A libm call per element, so the body is scalar whichever path runs it. These
// exist because the address arithmetic is what costs: `at_linear` is two O(rank)
// divisions per element, and on a contiguous 1024x1024 that was 3.8x the work of
// `exp` and 21x the work of `sqrt`. The kernels remove it; they do not vectorise.

checkfree fn sqrt_k<T>(dst: T[:], a: const T[:]) {
    assert(dst.len == a.len);
    for i in a.len { dst[i] = sqrt(a[i]); }
}

checkfree fn exp_k<T>(dst: T[:], a: const T[:]) {
    assert(dst.len == a.len);
    for i in a.len { dst[i] = exp(a[i]); }
}

checkfree fn log_k<T>(dst: T[:], a: const T[:]) {
    assert(dst.len == a.len);
    for i in a.len { dst[i] = log(a[i]); }
}

checkfree fn tanh_k<T>(dst: T[:], a: const T[:]) {
    assert(dst.len == a.len);
    for i in a.len { dst[i] = tanh(a[i]); }
}

// `linear`: a projection fused with its bias. The dot is `dot_k`, so one row is
// the same quantity `matmul_transb` computes, and the bias is one add after it.
fn linear_flat_k<T>(dst: T[:], a: const T[:], b: const T[:], bias: const T[:],
                    m: i64, k: i64, n: i64) {
    assert(dst.len == m * n);
    assert(a.len == m * k);
    assert(b.len == n * k);
    assert(bias.len == n);
    for i in m {
        let abase = i * k;
        let dbase = i * n;
        let arow = a[abase..abase + k];
        for j in n {
            let bbase = j * k;
            dst[dbase + j] = dot_k(arow, b[bbase..bbase + k]) + bias[j];
        }
    }
}
