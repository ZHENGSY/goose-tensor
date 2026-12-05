// ops.goose -- elementwise operators over views.
//
// Operators require exactly equal shapes and never broadcast implicitly:
// broadcast is a view transform (`broadcast_to`), kept separate from the loop
// so the contiguous case stays a flat pass. Destination-passing only; the
// library has no storage to return a new tensor from.
//
// Three paths per operator, in descending speed:
//
//   1. all three views contiguous          one `checkfree` kernel over the whole
//                                          element count
//   2. the last axis unit-stride           one kernel call per run, which is the
//                                          row of a row-major view; a broadcast
//                                          bias lands here
//   3. anything else                       one strided reference loop per run
//
// The run split exists because path 3 costs a multiply and two bounds checks per
// element, and a bias broadcast through it measured 50x slower than the flat
// kernel. Path 2 restores the flat loop for the common shapes while keeping one
// implementation of each operator.

namespace tensor;

import std;
import math;
import core;
import views;
import kernels;

fn same_shape<T>(a: View<T>, b: View<T>) -> bool {
    if a.rank != b.rank { return false; }
    for i in a.rank {
        if a.shape[i] != b.shape[i] { return false; }
    }
    return true;
}

fn three_same<T>(dst: View<T>, a: View<T>, b: View<T>) -> bool {
    return same_shape(dst, a) && same_shape(a, b);
}

fn flat<T>(v: View<T>, n: i64) -> T[:] {
    if v.data.len < n {
        fail(str("view spans ", v.data.len, " elements, needs ", n));
    }
    return v.data[..n];
}

// Base offsets of run `o` over the axes before the last one.
struct Run {
    dd: i64,
    da: i64,
    db: i64,
}

fn run_base<T>(dst: View<T>, a: View<T>, b: View<T>, o: i64) -> Run {
    var rem: i64 = o;
    var r = Run { .. };
    let rank = dst.rank;
    for d in rank - 1 {
        let k = rank - 2 - d;
        let x = rem % dst.shape[k];
        rem = rem / dst.shape[k];
        r.dd += x * dst.strides[k];
        r.da += x * a.strides[k];
        r.db += x * b.strides[k];
    }
    return r;
}

struct Run1 {
    dd: i64,
    da: i64,
}

fn run_base1<T>(dst: View<T>, a: View<T>, o: i64) -> Run1 {
    var rem: i64 = o;
    var r = Run1 { .. };
    let rank = dst.rank;
    for d in rank - 1 {
        let k = rank - 2 - d;
        let x = rem % dst.shape[k];
        rem = rem / dst.shape[k];
        r.dd += x * dst.strides[k];
        r.da += x * a.strides[k];
    }
    return r;
}

// --- binary arithmetic -------------------------------------------------------

fn add_into<T>(dst: View<T>&, a: View<T>, b: View<T>) {
    if !three_same(dst, a, b) {
        fail("add: shapes must match exactly; call broadcast_to first");
    }
    let n = numel(dst);
    if n == 0 { return; }
    if is_contiguous(dst) && is_contiguous(a) && is_contiguous(b) {
        add_k(flat(dst, n), flat(a, n), flat(b, n));
        return;
    }
    let r = dst.rank;
    let inner = dst.shape[r - 1];
    let sa = a.strides[r - 1];
    let sb = b.strides[r - 1];
    let sd = dst.strides[r - 1];
    for o in n / inner {
        let q = run_base(dst, a, b, o);
        if sd == 1 && sa == 1 && sb == 1 {
            add_k(dst.data[q.dd..q.dd + inner],
                  a.data[q.da..q.da + inner],
                  b.data[q.db..q.db + inner]);
        } else if sd == 1 && sa == 1 && sb == 0 {
            add_scalar_k(dst.data[q.dd..q.dd + inner],
                         a.data[q.da..q.da + inner], b.data[q.db]);
        } else {
            for i in inner {
                dst.data[q.dd + i * sd] =
                    a.data[q.da + i * sa] + b.data[q.db + i * sb];
            }
        }
    }
}

fn sub_into<T>(dst: View<T>&, a: View<T>, b: View<T>) {
    if !three_same(dst, a, b) {
        fail("sub: shapes must match exactly; call broadcast_to first");
    }
    let n = numel(dst);
    if n == 0 { return; }
    if is_contiguous(dst) && is_contiguous(a) && is_contiguous(b) {
        sub_k(flat(dst, n), flat(a, n), flat(b, n));
        return;
    }
    let r = dst.rank;
    let inner = dst.shape[r - 1];
    let sa = a.strides[r - 1];
    let sb = b.strides[r - 1];
    let sd = dst.strides[r - 1];
    for o in n / inner {
        let q = run_base(dst, a, b, o);
        if sd == 1 && sa == 1 && sb == 1 {
            sub_k(dst.data[q.dd..q.dd + inner],
                  a.data[q.da..q.da + inner],
                  b.data[q.db..q.db + inner]);
        } else if sd == 1 && sa == 1 && sb == 0 {
            sub_scalar_k(dst.data[q.dd..q.dd + inner],
                         a.data[q.da..q.da + inner], b.data[q.db]);
        } else {
            for i in inner {
                dst.data[q.dd + i * sd] =
                    a.data[q.da + i * sa] - b.data[q.db + i * sb];
            }
        }
    }
}

fn mul_into<T>(dst: View<T>&, a: View<T>, b: View<T>) {
    if !three_same(dst, a, b) {
        fail("mul: shapes must match exactly; call broadcast_to first");
    }
    let n = numel(dst);
    if n == 0 { return; }
    if is_contiguous(dst) && is_contiguous(a) && is_contiguous(b) {
        mul_k(flat(dst, n), flat(a, n), flat(b, n));
        return;
    }
    let r = dst.rank;
    let inner = dst.shape[r - 1];
    let sa = a.strides[r - 1];
    let sb = b.strides[r - 1];
    let sd = dst.strides[r - 1];
    for o in n / inner {
        let q = run_base(dst, a, b, o);
        if sd == 1 && sa == 1 && sb == 1 {
            mul_k(dst.data[q.dd..q.dd + inner],
                  a.data[q.da..q.da + inner],
                  b.data[q.db..q.db + inner]);
        } else if sd == 1 && sa == 1 && sb == 0 {
            mul_scalar_k(dst.data[q.dd..q.dd + inner],
                         a.data[q.da..q.da + inner], b.data[q.db]);
        } else {
            for i in inner {
                dst.data[q.dd + i * sd] =
                    a.data[q.da + i * sa] * b.data[q.db + i * sb];
            }
        }
    }
}

fn div_into<T>(dst: View<T>&, a: View<T>, b: View<T>) {
    if !three_same(dst, a, b) {
        fail("div: shapes must match exactly; call broadcast_to first");
    }
    let n = numel(dst);
    if n == 0 { return; }
    if is_contiguous(dst) && is_contiguous(a) && is_contiguous(b) {
        div_k(flat(dst, n), flat(a, n), flat(b, n));
        return;
    }
    let r = dst.rank;
    let inner = dst.shape[r - 1];
    let sa = a.strides[r - 1];
    let sb = b.strides[r - 1];
    let sd = dst.strides[r - 1];
    for o in n / inner {
        let q = run_base(dst, a, b, o);
        if sd == 1 && sa == 1 && sb == 1 {
            div_k(dst.data[q.dd..q.dd + inner],
                  a.data[q.da..q.da + inner],
                  b.data[q.db..q.db + inner]);
        } else if sd == 1 && sa == 1 && sb == 0 {
            div_scalar_k(dst.data[q.dd..q.dd + inner],
                         a.data[q.da..q.da + inner], b.data[q.db]);
        } else {
            for i in inner {
                dst.data[q.dd + i * sd] =
                    a.data[q.da + i * sa] / b.data[q.db + i * sb];
            }
        }
    }
}

fn maximum_into<T>(dst: View<T>&, a: View<T>, b: View<T>) {
    if !three_same(dst, a, b) { fail("maximum: shapes must match exactly"); }
    let n = numel(dst);
    if n == 0 { return; }
    if is_contiguous(dst) && is_contiguous(a) && is_contiguous(b) {
        maximum_k(flat(dst, n), flat(a, n), flat(b, n));
        return;
    }
    let r = dst.rank;
    let inner = dst.shape[r - 1];
    let sa = a.strides[r - 1];
    let sb = b.strides[r - 1];
    let sd = dst.strides[r - 1];
    for o in n / inner {
        let q = run_base(dst, a, b, o);
        if sd == 1 && sa == 1 && sb == 1 {
            maximum_k(dst.data[q.dd..q.dd + inner],
                      a.data[q.da..q.da + inner],
                      b.data[q.db..q.db + inner]);
        } else if sd == 1 && sa == 1 && sb == 0 {
            max_scalar_k(dst.data[q.dd..q.dd + inner],
                         a.data[q.da..q.da + inner], b.data[q.db]);
        } else {
            for i in inner {
                let x = a.data[q.da + i * sa];
                let y = b.data[q.db + i * sb];
                dst.data[q.dd + i * sd] = if x > y { x } else { y };
            }
        }
    }
}

fn minimum_into<T>(dst: View<T>&, a: View<T>, b: View<T>) {
    if !three_same(dst, a, b) { fail("minimum: shapes must match exactly"); }
    let n = numel(dst);
    if n == 0 { return; }
    if is_contiguous(dst) && is_contiguous(a) && is_contiguous(b) {
        minimum_k(flat(dst, n), flat(a, n), flat(b, n));
        return;
    }
    let r = dst.rank;
    let inner = dst.shape[r - 1];
    let sa = a.strides[r - 1];
    let sb = b.strides[r - 1];
    let sd = dst.strides[r - 1];
    for o in n / inner {
        let q = run_base(dst, a, b, o);
        if sd == 1 && sa == 1 && sb == 1 {
            minimum_k(dst.data[q.dd..q.dd + inner],
                      a.data[q.da..q.da + inner],
                      b.data[q.db..q.db + inner]);
        } else if sd == 1 && sa == 1 && sb == 0 {
            min_scalar_k(dst.data[q.dd..q.dd + inner],
                         a.data[q.da..q.da + inner], b.data[q.db]);
        } else {
            for i in inner {
                let x = a.data[q.da + i * sa];
                let y = b.data[q.db + i * sb];
                dst.data[q.dd + i * sd] = if x < y { x } else { y };
            }
        }
    }
}

// --- fill, copy, in-place update --------------------------------------------

fn fill_into<T>(dst: View<T>&, value: T) {
    let n = numel(dst);
    if n == 0 { return; }
    if is_contiguous(dst) {
        fill_k(flat(dst, n), value);
        return;
    }
    let r = dst.rank;
    let inner = dst.shape[r - 1];
    let sd = dst.strides[r - 1];
    for o in n / inner {
        let q = run_base1(dst, dst, o);
        if sd == 1 {
            fill_k(dst.data[q.dd..q.dd + inner], value);
        } else {
            for i in inner { dst.data[q.dd + i * sd] = value; }
        }
    }
}

fn copy_into<T>(dst: View<T>&, src: View<T>) {
    if !same_shape(dst, src) { fail("copy: shapes must match"); }
    let n = numel(dst);
    if n == 0 { return; }
    if is_contiguous(dst) && is_contiguous(src) {
        copy_k(flat(dst, n), flat(src, n));
        return;
    }
    let r = dst.rank;
    let inner = dst.shape[r - 1];
    let ss = src.strides[r - 1];
    let sd = dst.strides[r - 1];
    for o in n / inner {
        let q = run_base1(dst, src, o);
        if sd == 1 && ss == 1 {
            copy_k(dst.data[q.dd..q.dd + inner], src.data[q.da..q.da + inner]);
        } else {
            for i in inner { dst.data[q.dd + i * sd] = src.data[q.da + i * ss]; }
        }
    }
}

// dst += alpha * x, in place. `dst` and `x` may be the same view.
fn axpy_into<T>(dst: View<T>&, x: View<T>, alpha: T) {
    if !same_shape(dst, x) { fail("axpy: shapes must match"); }
    let n = numel(dst);
    if n == 0 { return; }
    if is_contiguous(dst) && is_contiguous(x) {
        axpy_k(flat(dst, n), flat(x, n), alpha);
        return;
    }
    let r = dst.rank;
    let inner = dst.shape[r - 1];
    let sx = x.strides[r - 1];
    let sd = dst.strides[r - 1];
    for o in n / inner {
        let q = run_base1(dst, x, o);
        if sd == 1 && sx == 1 {
            axpy_k(dst.data[q.dd..q.dd + inner], x.data[q.da..q.da + inner], alpha);
        } else {
            for i in inner {
                let o2 = q.dd + i * sd;
                dst.data[o2] = dst.data[o2] + x.data[q.da + i * sx] * alpha;
            }
        }
    }
}

fn add_scalar_into<T>(dst: View<T>&, a: View<T>, s: T) {
    if !same_shape(dst, a) { fail("add_scalar: shapes must match"); }
    let n = numel(dst);
    if n == 0 { return; }
    if is_contiguous(dst) && is_contiguous(a) {
        add_scalar_k(flat(dst, n), flat(a, n), s);
        return;
    }
    let r = dst.rank;
    let inner = dst.shape[r - 1];
    let sa = a.strides[r - 1];
    let sd = dst.strides[r - 1];
    for o in n / inner {
        let q = run_base1(dst, a, o);
        if sd == 1 && sa == 1 {
            add_scalar_k(dst.data[q.dd..q.dd + inner],
                         a.data[q.da..q.da + inner], s);
        } else {
            for i in inner {
                dst.data[q.dd + i * sd] = a.data[q.da + i * sa] + s;
            }
        }
    }
}

fn mul_scalar_into<T>(dst: View<T>&, a: View<T>, s: T) {
    if !same_shape(dst, a) { fail("mul_scalar: shapes must match"); }
    let n = numel(dst);
    if n == 0 { return; }
    if is_contiguous(dst) && is_contiguous(a) {
        mul_scalar_k(flat(dst, n), flat(a, n), s);
        return;
    }
    let r = dst.rank;
    let inner = dst.shape[r - 1];
    let sa = a.strides[r - 1];
    let sd = dst.strides[r - 1];
    for o in n / inner {
        let q = run_base1(dst, a, o);
        if sd == 1 && sa == 1 {
            mul_scalar_k(dst.data[q.dd..q.dd + inner],
                         a.data[q.da..q.da + inner], s);
        } else {
            for i in inner {
                dst.data[q.dd + i * sd] = a.data[q.da + i * sa] * s;
            }
        }
    }
}

// --- unary -------------------------------------------------------------------

fn neg_into<T>(dst: View<T>&, a: View<T>) {
    if !same_shape(dst, a) { fail("neg: shapes must match"); }
    let n = numel(dst);
    if n == 0 { return; }
    if is_contiguous(dst) && is_contiguous(a) {
        neg_k(flat(dst, n), flat(a, n));
        return;
    }
    let r = dst.rank;
    let inner = dst.shape[r - 1];
    let sa = a.strides[r - 1];
    let sd = dst.strides[r - 1];
    for o in n / inner {
        let q = run_base1(dst, a, o);
        if sd == 1 && sa == 1 {
            neg_k(dst.data[q.dd..q.dd + inner], a.data[q.da..q.da + inner]);
        } else {
            for i in inner { dst.data[q.dd + i * sd] = -a.data[q.da + i * sa]; }
        }
    }
}

fn abs_into<T>(dst: View<T>&, a: View<T>) {
    if !same_shape(dst, a) { fail("abs: shapes must match"); }
    let n = numel(dst);
    if n == 0 { return; }
    if is_contiguous(dst) && is_contiguous(a) {
        abs_k(flat(dst, n), flat(a, n));
        return;
    }
    let r = dst.rank;
    let inner = dst.shape[r - 1];
    let sa = a.strides[r - 1];
    let sd = dst.strides[r - 1];
    for o in n / inner {
        let q = run_base1(dst, a, o);
        if sd == 1 && sa == 1 {
            abs_k(dst.data[q.dd..q.dd + inner], a.data[q.da..q.da + inner]);
        } else {
            for i in inner {
                dst.data[q.dd + i * sd] = abs(a.data[q.da + i * sa]);
            }
        }
    }
}

// relu(x) = max(x, 0); defined for any ordered element type.
fn relu_into<T>(dst: View<T>&, a: View<T>) {
    if !same_shape(dst, a) { fail("relu: shapes must match"); }
    let n = numel(dst);
    if n == 0 { return; }
    var zero = default<T>();
    if is_contiguous(dst) && is_contiguous(a) {
        max_scalar_k(flat(dst, n), flat(a, n), zero);
        return;
    }
    let r = dst.rank;
    let inner = dst.shape[r - 1];
    let sa = a.strides[r - 1];
    let sd = dst.strides[r - 1];
    for o in n / inner {
        let q = run_base1(dst, a, o);
        if sd == 1 && sa == 1 {
            max_scalar_k(dst.data[q.dd..q.dd + inner],
                         a.data[q.da..q.da + inner], zero);
        } else {
            for i in inner {
                let x = a.data[q.da + i * sa];
                dst.data[q.dd + i * sd] = if x > zero { x } else { zero };
            }
        }
    }
}

// clamp(x, lo, hi). `lo > hi` aborts rather than silently picking one bound.
fn clamp_into<T>(dst: View<T>&, a: View<T>, lo: T, hi: T) {
    if !same_shape(dst, a) { fail("clamp: shapes must match"); }
    if lo > hi { fail("clamp: low bound is above the high bound"); }
    let n = numel(dst);
    if n == 0 { return; }
    if is_contiguous(dst) && is_contiguous(a) {
        clamp_k(flat(dst, n), flat(a, n), lo, hi);
        return;
    }
    let r = dst.rank;
    let inner = dst.shape[r - 1];
    let sa = a.strides[r - 1];
    let sd = dst.strides[r - 1];
    for o in n / inner {
        let q = run_base1(dst, a, o);
        if sd == 1 && sa == 1 {
            clamp_k(dst.data[q.dd..q.dd + inner],
                    a.data[q.da..q.da + inner], lo, hi);
        } else {
            for i in inner {
                let x = a.data[q.da + i * sa];
                dst.data[q.dd + i * sd] = if x < lo { lo } else if x > hi { hi } else { x };
            }
        }
    }
}

// --- transcendental ----------------------------------------------------------
//
// These are generic but only instantiate for floating-point element types: a
// call with an integer view fails to compile at the instantiation, which is how
// Goose reports "no such operation for i32". A libm call per element leaves
// nothing for the vectoriser, so there is no C kernel -- but there is a
// contiguous path, and it matters: `at_linear` is two O(rank) divisions per
// element, which on a contiguous 1024x1024 measured 3.8x the cost of `exp`
// itself and 21x the cost of `sqrt`. The dispatch is `relu_into`'s.

fn sqrt_into<T>(dst: View<T>&, a: View<T>) {
    if !same_shape(dst, a) { fail("sqrt: shapes must match"); }
    let n = numel(dst);
    if n == 0 { return; }
    if is_contiguous(dst) && is_contiguous(a) {
        sqrt_k(dst.data[..n], a.data[..n]);
        return;
    }
    let r = dst.rank;
    let inner = dst.shape[r - 1];
    let sa = a.strides[r - 1];
    let sd = dst.strides[r - 1];
    for o in n / inner {
        let q = run_base1(dst, a, o);
        if sd == 1 && sa == 1 {
            sqrt_k(dst.data[q.dd..q.dd + inner], a.data[q.da..q.da + inner]);
        } else {
            for i in inner {
                dst.data[q.dd + i * sd] = sqrt(a.data[q.da + i * sa]);
            }
        }
    }
}

fn exp_into<T>(dst: View<T>&, a: View<T>) {
    if !same_shape(dst, a) { fail("exp: shapes must match"); }
    let n = numel(dst);
    if n == 0 { return; }
    if is_contiguous(dst) && is_contiguous(a) {
        exp_k(dst.data[..n], a.data[..n]);
        return;
    }
    let r = dst.rank;
    let inner = dst.shape[r - 1];
    let sa = a.strides[r - 1];
    let sd = dst.strides[r - 1];
    for o in n / inner {
        let q = run_base1(dst, a, o);
        if sd == 1 && sa == 1 {
            exp_k(dst.data[q.dd..q.dd + inner], a.data[q.da..q.da + inner]);
        } else {
            for i in inner {
                dst.data[q.dd + i * sd] = exp(a.data[q.da + i * sa]);
            }
        }
    }
}

fn log_into<T>(dst: View<T>&, a: View<T>) {
    if !same_shape(dst, a) { fail("log: shapes must match"); }
    let n = numel(dst);
    if n == 0 { return; }
    if is_contiguous(dst) && is_contiguous(a) {
        log_k(dst.data[..n], a.data[..n]);
        return;
    }
    let r = dst.rank;
    let inner = dst.shape[r - 1];
    let sa = a.strides[r - 1];
    let sd = dst.strides[r - 1];
    for o in n / inner {
        let q = run_base1(dst, a, o);
        if sd == 1 && sa == 1 {
            log_k(dst.data[q.dd..q.dd + inner], a.data[q.da..q.da + inner]);
        } else {
            for i in inner {
                dst.data[q.dd + i * sd] = log(a.data[q.da + i * sa]);
            }
        }
    }
}

fn tanh_into<T>(dst: View<T>&, a: View<T>) {
    if !same_shape(dst, a) { fail("tanh: shapes must match"); }
    let n = numel(dst);
    if n == 0 { return; }
    if is_contiguous(dst) && is_contiguous(a) {
        tanh_k(dst.data[..n], a.data[..n]);
        return;
    }
    let r = dst.rank;
    let inner = dst.shape[r - 1];
    let sa = a.strides[r - 1];
    let sd = dst.strides[r - 1];
    for o in n / inner {
        let q = run_base1(dst, a, o);
        if sd == 1 && sa == 1 {
            tanh_k(dst.data[q.dd..q.dd + inner], a.data[q.da..q.da + inner]);
        } else {
            for i in inner {
                dst.data[q.dd + i * sd] = tanh(a.data[q.da + i * sa]);
            }
        }
    }
}

// --- dot ---------------------------------------------------------------------

// Sum of the elementwise products; the operands must have the same shape. The
// contiguous case is one flat kernel call, so a 1-D dot is a single tight loop.
fn dot<T>(a: View<T>, b: View<T>) -> T {
    if !same_shape(a, b) { fail("dot: shapes must match"); }
    let n = numel(a);
    if n == 0 { return default<T>(); }
    if is_contiguous(a) && is_contiguous(b) {
        return dot_k(flat(a, n), flat(b, n));
    }
    // The same four-stream tree as `dot_run`, so a strided view and a
    // contiguous one return the same bits: a layout changes the address
    // arithmetic, never the summation. A single accumulator here would be a
    // different tree, and `sum` would depend on how the caller built the view.
    var s0 = default<T>();
    var s1 = default<T>();
    var s2 = default<T>();
    var s3 = default<T>();
    var i: i64 = 0;
    while i + 3 < n {
        s0 += a.data[at_linear(a, i)] * b.data[at_linear(b, i)];
        s1 += a.data[at_linear(a, i + 1)] * b.data[at_linear(b, i + 1)];
        s2 += a.data[at_linear(a, i + 2)] * b.data[at_linear(b, i + 2)];
        s3 += a.data[at_linear(a, i + 3)] * b.data[at_linear(b, i + 3)];
        i += 4;
    }
    while i < n {
        s0 += a.data[at_linear(a, i)] * b.data[at_linear(b, i)];
        i += 1;
    }
    return (s0 + s1) + (s2 + s3);
}
