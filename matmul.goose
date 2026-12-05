// matmul.goose -- matrix multiplication, batched and transposed forms.
//
// Three entry points, one contract: the destination is a distinct view of rank
// 2 (or 3 for `bmm`), it must already have the output shape, and it must not
// alias either input.
//
// `matmul_transb_into` is the projection an inference or training loop actually
// runs, and it is not `matmul_into` with a transposed view: when both right-hand
// rows are contiguous it calls the flat `dot_k` kernel once per output element,
// so the inner loop is a vectorizable dot product over `k`. The strided fallback
// is the reference implementation.
//
// Layout: `b` is (n, k) -- the (out, in) layout of a GGUF weight -- and the
// result is (m, n). No transposed copy of `b` is made.

namespace tensor;

import std;
import core;
import views;
import kernels;
import ops;
import vecops;

fn can_matmul<T>(a: View<T>, b: View<T>) -> bool {
    return a.rank == 2 && b.rank == 2 && a.shape[1] == b.shape[0];
}

// --- flat entry points -------------------------------------------------------
//
// A caller that already holds a contiguous buffer does not need a view to run a
// product. These two are the same loops the view operators use once their
// strides are known to be unit, exposed so a layer built on top of this package
// (an inference engine with fixed f32 tensors) reaches the kernel directly: no
// view is built, no stride is consulted, and there is still one implementation
// of each inner loop.

// dst (m, n) = a (m, k) @ b (k, n); all three contiguous, row-major, and `dst`
// must not alias an input.
//
// f32 and f64 go to the C kernel, which runs eight columns of the output in one
// AVX2 register (four on SSE2/NEON) with each lane summing over k in order. The
// generic fallback is the same four-columns-at-a-time loop the package shipped
// before, and its per-column order is the same, so the two agree bit for bit.
fn matmul_flat_k<T>(dst: T[:], a: const T[:], b: const T[:], m: i64, k: i64, n: i64) {
    if m < 0 || k < 0 || n < 0 { fail("matmul: negative dimension"); }
    if a.len != m * k || b.len != k * n || dst.len != m * n {
        fail(str("matmul: length mismatch for ", m, "x", k, " by ", k, "x", n));
    }
    matmul_flat_run(dst, a, b, m, k, n);
}

fn matmul_flat_run<T>(dst: T[:], a: const T[:], b: const T[:], m: i64, k: i64, n: i64) {
    for i in m {
        let abase = i * k;
        let dbase = i * n;
        var j: i64 = 0;
        // Four output columns in flight: one `a` value feeds four accumulators
        // and the four `b` loads share a cache line.
        while j + 3 < n {
            var e0 = default<T>();
            var e1 = default<T>();
            var e2 = default<T>();
            var e3 = default<T>();
            for p in k {
                let aip = a[abase + p];
                let brow = p * n + j;
                e0 += aip * b[brow];
                e1 += aip * b[brow + 1];
                e2 += aip * b[brow + 2];
                e3 += aip * b[brow + 3];
            }
            dst[dbase + j] = e0;
            dst[dbase + j + 1] = e1;
            dst[dbase + j + 2] = e2;
            dst[dbase + j + 3] = e3;
            j += 4;
        }
        while j < n {
            var s = default<T>();
            for p in k { s += a[abase + p] * b[p * n + j]; }
            dst[dbase + j] = s;
            j += 1;
        }
    }
}

// dst (m, n) = a (m, k) @ b (n, k)^T, with `b` in the (out, in) layout a GGUF
// projection already has. Each output element is one contiguous dot product over
// a weight row, so no transposed copy is made.
//
// f32 and f64 go to the C kernel: four rows of `b` at a time, four lanes over k
// inside each, which is the same four-stream tree as `dot_k` and therefore
// bit-identical to it per element. The fallback is `dot_k` per element.
fn matmul_transb_flat_k<T>(dst: T[:], a: const T[:], b: const T[:], m: i64, k: i64, n: i64) {
    if m < 0 || k < 0 || n < 0 { fail("matmul_transb: negative dimension"); }
    if a.len != m * k || b.len != n * k || dst.len != m * n {
        fail(str("matmul_transb: length mismatch for ", m, "x", k, " and ", n, "x", k));
    }
    matmul_transb_run(dst, a, b, m, k, n);
}

fn matmul_transb_run<T>(dst: T[:], a: const T[:], b: const T[:], m: i64, k: i64, n: i64) {
    for i in m {
        let abase = i * k;
        let arow = a[abase..abase + k];
        let dbase = i * n;
        for j in n {
            let bbase = j * k;
            dst[dbase + j] = dot_k(arow, b[bbase..bbase + k]);
        }
    }
}

fn matmul_into<T>(dst: View<T>&, a: View<T>, b: View<T>) {
    if a.rank != 2 { fail(str("matmul: left rank is ", a.rank, ", needs 2")); }
    if b.rank != 2 { fail(str("matmul: right rank is ", b.rank, ", needs 2")); }
    if dst.rank != 2 { fail(str("matmul: destination rank is ", dst.rank, ", needs 2")); }
    let m = a.shape[0];
    let k = a.shape[1];
    let n = b.shape[1];
    if b.shape[0] != k {
        fail(str("matmul: inner dimensions differ, ", k, " against ", b.shape[0]));
    }
    if dst.shape[0] != m || dst.shape[1] != n {
        fail(str("matmul: destination is ", dst.shape[0], "x", dst.shape[1],
                 ", needs ", m, "x", n));
    }
    // A fully contiguous product goes to the flat kernel, which is the same
    // loop without stride arithmetic. The element-count checks keep a narrowed
    // view -- contiguous strides but a shifted origin -- on the loop below.
    if is_contiguous(a) && is_contiguous(b) && is_contiguous(dst) &&
       a.data.len == m * k && b.data.len == k * n && dst.data.len == m * n {
        matmul_flat_k(dst.data, a.data, b.data, m, k, n);
    } else {
        let s0 = a.strides[0];
        let s1 = a.strides[1];
        let t0 = b.strides[0];
        let t1 = b.strides[1];
        let d0 = dst.strides[0];
        let d1 = dst.strides[1];
        // The same shape as `matmul_flat_k`: four output columns in flight, each
        // one a single accumulator over `k` in order. That keeps a strided
        // product bit-identical to a contiguous one, and it is faster than one
        // column at a time even with the stride arithmetic.
        for i in m {
            let abase = i * s0;
            let dbase = i * d0;
            var j: i64 = 0;
            while j + 3 < n {
                var e0 = default<T>();
                var e1 = default<T>();
                var e2 = default<T>();
                var e3 = default<T>();
                for p in k {
                    let aip = a.data[abase + p * s1];
                    let bbase = p * t0;
                    e0 += aip * b.data[bbase + j * t1];
                    e1 += aip * b.data[bbase + (j + 1) * t1];
                    e2 += aip * b.data[bbase + (j + 2) * t1];
                    e3 += aip * b.data[bbase + (j + 3) * t1];
                }
                dst.data[dbase + j * d1] = e0;
                dst.data[dbase + (j + 1) * d1] = e1;
                dst.data[dbase + (j + 2) * d1] = e2;
                dst.data[dbase + (j + 3) * d1] = e3;
                j += 4;
            }
            while j < n {
                var s = default<T>();
                for p in k { s += a.data[abase + p * s1] * b.data[p * t0 + j * t1]; }
                dst.data[dbase + j * d1] = s;
                j += 1;
            }
        }
    }
}

// dst = a @ b^T, with a (m, k) and b (n, k).
fn matmul_transb_into<T>(dst: View<T>&, a: View<T>, b: View<T>) {
    if a.rank != 2 { fail(str("matmul_transb: left rank is ", a.rank, ", needs 2")); }
    if b.rank != 2 { fail(str("matmul_transb: right rank is ", b.rank, ", needs 2")); }
    if dst.rank != 2 { fail(str("matmul_transb: destination rank is ", dst.rank, ", needs 2")); }
    let m = a.shape[0];
    let k = a.shape[1];
    let n = b.shape[0];
    if b.shape[1] != k {
        fail(str("matmul_transb: weight rows are ", b.shape[1],
                 " long, the input is ", k));
    }
    if dst.shape[0] != m || dst.shape[1] != n {
        fail(str("matmul_transb: destination is ", dst.shape[0], "x", dst.shape[1],
                 ", needs ", m, "x", n));
    }
    if is_contiguous(a) && is_contiguous(b) && is_contiguous(dst) &&
       a.data.len == m * k && b.data.len == n * k && dst.data.len == m * n {
        matmul_transb_flat_k(dst.data, a.data, b.data, m, k, n);
    } else if a.strides[1] == 1 && b.strides[1] == 1 {
        // Rows are contiguous but a view is narrowed or the destination is
        // strided: the same dot product, addressing through a stride.
        let d0 = dst.strides[0];
        let d1 = dst.strides[1];
        let s0 = a.strides[0];
        let t0 = b.strides[0];
        for i in m {
            let abase = i * s0;
            let arow = a.data[abase..abase + k];
            let dbase = i * d0;
            for j in n {
                let bbase = j * t0;
                dst.data[dbase + j * d1] = dot_k(arow, b.data[bbase..bbase + k]);
            }
        }
    } else {
        matmul_into(dst, a, transpose(b));
    }
}

// dst[q] = a[q] @ b[q] for q in 0..batch: rank-3 operands, a (batch, m, k) and
// b (batch, k, n). This is the shape a multi-head projection or a batch of
// independent systems has.
fn bmm_into<T>(dst: View<T>&, a: View<T>, b: View<T>) {
    if a.rank != 3 { fail(str("bmm: left rank is ", a.rank, ", needs 3")); }
    if b.rank != 3 { fail(str("bmm: right rank is ", b.rank, ", needs 3")); }
    if dst.rank != 3 { fail(str("bmm: destination rank is ", dst.rank, ", needs 3")); }
    let q = a.shape[0];
    let m = a.shape[1];
    let k = a.shape[2];
    let n = b.shape[2];
    if b.shape[0] != q { fail(str("bmm: batch sizes differ, ", q, " against ", b.shape[0])); }
    if b.shape[1] != k {
        fail(str("bmm: inner dimensions differ, ", k, " against ", b.shape[1]));
    }
    if dst.shape[0] != q || dst.shape[1] != m || dst.shape[2] != n {
        fail(str("bmm: destination is ", dst.shape[0], "x", dst.shape[1], "x", dst.shape[2],
                 ", needs ", q, "x", m, "x", n));
    }
    // One batch layer at a time, through the ordinary 2-D operator: `view_of`
    // trims each sub-view to its own span, so a layer that is contiguous inside
    // the batch reaches `matmul_flat_k` and one that is not takes the four-column
    // loop -- the same two paths, and therefore the same bits, as calling
    // `matmul_into` on that layer by hand. `tests/` asserts the equality.
    let as0 = a.strides[0];
    let as1 = a.strides[1];
    let as2 = a.strides[2];
    let bs0 = b.strides[0];
    let bs1 = b.strides[1];
    let bs2 = b.strides[2];
    let ds0 = dst.strides[0];
    let ds1 = dst.strides[1];
    let ds2 = dst.strides[2];
    for z in q {
        var av = view_of(a.data[z * as0..a.data.len], [m, k], [as1, as2]);
        var bv = view_of(b.data[z * bs0..b.data.len], [k, n], [bs1, bs2]);
        var dv = view_of(dst.data[z * ds0..dst.data.len], [m, n], [ds1, ds2]);
        matmul_into(dv, av, bv);
    }
}

// dst[q] = a[q] @ b[q]^T: a (batch, m, k) and b (batch, n, k). This is the
// attention and projection shape -- the weights arrive in (out, in) layout,
// exactly as `matmul_transb_into` takes them -- so no transposed copy is made
// and each output element is one contiguous dot product.
fn bmm_transb_into<T>(dst: View<T>&, a: View<T>, b: View<T>) {
    if a.rank != 3 { fail(str("bmm_transb: left rank is ", a.rank, ", needs 3")); }
    if b.rank != 3 { fail(str("bmm_transb: right rank is ", b.rank, ", needs 3")); }
    if dst.rank != 3 { fail(str("bmm_transb: destination rank is ", dst.rank, ", needs 3")); }
    let q = a.shape[0];
    let m = a.shape[1];
    let k = a.shape[2];
    let n = b.shape[1];
    if b.shape[0] != q { fail(str("bmm_transb: batch sizes differ, ", q, " against ", b.shape[0])); }
    if b.shape[2] != k {
        fail(str("bmm_transb: inner dimensions differ, ", k, " against ", b.shape[2]));
    }
    if dst.shape[0] != q || dst.shape[1] != m || dst.shape[2] != n {
        fail(str("bmm_transb: destination is ", dst.shape[0], "x", dst.shape[1], "x",
                 dst.shape[2], ", needs ", q, "x", m, "x", n));
    }
    let as0 = a.strides[0];
    let as1 = a.strides[1];
    let as2 = a.strides[2];
    let bs0 = b.strides[0];
    let bs1 = b.strides[1];
    let bs2 = b.strides[2];
    let ds0 = dst.strides[0];
    let ds1 = dst.strides[1];
    let ds2 = dst.strides[2];
    for z in q {
        var av = view_of(a.data[z * as0..a.data.len], [m, k], [as1, as2]);
        var bv = view_of(b.data[z * bs0..b.data.len], [n, k], [bs1, bs2]);
        var dv = view_of(dst.data[z * ds0..dst.data.len], [m, n], [ds1, ds2]);
        matmul_transb_into(dv, av, bv);
    }
}

// dst = x @ w^T + bias, in one pass: a projection fused with its bias, which is
// the most common composition in an MLP. The dot product is `dot_k`'s tree and
// the bias is added once at the end of each element, so the result is
// bit-identical to `matmul_transb_into` followed by an elementwise broadcast
// add. The fusion changes the number of passes over `dst`, not the arithmetic.
fn linear_into<T>(dst: View<T>&, x: View<T>, w: View<T>, bias: View<T>) {
    if x.rank != 2 { fail(str("linear: input rank is ", x.rank, ", needs 2")); }
    if w.rank != 2 { fail(str("linear: weight rank is ", w.rank, ", needs 2")); }
    if dst.rank != 2 { fail(str("linear: destination rank is ", dst.rank, ", needs 2")); }
    if bias.rank != 1 { fail(str("linear: bias rank is ", bias.rank, ", needs 1")); }
    let m = x.shape[0];
    let k = x.shape[1];
    let n = w.shape[0];
    if w.shape[1] != k {
        fail(str("linear: inner dimensions differ, ", k, " against ", w.shape[1]));
    }
    if dst.shape[0] != m || dst.shape[1] != n {
        fail(str("linear: destination is ", dst.shape[0], "x", dst.shape[1],
                 ", needs ", m, "x", n));
    }
    if bias.shape[0] != n {
        fail(str("linear: bias has ", bias.shape[0], " elements, needs ", n));
    }
    if is_contiguous(x) && is_contiguous(w) && is_contiguous(dst) && is_contiguous(bias) &&
       x.data.len == m * k && w.data.len == n * k && dst.data.len == m * n &&
       bias.data.len == n {
        linear_flat_k(dst.data, x.data, w.data, bias.data, m, k, n);
        return;
    }
    // Non-contiguous operands fall back to the two operators in order: the same
    // arithmetic in two passes. A fused kernel per stride shape would be a
    // compile-time explosion for a case that is not on the hot path.
    matmul_transb_into(dst, x, w);
    let d0 = dst.strides[0];
    let d1 = dst.strides[1];
    let b0 = bias.strides[0];
    for i in m {
        for j in n { dst.data[i * d0 + j * d1] += bias.data[j * b0]; }
    }
}
