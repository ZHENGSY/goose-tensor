// tensor/matmul.goose -- matrix multiplication, batched and transposed forms.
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

fn can_matmul<T>(a: View<T>, b: View<T>) -> bool {
    return a.rank == 2 && b.rank == 2 && a.shape[1] == b.shape[0];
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
    let s0 = a.strides[0];
    let s1 = a.strides[1];
    let t0 = b.strides[0];
    let t1 = b.strides[1];
    let d0 = dst.strides[0];
    let d1 = dst.strides[1];
    // Dot form with four output columns in flight when both the right operand's
    // row and the destination's row are unit-stride. One `a` value feeds four
    // accumulators, and the four `b` loads share a cache line. Measured 2.4x the
    // plain dot loop at 256^3.
    if d1 == 1 && t1 == 1 && n >= 4 {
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
                    let brow = p * t0 + j;
                    e0 += aip * b.data[brow];
                    e1 += aip * b.data[brow + 1];
                    e2 += aip * b.data[brow + 2];
                    e3 += aip * b.data[brow + 3];
                }
                dst.data[dbase + j] = e0;
                dst.data[dbase + j + 1] = e1;
                dst.data[dbase + j + 2] = e2;
                dst.data[dbase + j + 3] = e3;
                j += 4;
            }
            while j < n {
                var s = default<T>();
                for p in k { s += a.data[abase + p * s1] * b.data[p * t0 + j]; }
                dst.data[dbase + j] = s;
                j += 1;
            }
        }
    } else {
        for i in m {
            let abase = i * s0;
            let dbase = i * d0;
            for j in n {
                let bbase = j * t1;
                var s = default<T>();
                for p in k { s += a.data[abase + p * s1] * b.data[p * t0 + bbase]; }
                dst.data[dbase + j * d1] = s;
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
    let d0 = dst.strides[0];
    let d1 = dst.strides[1];
    if a.strides[1] == 1 && b.strides[1] == 1 {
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
    let as0 = a.strides[0];
    let as1 = a.strides[1];
    let as2 = a.strides[2];
    let bs0 = b.strides[0];
    let bs1 = b.strides[1];
    let bs2 = b.strides[2];
    let ds0 = dst.strides[0];
    let ds1 = dst.strides[1];
    let ds2 = dst.strides[2];
    // No flat-dot shortcut here: in a (batch, k, n) operand the k axis is the
    // middle one, so its stride is `n`, not 1. This is the reference loop; the
    // fast projection path in this package is `matmul_transb_into`.
    for z in q {
        let abase = z * as0;
        let bbase = z * bs0;
        let dbase = z * ds0;
        for i in m {
            let arowbase = abase + i * as1;
            let drowbase = dbase + i * ds1;
            for j in n {
                var s = default<T>();
                for p in k {
                    s += a.data[arowbase + p * as2] * b.data[bbase + p * bs1 + j * bs2];
                }
                dst.data[drowbase + j * ds2] = s;
            }
        }
    }
}
