// tensor/matmul.goose -- matrix multiplication over views.
//
// The inner loop reads through strides, so a transposed right operand needs no
// copy: `matmul_transb_into` is `matmul_into` with a transposed view. This is
// the payoff of doing the view layer before the kernels.

namespace tensor;

import std;
import core;
import views;

fn matmul_into<T>(dst: View<T>&, a: View<T>, b: View<T>) {
    if a.rank != 2 { fail("matmul: left operand must be rank 2"); }
    if b.rank != 2 { fail("matmul: right operand must be rank 2"); }
    if dst.rank != 2 { fail("matmul: destination must be rank 2"); }
    let m = a.shape[0];
    let k = a.shape[1];
    let n = b.shape[1];
    if b.shape[0] != k { fail("matmul: inner dimensions differ"); }
    if dst.shape[0] != m || dst.shape[1] != n {
        fail("matmul: destination shape mismatch");
    }
    for i in m {
        for j in n {
            var s = default<T>();
            for p in k {
                s += a.data[i * a.strides[0] + p * a.strides[1]]
                   * b.data[p * b.strides[0] + j * b.strides[1]];
            }
            dst.data[i * dst.strides[0] + j * dst.strides[1]] = s;
        }
    }
}

// dst = a @ b^T, with a (m, k) and b (n, k): the layout a checkpoint stores.
fn matmul_transb_into<T>(dst: View<T>&, a: View<T>, b: View<T>) {
    let bt = transpose(b);
    matmul_into(dst, a, bt);
}
