// xval/demos/tinygrad.goose -- two examples from the tinygrad README, ported.
//
// tinygrad's README shows its style with two fragments rather than a tutorial:
//
//   Tensor([1, 2, 3]) + 1
//
//   N = 1024
//   a, b = Tensor.empty(N, N), Tensor.empty(N, N)
//   (a.reshape(N, 1, N) * b.T.reshape(1, N, N)).sum(axis=2)
//
// The second is the one worth porting: it computes a matrix product by
// broadcasting a rank-3 product and reducing over the last axis, with no
// `matmul` primitive anywhere -- the fused kernel is the compiler's job. That is
// a good test of this library, because it exercises exactly the two mechanisms
// that make the trick work: `strides[i] = 0` for the broadcast, and a reduction
// over one axis of a rank-3 view with the reduced axis as the unit-stride one.
//
// The result is then compared, in ref/demos.py, both with `a @ b` in NumPy and,
// separately, with this library's own `matmul_into` -- a compiler-level trick and
// a direct product should not disagree.
//
//   goose run xval/demos/tinygrad.goose
//
// The README's other fragment is a training loop, which needs autograd; only its
// forward pass is transcribed below.

import std;
import tensor from "../../tensor";

fn emit(key: u8[:], i: i64, v: f32) {
    print(key, "_", i, " ", v);
}

fn emit2(key: u8[:], i: i64, j: i64, v: f32) {
    print(key, "_", i, "_", j, " ", v);
}

fn main() {
    // --- Tensor([1, 2, 3]) + 1 ------------------------------------------------
    var three: f32[3] = [1.0, 2.0, 3.0];
    var tv = tensor::contiguous(three[..], [3]);
    var added = tensor::buffer<f32>();
    tensor::zeros(added, [3]);
    var av = tensor::view(added);
    tensor::add_scalar_into(av, tv, 1.0);
    for i in 3 { emit("tg_add1", i, added.data[i]); }

    // --- (a.reshape(3,1,3) * b.T.reshape(1,3,3)).sum(axis=2) ------------------
    //
    // N is 3 instead of 1024 so every element can be printed and compared. The
    // shapes are the README's, only smaller.
    var A: f32[9] = [1.0, 2.0, 3.0,
                     4.0, 5.0, 6.0,
                     7.0, 8.0, 9.0];
    var B: f32[9] = [1.0, 0.0, 1.0,
                     0.0, 1.0, 1.0,
                     1.0, 1.0, 0.0];
    var a2 = tensor::contiguous(A[..], [3, 3]);
    var b2 = tensor::contiguous(B[..], [3, 3]);

    // a.reshape(N, 1, N) is `unsqueeze` at axis 1: no data moves.
    var a3 = tensor::unsqueeze(a2, 1);          // (3, 1, 3)
    // b.T.reshape(1, N, N) is a transposed view with a leading size-1 axis. The
    // transpose only swaps strides, so this stays a view of B.
    var bt3 = tensor::unsqueeze(tensor::transpose(b2), 0);   // (1, 3, 3)

    // Broadcasting both to (3, 3, 3): stride 0 on the axis each one lacks.
    var dims3: i64[3] = [3, 3, 3];
    var ab = tensor::broadcast_to(a3, dims3[..]);
    var bb = tensor::broadcast_to(bt3, dims3[..]);

    var prod = tensor::buffer<f32>();
    tensor::zeros(prod, [3, 3, 3]);
    var pv = tensor::view(prod);
    tensor::mul_into(pv, ab, bb);

    var summed = tensor::buffer<f32>();
    tensor::zeros(summed, [3, 3]);
    var sv = tensor::view(summed);
    var ax2: i64[1] = [2];
    tensor::sum_into(sv, pv, ax2[..], false);

    for i in 3 {
        for j in 3 { emit2("tg_bcast_mm", i, j, summed.data[i * 3 + j]); }
    }

    // The same product through the direct kernel. Two independent paths to one
    // number is the point of the demo, so both are printed and both are compared.
    var direct = tensor::buffer<f32>();
    tensor::zeros(direct, [3, 3]);
    var dv = tensor::view(direct);
    tensor::matmul_into(dv, a2, b2);
    for i in 3 {
        for j in 3 { emit2("tg_direct_mm", i, j, direct.data[i * 3 + j]); }
    }

    // --- the forward pass of the README's LinearNet ---------------------------
    //
    //   x.flatten(1).dot(l1).relu().dot(l2)
    //
    // with x (2, 2, 2), l1 (4, 3) and l2 (3, 3), so the numbers stay printable.
    var X: f32[8] = [1.0, 2.0,
                     3.0, 4.0,
                     5.0, 6.0,
                     7.0, 8.0];
    var L1: f32[12] = [0.5, -0.25, 0.125,
                       0.25, 0.5, -0.125,
                       -0.5, 0.125, 0.25,
                       0.125, -0.5, 0.5];
    var L2: f32[9] = [1.0, 0.0, -1.0,
                      0.5, 0.5, 0.5,
                      -0.5, 0.25, 0.0];
    var xv = tensor::contiguous(X[..], [2, 2, 2]);
    var l1v = tensor::contiguous(L1[..], [4, 3]);
    var l2v = tensor::contiguous(L2[..], [3, 3]);

    // flatten(1): (2,2,2) -> (2,4). tinygrad's flatten(1) keeps axis 0; this
    // library's `flatten` goes all the way to rank 1, so the equivalent is a
    // reshape.
    var flatv = tensor::reshape(xv, [2, 4]);

    var h = tensor::buffer<f32>();
    tensor::zeros(h, [2, 3]);
    var hv = tensor::view(h);
    tensor::matmul_into(hv, flatv, l1v);
    // .relu()
    tensor::relu_into(hv, hv);
    var y = tensor::buffer<f32>();
    tensor::zeros(y, [2, 3]);
    var yv = tensor::view(y);
    tensor::matmul_into(yv, hv, l2v);
    for i in 2 {
        for j in 3 { emit2("tg_linear", i, j, y.data[i * 3 + j]); }
    }
}
