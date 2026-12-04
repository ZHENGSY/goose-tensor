// xval/demos/ggml.goose -- the llama.cpp / ggml conventions for the three
// operators every transformer block runs, ported to this library.
//
// ggml's contract, quoted from include/ggml.h:
//
//   // A: k columns, n rows => [ne03, ne02, n, k]
//   // B: k columns, m rows (i.e. we transpose it internally) => [ne03*x, ne02*y, m, k]
//   // result is n columns, m rows => [ne03*x, ne02*y, m, n]
//   ggml_mul_mat(a, b)
//
// ne[0] is the innermost axis (nb[0] = type size, nb[i] = nb[i-1]*ne[i-1]), so a
// tensor of ne = {k, n} is row-major (n, k) in C terms. The product is therefore
// b @ a^T -- exactly `matmul_transb_into(dst, b, a)`, with the weight read in
// place. That is the layout a GGUF checkpoint stores, and the reason the
// inference layer above this package never transposes a weight.
//
//   // normalize along rows
//   ggml_norm(a, eps)       LayerNorm over ne[0]
//   ggml_rms_norm(a, eps)   x * rsqrt(mean(x*x over ne[0]) + eps)
//   ggml_soft_max(a)        softmax over ne[0], per row
//
//   goose run xval/demos/ggml.goose

import std;
import tensor from "../../tensor";

fn emit(key: u8[:], i: i64, j: i64, v: f32) {
    print(key, "_", i, "_", j, " ", v);
}

fn main() {
    // A: ne = {k=3, n=2} -> two rows of three features.
    var a: f32[6] = [0.5, -0.25, 1.0,
                     0.1,  0.75, -0.5];
    // B: ne = {k=3, m=3} -> three rows of three features, i.e. a 3x3 weight.
    var b: f32[9] = [0.2, -0.4, 0.6,
                     1.0,  0.5, -0.1,
                    -0.3,  0.8, 0.25];
    var av = tensor::contiguous(a[..], [2, 3]);
    var bv = tensor::contiguous(b[..], [3, 3]);

    // ggml_mul_mat(a, b): result is (m, n) = (3, 2).
    var r = tensor::buffer<f32>();
    tensor::zeros(r, [3, 2]);
    var rv = tensor::view(r);
    tensor::matmul_transb_into(rv, bv, av);
    for i in 3 { for j in 2 { emit("mulmat", i, j, r.data[i * 2 + j]); } }

    // ggml_soft_max(a): softmax over ne[0], which is the last axis here.
    var p = tensor::buffer<f32>();
    tensor::zeros(p, [2, 3]);
    var pv = tensor::view(p);
    tensor::softmax_into(pv, av);
    for i in 2 { for j in 3 { emit("softmax", i, j, p.data[i * 3 + j]); } }

    // ggml_rms_norm(a, 1e-6): mean of squares over ne[0], eps inside the root.
    var ax1: i64[1] = [1];
    var sq = tensor::buffer<f32>();
    tensor::zeros(sq, [2, 3]);
    var sqv = tensor::view(sq);
    tensor::mul_into(sqv, av, av);

    var ms = tensor::buffer<f32>();
    tensor::zeros(ms, [2, 1]);
    var msv = tensor::view(ms);
    tensor::mean_into(msv, sqv, ax1, true);

    var mse = tensor::buffer<f32>();
    tensor::zeros(mse, [2, 1]);
    var mev = tensor::view(mse);
    var eps: f32 = 0.000001;
    tensor::add_scalar_into(mev, msv, eps);

    var root = tensor::buffer<f32>();
    tensor::zeros(root, [2, 1]);
    var rtv = tensor::view(root);
    tensor::sqrt_into(rtv, mev);

    var normed = tensor::buffer<f32>();
    tensor::zeros(normed, [2, 3]);
    var nv = tensor::view(normed);
    tensor::div_into(nv, av, tensor::broadcast_to(rtv, [2, 3]));
    for i in 2 { for j in 3 { emit("rmsnorm", i, j, normed.data[i * 3 + j]); } }

    // ggml_norm (LayerNorm) over ne[0], with eps added to the variance.
    var mu = tensor::buffer<f32>();
    tensor::zeros(mu, [2, 1]);
    var muv = tensor::view(mu);
    tensor::mean_into(muv, av, ax1, true);

    var centred = tensor::buffer<f32>();
    tensor::zeros(centred, [2, 3]);
    var cv = tensor::view(centred);
    tensor::sub_into(cv, av, tensor::broadcast_to(muv, [2, 3]));

    var c2 = tensor::buffer<f32>();
    tensor::zeros(c2, [2, 3]);
    var c2v = tensor::view(c2);
    tensor::mul_into(c2v, cv, cv);

    var vv = tensor::buffer<f32>();
    tensor::zeros(vv, [2, 1]);
    var vvv = tensor::view(vv);
    tensor::mean_into(vvv, c2v, ax1, true);

    var veps = tensor::buffer<f32>();
    tensor::zeros(veps, [2, 1]);
    var vev = tensor::view(veps);
    tensor::add_scalar_into(vev, vvv, eps);

    var sd = tensor::buffer<f32>();
    tensor::zeros(sd, [2, 1]);
    var sdv = tensor::view(sd);
    tensor::sqrt_into(sdv, vev);

    var ln = tensor::buffer<f32>();
    tensor::zeros(ln, [2, 3]);
    var lnv = tensor::view(ln);
    tensor::div_into(lnv, cv, tensor::broadcast_to(sdv, [2, 3]));
    for i in 2 { for j in 3 { emit("ln", i, j, ln.data[i * 3 + j]); } }
}
