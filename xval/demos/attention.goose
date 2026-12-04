// xval/demos/attention.goose -- what torch.nn.functional.scaled_dot_product_attention
// and torch.nn.LayerNorm compute, spelled out in the general operators.
//
// PyTorch's fused functions are `q @ k^T / sqrt(E)`, a row-wise softmax and
// `p @ v`; LayerNorm is a mean and a biased variance over the last axis, then a
// per-feature affine map. Both are written here with the destination-passing
// form, so the whole block allocates four buffers and no temporaries -- which is
// the point of the library and the reason an inference layer can be built on it.
//
//   goose run xval/demos/attention.goose
//
// Reference: torch.nn.functional.scaled_dot_product_attention (default scale
// 1/sqrt(E), no mask) and torch.nn.LayerNorm (biased variance, eps inside the
// square root, elementwise_affine=True).

import std;
import tensor from "../../tensor";

fn emit(key: u8[:], i: i64, j: i64, v: f32) {
    print(key, "_", i, "_", j, " ", v);
}

fn emit1(key: u8[:], i: i64, v: f32) {
    print(key, "_", i, " ", v);
}

fn main() {
    // Three tokens, four features.
    var q: f32[12] = [ 0.5, -0.2,  0.1,  0.3,
                       0.1,  0.4, -0.3,  0.2,
                      -0.2,  0.1,  0.6, -0.4];
    var k: f32[12] = [ 0.3,  0.1, -0.2,  0.5,
                      -0.1,  0.2,  0.4, -0.3,
                       0.2, -0.5,  0.1,  0.3];
    var v: f32[12] = [ 1.0,  0.0, -1.0,  0.5,
                       0.0,  1.0,  0.5, -0.5,
                      -1.0,  0.5,  0.0,  1.0];
    var qv = tensor::contiguous(q[..], [3, 4]);
    var kv = tensor::contiguous(k[..], [3, 4]);
    var vv = tensor::contiguous(v[..], [3, 4]);

    // scores = q @ k^T / sqrt(E): the weight is read through a transposed view,
    // which for a GGUF-shaped checkpoint is how it already lies in memory.
    var scores = tensor::buffer<f32>();
    tensor::zeros(scores, [3, 3]);
    var sv = tensor::view(scores);
    tensor::matmul_transb_into(sv, qv, kv);

    var scaled = tensor::buffer<f32>();
    tensor::zeros(scaled, [3, 3]);
    var scv = tensor::view(scaled);
    var half: f32 = 0.5;                       // 1 / sqrt(4)
    tensor::mul_scalar_into(scv, sv, half);
    for i in 3 { for j in 3 { emit("scores", i, j, scaled.data[i * 3 + j]); } }

    // p = softmax(scores, dim=-1), numerically stable per row.
    var probs = tensor::buffer<f32>();
    tensor::zeros(probs, [3, 3]);
    var pv = tensor::view(probs);
    tensor::softmax_into(pv, scv);
    for i in 3 { for j in 3 { emit("probs", i, j, probs.data[i * 3 + j]); } }

    // out = p @ v
    var out = tensor::buffer<f32>();
    tensor::zeros(out, [3, 4]);
    var ov = tensor::view(out);
    tensor::matmul_into(ov, pv, vv);
    for i in 3 { for j in 4 { emit("attn", i, j, out.data[i * 4 + j]); } }

    // --- LayerNorm over the last axis ---------------------------------------
    var x: f32[12] = [ 0.5, -0.2,  0.1,  0.3,
                       0.1,  0.4, -0.3,  0.2,
                      -0.2,  0.1,  0.6, -0.4];
    var gamma: f32[4] = [1.0, 1.0, 1.5, 0.5];
    var beta:  f32[4] = [0.1, 0.0, -0.1, 0.2];
    var xv = tensor::contiguous(x[..], [3, 4]);
    var gv = tensor::contiguous(gamma[..], [1, 4]);
    var bv = tensor::contiguous(beta[..], [1, 4]);
    var ax1: i64[1] = [1];

    var mu = tensor::buffer<f32>();
    tensor::zeros(mu, [3, 1]);
    var muv = tensor::view(mu);
    tensor::mean_into(muv, xv, ax1, true);

    var centred = tensor::buffer<f32>();
    tensor::zeros(centred, [3, 4]);
    var cv = tensor::view(centred);
    tensor::sub_into(cv, xv, tensor::broadcast_to(muv, [3, 4]));

    var square = tensor::buffer<f32>();
    tensor::zeros(square, [3, 4]);
    var sqv = tensor::view(square);
    tensor::mul_into(sqv, cv, cv);

    var varbuf = tensor::buffer<f32>();
    tensor::zeros(varbuf, [3, 1]);
    var varv = tensor::view(varbuf);
    tensor::mean_into(varv, sqv, ax1, true);

    var var_eps = tensor::buffer<f32>();
    tensor::zeros(var_eps, [3, 1]);
    var vev = tensor::view(var_eps);
    var eps: f32 = 0.00001;
    tensor::add_scalar_into(vev, varv, eps);

    var sd = tensor::buffer<f32>();
    tensor::zeros(sd, [3, 1]);
    var sdv = tensor::view(sd);
    tensor::sqrt_into(sdv, vev);

    var normed = tensor::buffer<f32>();
    tensor::zeros(normed, [3, 4]);
    var nv = tensor::view(normed);
    tensor::div_into(nv, cv, tensor::broadcast_to(sdv, [3, 4]));

    var scaled_g = tensor::buffer<f32>();
    tensor::zeros(scaled_g, [3, 4]);
    var sgv = tensor::view(scaled_g);
    tensor::mul_into(sgv, nv, tensor::broadcast_to(gv, [3, 4]));

    var shifted = tensor::buffer<f32>();
    tensor::zeros(shifted, [3, 4]);
    var shv = tensor::view(shifted);
    tensor::add_into(shv, sgv, tensor::broadcast_to(bv, [3, 4]));

    for i in 3 { for j in 4 { emit("ln", i, j, shifted.data[i * 4 + j]); } }
    for i in 3 { emit1("mean", i, mu.data[i]); emit1("var", i, varbuf.data[i]); }
}
