// xval/capi.goose -- a C ABI over the tensor package, for cross-validation.
//
// The point of this module is not to ship a stable ABI. It is to let an
// independent implementation of the same operators -- NumPy, Torch, a C host --
// drive this library over *its own* memory: every call takes the base pointer,
// the shape and the strides, so a transposed or broadcast NumPy array is passed
// as it lies in memory, with no copy and no repacking on the Python side.
//
// A view crosses as (data, shape, strides) in elements. `tensor::can_view_of`
// gates every argument, so a host that passes nonsense gets -1 instead of an
// abort: the exports re-check what the kernels check, because a kernel aborts.
//
// Opcodes are small integers so that one export covers a family. The tables are
// repeated in `ref/xt.py`; keep the two in step.
//
//   uni      0 neg  1 abs  2 relu  3 sqrt  4 exp  5 log  6 tanh
//            7 clamp(lo, hi)  8 fill(value)  9 add_scalar  10 mul_scalar
//   bin      0 add  1 sub  2 mul  3 div  4 maximum  5 minimum
//   reduce   0 sum  1 mean  2 max  3 min        (axes, keepdims)
//   all      0 sum  1 mean  2 max  3 min        (whole view -> out[0])
//   matmul   0 a@b  1 a@b^T  2 bmm
//   softmax  axis
//
// `uni` op 8 (fill) ignores `a`, which the host may pass as a zero-length slice.

namespace xval;

import std;
import tensor from "../tensor";

fn fits(data_len: i64, shape: const i64[:], steps: const i64[:]) -> bool {
    return tensor::can_view_of(data_len, shape, steps);
}

fn same_shape(a: const i64[:], b: const i64[:]) -> bool {
    if a.len != b.len { return false; }
    for i in a.len { if a[i] != b[i] { return false; } }
    return true;
}

// --- f32 ---------------------------------------------------------------------

export fn xt_uni_f32(op: i32, a: f32[:], ash: i64[:], ast: i64[:],
        out: f32[:], osh: i64[:], ost: i64[:], p0: f32, p1: f32) -> i32 {
    if !fits(out.len, osh, ost) { return -1; }
    var ov = tensor::view_of(out, osh, ost);
    if op == 8 {
        tensor::fill_into(ov, p0);
        return 0;
    }
    if !fits(a.len, ash, ast) { return -1; }
    if !same_shape(ash, osh) { return -1; }
    var av = tensor::view_of(a, ash, ast);
    if op == 0 { tensor::neg_into(ov, av); }
    else if op == 1 { tensor::abs_into(ov, av); }
    else if op == 2 { tensor::relu_into(ov, av); }
    else if op == 3 { tensor::sqrt_into(ov, av); }
    else if op == 4 { tensor::exp_into(ov, av); }
    else if op == 5 { tensor::log_into(ov, av); }
    else if op == 6 { tensor::tanh_into(ov, av); }
    else if op == 7 { tensor::clamp_into(ov, av, p0, p1); }
    else if op == 9 { tensor::add_scalar_into(ov, av, p0); }
    else if op == 10 { tensor::mul_scalar_into(ov, av, p0); }
    else { return -2; }
    return 0;
}

export fn xt_bin_f32(op: i32, a: f32[:], ash: i64[:], ast: i64[:],
        b: f32[:], bsh: i64[:], bst: i64[:],
        out: f32[:], osh: i64[:], ost: i64[:]) -> i32 {
    if !fits(a.len, ash, ast) || !fits(b.len, bsh, bst) { return -1; }
    if !fits(out.len, osh, ost) { return -1; }
    // The operators require identical shapes: a broadcast is a view with a
    // zero stride, which the host builds and passes here.
    if !same_shape(ash, bsh) || !same_shape(ash, osh) { return -1; }
    var av = tensor::view_of(a, ash, ast);
    var bv = tensor::view_of(b, bsh, bst);
    var ov = tensor::view_of(out, osh, ost);
    if op == 0 { tensor::add_into(ov, av, bv); }
    else if op == 1 { tensor::sub_into(ov, av, bv); }
    else if op == 2 { tensor::mul_into(ov, av, bv); }
    else if op == 3 { tensor::div_into(ov, av, bv); }
    else if op == 4 { tensor::maximum_into(ov, av, bv); }
    else if op == 5 { tensor::minimum_into(ov, av, bv); }
    else { return -2; }
    return 0;
}

export fn xt_reduce_f32(op: i32, src: f32[:], ssh: i64[:], sst: i64[:],
        axes: i64[:], keepdims: i32,
        out: f32[:], osh: i64[:], ost: i64[:]) -> i32 {
    if !fits(src.len, ssh, sst) || !fits(out.len, osh, ost) { return -1; }
    for i in axes.len {
        if axes[i] < 0 || axes[i] >= ssh.len { return -1; }
    }
    var sv = tensor::view_of(src, ssh, sst);
    var ov = tensor::view_of(out, osh, ost);
    if op == 0 { tensor::sum_into(ov, sv, axes, keepdims != 0); }
    else if op == 1 { tensor::mean_into(ov, sv, axes, keepdims != 0); }
    else if op == 2 { tensor::max_into(ov, sv, axes, keepdims != 0); }
    else if op == 3 { tensor::min_into(ov, sv, axes, keepdims != 0); }
    else { return -2; }
    return 0;
}

export fn xt_all_f32(op: i32, src: f32[:], ssh: i64[:], sst: i64[:],
        out: f32[:]) -> i32 {
    if !fits(src.len, ssh, sst) { return -1; }
    if out.len < 1 { return -1; }
    var sv = tensor::view_of(src, ssh, sst);
    if op == 0 { out[0] = tensor::sum_all(sv); }
    else if op == 1 { out[0] = tensor::mean_all(sv); }
    else if op == 2 { out[0] = tensor::max_all(sv); }
    else if op == 3 { out[0] = tensor::min_all(sv); }
    else { return -2; }
    return 0;
}

export fn xt_matmul_f32(op: i32, a: f32[:], ash: i64[:], ast: i64[:],
        b: f32[:], bsh: i64[:], bst: i64[:],
        out: f32[:], osh: i64[:], ost: i64[:]) -> i32 {
    if !fits(a.len, ash, ast) || !fits(b.len, bsh, bst) { return -1; }
    if !fits(out.len, osh, ost) { return -1; }
    if ash.len != osh.len || bsh.len != osh.len { return -1; }
    var av = tensor::view_of(a, ash, ast);
    var bv = tensor::view_of(b, bsh, bst);
    var ov = tensor::view_of(out, osh, ost);
    if op == 0 { tensor::matmul_into(ov, av, bv); }
    else if op == 1 { tensor::matmul_transb_into(ov, av, bv); }
    else if op == 2 { tensor::bmm_into(ov, av, bv); }
    else { return -2; }
    return 0;
}

export fn xt_softmax_f32(src: f32[:], ssh: i64[:], sst: i64[:], axis: i32,
        out: f32[:], osh: i64[:], ost: i64[:]) -> i32 {
    if !fits(src.len, ssh, sst) || !fits(out.len, osh, ost) { return -1; }
    if !same_shape(ssh, osh) { return -1; }
    if axis < 0 || axis >= ssh.len { return -1; }
    var sv = tensor::view_of(src, ssh, sst);
    var ov = tensor::view_of(out, osh, ost);
    tensor::softmax_axis_into(ov, sv, axis);
    return 0;
}

export fn xt_concat_f32(a: f32[:], ash: i64[:], ast: i64[:],
        b: f32[:], bsh: i64[:], bst: i64[:], axis: i32,
        out: f32[:], osh: i64[:], ost: i64[:]) -> i32 {
    if !fits(a.len, ash, ast) || !fits(b.len, bsh, bst) { return -1; }
    if !fits(out.len, osh, ost) { return -1; }
    if axis < 0 || axis >= ash.len || axis >= bsh.len { return -1; }
    var av = tensor::view_of(a, ash, ast);
    var bv = tensor::view_of(b, bsh, bst);
    var ov = tensor::view_of(out, osh, ost);
    tensor::concat_into(ov, av, bv, axis);
    return 0;
}

export fn xt_copy_f32(dst: f32[:], dsh: i64[:], dst_steps: i64[:],
        src: f32[:], ssh: i64[:], sst: i64[:]) -> i32 {
    if !fits(dst.len, dsh, dst_steps) || !fits(src.len, ssh, sst) { return -1; }
    if !same_shape(dsh, ssh) { return -1; }
    var dv = tensor::view_of(dst, dsh, dst_steps);
    var sv = tensor::view_of(src, ssh, sst);
    tensor::copy_into(dv, sv);
    return 0;
}

export fn xt_dot_f32(a: f32[:], ash: i64[:], ast: i64[:],
        b: f32[:], bsh: i64[:], bst: i64[:], out: f32[:]) -> i32 {
    if !fits(a.len, ash, ast) || !fits(b.len, bsh, bst) { return -1; }
    if out.len < 1 || !same_shape(ash, bsh) { return -1; }
    out[0] = tensor::dot(tensor::view_of(a, ash, ast), tensor::view_of(b, bsh, bst));
    return 0;
}

export fn xt_argmax_f32(src: f32[:], ssh: i64[:], sst: i64[:], out: i64[:]) -> i32 {
    if !fits(src.len, ssh, sst) { return -1; }
    if out.len < 1 { return -1; }
    out[0] = tensor::argmax_all(tensor::view_of(src, ssh, sst));
    return 0;
}

// --- f64 ---------------------------------------------------------------------
//
// The same operators, instantiated at f64: Goose checks a generic body per
// instantiation, so this is a second compile-time proof as well as a second
// numeric one. Only the families whose arithmetic differs by width are here;
// the f32 exports already cover the view machinery.

export fn xt_uni_f64(op: i32, a: f64[:], ash: i64[:], ast: i64[:],
        out: f64[:], osh: i64[:], ost: i64[:], p0: f64, p1: f64) -> i32 {
    if !fits(out.len, osh, ost) { return -1; }
    var ov = tensor::view_of(out, osh, ost);
    if op == 8 {
        tensor::fill_into(ov, p0);
        return 0;
    }
    if !fits(a.len, ash, ast) || !same_shape(ash, osh) { return -1; }
    var av = tensor::view_of(a, ash, ast);
    if op == 0 { tensor::neg_into(ov, av); }
    else if op == 1 { tensor::abs_into(ov, av); }
    else if op == 2 { tensor::relu_into(ov, av); }
    else if op == 3 { tensor::sqrt_into(ov, av); }
    else if op == 4 { tensor::exp_into(ov, av); }
    else if op == 5 { tensor::log_into(ov, av); }
    else if op == 6 { tensor::tanh_into(ov, av); }
    else if op == 7 { tensor::clamp_into(ov, av, p0, p1); }
    else if op == 9 { tensor::add_scalar_into(ov, av, p0); }
    else if op == 10 { tensor::mul_scalar_into(ov, av, p0); }
    else { return -2; }
    return 0;
}

export fn xt_bin_f64(op: i32, a: f64[:], ash: i64[:], ast: i64[:],
        b: f64[:], bsh: i64[:], bst: i64[:],
        out: f64[:], osh: i64[:], ost: i64[:]) -> i32 {
    if !fits(a.len, ash, ast) || !fits(b.len, bsh, bst) { return -1; }
    if !fits(out.len, osh, ost) { return -1; }
    if !same_shape(ash, bsh) || !same_shape(ash, osh) { return -1; }
    var av = tensor::view_of(a, ash, ast);
    var bv = tensor::view_of(b, bsh, bst);
    var ov = tensor::view_of(out, osh, ost);
    if op == 0 { tensor::add_into(ov, av, bv); }
    else if op == 1 { tensor::sub_into(ov, av, bv); }
    else if op == 2 { tensor::mul_into(ov, av, bv); }
    else if op == 3 { tensor::div_into(ov, av, bv); }
    else if op == 4 { tensor::maximum_into(ov, av, bv); }
    else if op == 5 { tensor::minimum_into(ov, av, bv); }
    else { return -2; }
    return 0;
}

export fn xt_reduce_f64(op: i32, src: f64[:], ssh: i64[:], sst: i64[:],
        axes: i64[:], keepdims: i32,
        out: f64[:], osh: i64[:], ost: i64[:]) -> i32 {
    if !fits(src.len, ssh, sst) || !fits(out.len, osh, ost) { return -1; }
    for i in axes.len {
        if axes[i] < 0 || axes[i] >= ssh.len { return -1; }
    }
    var sv = tensor::view_of(src, ssh, sst);
    var ov = tensor::view_of(out, osh, ost);
    if op == 0 { tensor::sum_into(ov, sv, axes, keepdims != 0); }
    else if op == 1 { tensor::mean_into(ov, sv, axes, keepdims != 0); }
    else if op == 2 { tensor::max_into(ov, sv, axes, keepdims != 0); }
    else if op == 3 { tensor::min_into(ov, sv, axes, keepdims != 0); }
    else { return -2; }
    return 0;
}

export fn xt_matmul_f64(op: i32, a: f64[:], ash: i64[:], ast: i64[:],
        b: f64[:], bsh: i64[:], bst: i64[:],
        out: f64[:], osh: i64[:], ost: i64[:]) -> i32 {
    if !fits(a.len, ash, ast) || !fits(b.len, bsh, bst) { return -1; }
    if !fits(out.len, osh, ost) { return -1; }
    if ash.len != osh.len || bsh.len != osh.len { return -1; }
    var av = tensor::view_of(a, ash, ast);
    var bv = tensor::view_of(b, bsh, bst);
    var ov = tensor::view_of(out, osh, ost);
    if op == 0 { tensor::matmul_into(ov, av, bv); }
    else if op == 1 { tensor::matmul_transb_into(ov, av, bv); }
    else if op == 2 { tensor::bmm_into(ov, av, bv); }
    else { return -2; }
    return 0;
}

export fn xt_dot_f64(a: f64[:], ash: i64[:], ast: i64[:],
        b: f64[:], bsh: i64[:], bst: i64[:], out: f64[:]) -> i32 {
    if !fits(a.len, ash, ast) || !fits(b.len, bsh, bst) { return -1; }
    if out.len < 1 || !same_shape(ash, bsh) { return -1; }
    out[0] = tensor::dot(tensor::view_of(a, ash, ast), tensor::view_of(b, bsh, bst));
    return 0;
}

export fn xt_all_f64(op: i32, src: f64[:], ssh: i64[:], sst: i64[:],
        out: f64[:]) -> i32 {
    if !fits(src.len, ssh, sst) { return -1; }
    if out.len < 1 { return -1; }
    var sv = tensor::view_of(src, ssh, sst);
    if op == 0 { out[0] = tensor::sum_all(sv); }
    else if op == 1 { out[0] = tensor::mean_all(sv); }
    else if op == 2 { out[0] = tensor::max_all(sv); }
    else if op == 3 { out[0] = tensor::min_all(sv); }
    else { return -2; }
    return 0;
}

// --- f16 ---------------------------------------------------------------------
//
// A half is a storage format, not an element type: these take u16 patterns and
// produce or consume f32. The whole 65536-entry table crosses in one call,
// because 65536 ctypes round trips would cost more than the conversion.

export fn xt_half_table(out: f32[:]) -> i32 {
    if out.len < 65536 { return -1; }
    var i: i64 = 0;
    while i < 65536 {
        out[i] = tensor::ts_h2f(i as u16);
        i += 1;
    }
    return 0;
}

export fn xt_half_encode_f32(src: f32[:], out: u16[:]) -> i32 {
    if out.len < src.len { return -1; }
    var i: i64 = 0;
    while i < src.len {
        out[i] = tensor::ts_f2h(src[i]);
        i += 1;
    }
    return 0;
}

export fn xt_half_decode_u16(src: u16[:], out: f32[:]) -> i32 {
    if out.len < src.len { return -1; }
    var i: i64 = 0;
    while i < src.len {
        out[i] = tensor::ts_h2f(src[i]);
        i += 1;
    }
    return 0;
}

export fn xt_half_dot(a: u16[:], b: u16[:], out: f32[:]) -> i32 {
    if a.len != b.len || out.len < 1 { return -1; }
    var dims: i64[1] = [a.len];
    var steps: i64[1] = [1];
    out[0] = tensor::half_dot(tensor::view_of(a, dims[..], steps[..]),
                              tensor::view_of(b, dims[..], steps[..]));
    return 0;
}

// act (m, k) f32 against w (n, k) f16: the projection an inference loop runs.
export fn xt_half_mm_transb(act: f32[:], w: u16[:], out: f32[:],
                            m: i64, k: i64, n: i64) -> i32 {
    if m < 0 || k < 0 || n < 0 { return -1; }
    if act.len != m * k || w.len != n * k || out.len != m * n { return -1; }
    tensor::half_matmul_transb_flat_k(out, act, w, m, k, n);
    return 0;
}

// The Goose reference conversion, exported separately so that the three
// implementations -- this one, the C `_Float16`, and the C software fallback --
// can be compared against numpy and against each other. They are supposed to be
// interchangeable, so a test that only exercises one of them would let the other
// two drift.
export fn xt_half_ref_table(out: f32[:]) -> i32 {
    if out.len < 65536 { return -1; }
    var i: i64 = 0;
    while i < 65536 {
        out[i] = tensor::half_to_f32(i as u16);
        i += 1;
    }
    return 0;
}

export fn xt_half_ref_encode(src: f32[:], out: u16[:]) -> i32 {
    if out.len < src.len { return -1; }
    var i: i64 = 0;
    while i < src.len {
        out[i] = tensor::f32_to_half(src[i]);
        i += 1;
    }
    return 0;
}
