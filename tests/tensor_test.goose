// tests/tensor_test.goose -- unit checks for the view-based tensor package.
//
//   goose run tests/tensor_test.goose
//
// Every check prints ok or FAIL; the process exits non-zero if any failed.
// f32, f64 and i32 cases exist on purpose: Goose checks a generic body per
// instantiation, so a function that compiles for f32 can still fail for i32.
//
// Aborts are not testable in-process: a violated precondition kills the process,
// so the `can_*` predicates are tested instead, and the aborting paths are
// covered by review rather than here.

import std;
import tensor from "..";

var passed: i64 = 0;
var failed: i64 = 0;

fn check(name: u8[:], ok: bool) {
    if ok {
        passed += 1;
        print("ok   ", name);
    } else {
        failed += 1;
        print("FAIL ", name);
    }
}

fn near(a: f32, b: f32) -> bool {
    return abs(a - b) <= 0.0005;
}

fn near64(a: f64, b: f64) -> bool {
    return abs(a - b) <= 0.000000001;
}


// Two f32 slices hold the same bits. Used instead of `near`, because the class
// of bug below is a one-ulp difference that a tolerance hides by construction.
fn bit_same(a: f32[:], b: f32[:]) -> bool {
    if a.len != b.len { return false; }
    for i in a.len { if a[i] != b[i] { return false; } }
    return true;
}

// --- path equivalence --------------------------------------------------------
//
// Every operator with more than one physical route must give the same answer on
// each of them. This family exists because it caught two: softmax normalised by
// a reciprocal on the kernel path and by a division on the strided one, and
// `dot` / `sum_all` used a four-stream tree when contiguous but one accumulator
// when not. Both land within a ulp, so every `near` check above passed while
// the result depended on how the caller built the view -- which is exactly the
// promise the package makes and the README repeats.

fn path_equivalence() {
    let rows: i64 = 16;
    let cols: i64 = 64;
    var src: f32[>..] = [];
    src.resize(rows * cols, 0.0);
    for i in rows * cols { src[i] = ((i * 37) % 2000) as f32 / 100.0 - 10.0; }
    var sv = tensor::contiguous(src[..], [rows, cols]);

    // softmax: flat kernel, stride-2 last axis (reference loop), and unit-stride
    // rows that are not consecutive (one kernel call per region).
    var d1: f32[>..] = []; d1.resize(rows * cols, 0.0);
    var d2: f32[>..] = []; d2.resize(rows * cols * 2, 0.0);
    var d3: f32[>..] = []; d3.resize(rows * (cols + 3), 0.0);
    var v1 = tensor::contiguous(d1[..], [rows, cols]);
    var v2 = tensor::view_of(d2[..], [rows, cols], [2 * cols, 2]);
    var v3 = tensor::view_of(d3[..], [rows, cols], [cols + 3, 1]);
    tensor::softmax_axis_into(v1, sv, 1);
    tensor::softmax_axis_into(v2, sv, 1);
    tensor::softmax_axis_into(v3, sv, 1);
    var e2: f32[>..] = []; e2.resize(rows * cols, 0.0);
    var e3: f32[>..] = []; e3.resize(rows * cols, 0.0);
    var c2 = tensor::contiguous(e2[..], [rows, cols]);
    var c3 = tensor::contiguous(e3[..], [rows, cols]);
    tensor::copy_into(c2, v2);
    tensor::copy_into(c3, v3);
    check("softmax: contiguous and stride-2 agree bit for bit", bit_same(d1[..], e2[..]));
    check("softmax: contiguous and row-padded agree bit for bit", bit_same(d1[..], e3[..]));

    var g1: f32[>..] = []; g1.resize(1000, 0.0);
    for i in 1000 { g1[i] = ((i * 17) % 700) as f32 / 100.0 - 3.0; }
    var g2: f32[>..] = []; g2.resize(2000, 0.0);
    for i in 1000 { g2[i * 2] = g1[i]; }
    let ga = tensor::contiguous(g1[..], [1000]);
    let gb = tensor::view_of(g2[..], [1000], [2]);
    check("dot: contiguous and strided agree bit for bit",
          tensor::dot(ga, ga) == tensor::dot(gb, gb));
    check("sum_all: contiguous and strided agree bit for bit",
          tensor::sum_all(ga) == tensor::sum_all(gb));
    check("max_all: contiguous and strided agree", tensor::max_all(ga) == tensor::max_all(gb));
    check("min_all: contiguous and strided agree", tensor::min_all(ga) == tensor::min_all(gb));

    // A reduction over axis 0 of a matrix, and the same elements reduced over
    // axis 1 of its transpose: one traversal order, two stride sets.
    var r1: f32[>..] = []; r1.resize(cols, 0.0);
    var r2: f32[>..] = []; r2.resize(cols, 0.0);
    var rr1 = tensor::contiguous(r1[..], [cols]);
    var rr2 = tensor::contiguous(r2[..], [cols]);
    tensor::sum_axis_into(rr1, sv, 0);
    tensor::sum_axis_into(rr2, tensor::transpose(sv), 1);
    check("sum: axis 0 of a matrix and axis 1 of its transpose agree",
          bit_same(r1[..], r2[..]));

    // One batch through `bmm` and the same product through `matmul`.
    var x: f32[>..] = []; x.resize(3 * 4, 0.0);
    var w: f32[>..] = []; w.resize(4 * 5, 0.0);
    for i in 12 { x[i] = (i % 5) as f32 * 0.25; }
    for i in 20 { w[i] = (i % 7) as f32 * 0.125; }
    var y1: f32[>..] = []; y1.resize(15, 0.0);
    var y2: f32[>..] = []; y2.resize(15, 0.0);
    var xv = tensor::contiguous(x[..], [3, 4]);
    var wv = tensor::contiguous(w[..], [4, 5]);
    var q1 = tensor::contiguous(y1[..], [3, 5]);
    tensor::matmul_into(q1, xv, wv);
    var xb = tensor::reshape(xv, [1, 3, 4]);
    var wb = tensor::reshape(wv, [1, 4, 5]);
    var q2 = tensor::contiguous(y2[..], [3, 5]);
    var yb = tensor::reshape(q2, [1, 3, 5]);
    tensor::bmm_into(yb, xb, wb);
    check("bmm over one batch equals matmul bit for bit", bit_same(y1[..], y2[..]));

    // `linear` fuses the projection and its bias. It must equal the two
    // operators it replaces, not merely approximate them.
    var lx: f32[>..] = []; lx.resize(16 * 24, 0.0);
    for i in 16 * 24 { lx[i] = (i % 13) as f32 * 0.75 - 4.0; }
    var lw: f32[>..] = []; lw.resize(20 * 24, 0.0);
    for i in 20 * 24 { lw[i] = (i % 11) as f32 * 0.5 - 2.0; }
    var lb: f32[>..] = []; lb.resize(20, 0.0);
    for i in 20 { lb[i] = (i % 7) as f32 * 0.25; }
    var l1: f32[>..] = []; l1.resize(16 * 20, 0.0);
    var l2: f32[>..] = []; l2.resize(16 * 20, 0.0);
    var lxv = tensor::contiguous(lx[..], [16, 24]);
    var lwv = tensor::contiguous(lw[..], [20, 24]);
    var lbv = tensor::contiguous(lb[..], [20]);
    var lo1 = tensor::contiguous(l1[..], [16, 20]);
    var lo2 = tensor::contiguous(l2[..], [16, 20]);
    tensor::linear_into(lo1, lxv, lwv, lbv);
    tensor::matmul_transb_into(lo2, lxv, lwv);
    for i in 16 { for j in 20 { l2[i * 20 + j] += lb[j]; } }
    check("linear equals matmul_transb plus a bias add bit for bit",
          bit_same(l1[..], l2[..]));

    // Transcendentals: the same values through the flat path and through the
    // per-run path. Both call the same libm function on the same input, so the
    // only possible difference is the address arithmetic -- which is exactly
    // what the contiguous path was added to avoid, not to change.
    var t1: f32[>..] = []; t1.resize(rows * cols, 0.0);
    for i in rows * cols { t1[i] = (i % 50) as f32 / 10.0 + 0.5; }
    var ts = tensor::contiguous(t1[..], [rows, cols]);
    var t2: f32[>..] = []; t2.resize(rows * cols * 2, 0.0);
    for i in rows * cols { t2[i * 2] = t1[i]; }
    var tss = tensor::view_of(t2[..], [rows, cols], [2 * cols, 2]);
    var td1: f32[>..] = []; td1.resize(rows * cols, 0.0);
    var td2: f32[>..] = []; td2.resize(rows * cols, 0.0);
    var tv1 = tensor::contiguous(td1[..], [rows, cols]);
    var tv2 = tensor::contiguous(td2[..], [rows, cols]);
    tensor::exp_into(tv1, ts);
    tensor::exp_into(tv2, tss);
    check("exp: contiguous and strided source agree bit for bit",
          bit_same(td1[..], td2[..]));
    tensor::sqrt_into(tv1, ts);
    tensor::sqrt_into(tv2, tss);
    check("sqrt: contiguous and strided source agree bit for bit",
          bit_same(td1[..], td2[..]));
    tensor::tanh_into(tv1, ts);
    tensor::tanh_into(tv2, tss);
    check("tanh: contiguous and strided source agree bit for bit",
          bit_same(td1[..], td2[..]));
}

fn main() {
    // --- construction, indexing, contiguity ---------------------------------
    var a: f32[6] = [1.0, 2.0, 3.0, 4.0, 5.0, 6.0];
    var av = tensor::contiguous(a[..], [2, 3]);
    check("numel", tensor::numel(av) == 6);
    check("rank", av.rank == 2);
    check("shape", av.shape[0] == 2 && av.shape[1] == 3);
    check("strides", av.strides[0] == 3 && av.strides[1] == 1);
    check("is_contiguous", tensor::is_contiguous(av));
    check("span of a contiguous view", tensor::span(av) == 6);

    var idx: i64[2] = [1, 2];
    check("get", tensor::get(av, idx) == 6.0);
    tensor::set(av, idx, 9.0);
    check("set", tensor::get(av, idx) == 9.0);
    tensor::set(av, idx, 6.0);

    let flat = tensor::reshape(av, [3, 2]);
    var flat_idx: i64[2] = [1, 0];
    check("reshape", tensor::get(flat, flat_idx) == 3.0 && flat.shape[1] == 2);
    check("flatten", tensor::numel(tensor::flatten(av)) == 6);

    // --- elementwise, contiguous fast path ----------------------------------
    var xs: f32[6] = [1.0, 2.0, 3.0, 4.0, 5.0, 6.0];
    var ys: f32[6] = [10.0, 20.0, 30.0, 40.0, 50.0, 60.0];
    var ds: f32[6] = [0.0, 0.0, 0.0, 0.0, 0.0, 0.0];
    var dv = tensor::contiguous(ds[..], [2, 3]);
    tensor::add_into(dv,
        tensor::contiguous(xs[..], [2, 3]),
        tensor::contiguous(ys[..], [2, 3]));
    check("add", ds[0] == 11.0 && ds[5] == 66.0);

    tensor::sub_into(dv,
        tensor::contiguous(ys[..], [2, 3]),
        tensor::contiguous(xs[..], [2, 3]));
    check("sub", ds[0] == 9.0 && ds[5] == 54.0);

    tensor::mul_into(dv,
        tensor::contiguous(xs[..], [2, 3]),
        tensor::contiguous(ys[..], [2, 3]));
    check("mul", ds[0] == 10.0 && ds[5] == 360.0);

    tensor::div_into(dv,
        tensor::contiguous(ys[..], [2, 3]),
        tensor::contiguous(xs[..], [2, 3]));
    check("div", ds[0] == 10.0 && ds[5] == 10.0);

    tensor::fill_into(dv, 0.0);
    check("fill", ds[0] == 0.0 && ds[5] == 0.0);

    var lo: f32[3] = [1.0, 2.0, 3.0];
    var hi: f32[3] = [3.0, 1.0, 4.0];
    var mxo: f32[3] = [0.0, 0.0, 0.0];
    var mxv = tensor::contiguous(mxo[..], [3]);
    tensor::maximum_into(mxv,
        tensor::contiguous(lo[..], [3]),
        tensor::contiguous(hi[..], [3]));
    check("maximum", mxo[0] == 3.0 && mxo[1] == 2.0 && mxo[2] == 4.0);
    tensor::minimum_into(mxv,
        tensor::contiguous(lo[..], [3]),
        tensor::contiguous(hi[..], [3]));
    check("minimum", mxo[0] == 1.0 && mxo[1] == 1.0 && mxo[2] == 3.0);

    // --- scalar and unary ----------------------------------------------------
    tensor::add_scalar_into(mxv, tensor::contiguous(lo[..], [3]), 10.0);
    check("add_scalar", mxo[0] == 11.0 && mxo[2] == 13.0);
    tensor::mul_scalar_into(mxv, tensor::contiguous(lo[..], [3]), 2.0);
    check("mul_scalar", mxo[0] == 2.0 && mxo[2] == 6.0);

    var acc: f32[3] = [1.0, 1.0, 1.0];
    var accv = tensor::contiguous(acc[..], [3]);
    tensor::axpy_into(accv, tensor::contiguous(lo[..], [3]), 2.0);
    check("axpy", acc[0] == 3.0 && acc[1] == 5.0 && acc[2] == 7.0);

    var signed: f32[3] = [-1.0, 2.0, -3.0];
    tensor::neg_into(mxv, tensor::contiguous(signed[..], [3]));
    check("neg", mxo[0] == 1.0 && mxo[2] == 3.0);
    tensor::abs_into(mxv, tensor::contiguous(signed[..], [3]));
    check("abs", mxo[0] == 1.0 && mxo[2] == 3.0);

    var clamp_in: f32[3] = [-2.0, 0.0, 5.0];
    tensor::clamp_into(mxv, tensor::contiguous(clamp_in[..], [3]), -1.0, 3.0);
    check("clamp", mxo[0] == -1.0 && mxo[1] == 0.0 && mxo[2] == 3.0);

    var relu_in: f32[3] = [-1.0, 0.0, 2.0];
    tensor::relu_into(mxv, tensor::contiguous(relu_in[..], [3]));
    check("relu", mxo[0] == 0.0 && mxo[1] == 0.0 && mxo[2] == 2.0);

    var squares: f32[2] = [4.0, 9.0];
    var roots: f32[2] = [0.0, 0.0];
    var rv = tensor::contiguous(roots[..], [2]);
    tensor::sqrt_into(rv, tensor::contiguous(squares[..], [2]));
    check("sqrt", roots[0] == 2.0 && roots[1] == 3.0);

    var zeros_in: f32[2] = [0.0, 0.0];
    tensor::exp_into(rv, tensor::contiguous(zeros_in[..], [2]));
    check("exp", near(roots[0], 1.0) && near(roots[1], 1.0));
    var ones_in: f32[2] = [1.0, 1.0];
    tensor::log_into(rv, tensor::contiguous(ones_in[..], [2]));
    check("log", near(roots[0], 0.0) && near(roots[1], 0.0));
    tensor::tanh_into(rv, tensor::contiguous(zeros_in[..], [2]));
    check("tanh", near(roots[0], 0.0));

    var big: f32[2] = [20.0, 20.0];
    tensor::tanh_into(rv, tensor::contiguous(big[..], [2]));
    check("tanh saturates", near(roots[0], 1.0));

    // --- broadcast as a view, then elementwise ------------------------------
    var row: f32[3] = [10.0, 20.0, 30.0];
    var rw = tensor::contiguous(row[..], [3]);
    var rb = tensor::broadcast_to(rw, [2, 3]);
    check("broadcast stride is 0", rb.strides[0] == 0 && rb.strides[1] == 1);
    check("broadcast is not contiguous", !tensor::is_contiguous(rb));
    check("can_broadcast_to", tensor::can_broadcast_to(rw, [2, 3]));
    check("can_broadcast_to rejects a wider axis",
        !tensor::can_broadcast_to(tensor::contiguous(a[..], [2, 3]), [3]));
    tensor::add_into(dv, tensor::contiguous(xs[..], [2, 3]), rb);
    check("add broadcast", ds[0] == 11.0 && ds[3] == 14.0 && ds[5] == 36.0);

    // --- transpose is a view; matmul reads through strides -------------------
    var m: f32[6] = [1.0, 2.0, 3.0, 4.0, 5.0, 6.0];        // (2,3)
    var n: f32[6] = [7.0, 8.0, 9.0, 10.0, 11.0, 12.0];     // (3,2)
    var out: f32[4] = [0.0, 0.0, 0.0, 0.0];
    var ov = tensor::contiguous(out[..], [2, 2]);
    tensor::matmul_into(ov,
        tensor::contiguous(m[..], [2, 3]),
        tensor::contiguous(n[..], [3, 2]));
    check("matmul", out[0] == 58.0 && out[1] == 64.0 && out[2] == 139.0 && out[3] == 154.0);
    check("can_matmul", tensor::can_matmul(tensor::contiguous(m[..], [2, 3]),
                                           tensor::contiguous(n[..], [3, 2])));
    check("can_matmul rejects a mismatch", !tensor::can_matmul(
        tensor::contiguous(m[..], [3, 2]), tensor::contiguous(n[..], [3, 2])));

    var mt = tensor::transpose(tensor::contiguous(m[..], [2, 3]));
    check("transpose shape", mt.shape[0] == 3 && mt.shape[1] == 2);
    var t01: i64[2] = [0, 1];
    var t10: i64[2] = [1, 0];
    check("transpose values", tensor::get(mt, t01) == 4.0 && tensor::get(mt, t10) == 2.0);
    check("transpose span", tensor::span(mt) == 6);

    // A strided left operand exercises matmul's reference path: n transposed is
    // (2,3) holding [[7,9,11],[8,10,12]].
    var mstr: f32[4] = [0.0, 0.0, 0.0, 0.0];
    var mstrv = tensor::contiguous(mstr[..], [2, 2]);
    tensor::matmul_into(mstrv,
        tensor::transpose(tensor::contiguous(n[..], [3, 2])),
        tensor::contiguous(m[..], [3, 2]));
    check("matmul with a transposed left", mstr[0] == 89.0 && mstr[3] == 128.0);

    // x (1,3) @ w (2,3)^T: the GGUF (out, in) weight, used in place.
    var w: f32[6] = [7.0, 8.0, 9.0, 10.0, 11.0, 12.0];
    var xr: f32[3] = [1.0, 2.0, 3.0];
    var proj: f32[2] = [0.0, 0.0];
    var pv = tensor::contiguous(proj[..], [1, 2]);
    tensor::matmul_transb_into(pv,
        tensor::contiguous(xr[..], [1, 3]),
        tensor::contiguous(w[..], [2, 3]));
    check("matmul_transb", proj[0] == 50.0 && proj[1] == 68.0);

    // The same weight stored column-major: strides[1] != 1, so the strided
    // fallback must give the same answer.
    var wcol: f32[6] = [7.0, 10.0, 8.0, 11.0, 9.0, 12.0];  // (3,2) -> (2,3) view
    var proj2: f32[2] = [0.0, 0.0];
    var pv2 = tensor::contiguous(proj2[..], [1, 2]);
    tensor::matmul_transb_into(pv2,
        tensor::contiguous(xr[..], [1, 3]),
        tensor::transpose(tensor::contiguous(wcol[..], [3, 2])));
    check("matmul_transb strided fallback", proj2[0] == 50.0 && proj2[1] == 68.0);

    // --- batched matmul ------------------------------------------------------
    var ba: f32[8] = [1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0];
    var bb: f32[8] = [1.0, 0.0, 0.0, 1.0, 2.0, 0.0, 0.0, 2.0];
    var bo: f32[8] = [0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0];
    var bov = tensor::contiguous(bo[..], [2, 2, 2]);
    tensor::bmm_into(bov,
        tensor::contiguous(ba[..], [2, 2, 2]),
        tensor::contiguous(bb[..], [2, 2, 2]));
    check("bmm", bo[0] == 1.0 && bo[4] == 10.0 && bo[7] == 16.0);

    // Non-contiguous right operand: batch 1 is [[0,2],[2,0]], so
    // ba1 @ b = [[12,10],[16,14]].
    var bbt: f32[8] = [1.0, 0.0, 0.0, 1.0, 0.0, 2.0, 2.0, 0.0];
    var bo2: f32[8] = [0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0];
    var bo2v = tensor::contiguous(bo2[..], [2, 2, 2]);
    var bbt3 = tensor::transpose(tensor::contiguous(bbt[..], [2, 2, 2]));
    tensor::bmm_into(bo2v, tensor::contiguous(ba[..], [2, 2, 2]), bbt3);
    check("bmm strided right", bo2[0] == 1.0 && bo2[4] == 12.0 && bo2[7] == 14.0);

    // --- narrow, rows, permute, squeeze --------------------------------------
    var r1 = tensor::rows(tensor::contiguous(m[..], [2, 3]), 1, 2);
    check("rows shape", r1.shape[0] == 1 && r1.shape[1] == 3);
    check("rows value", r1.data[0] == 4.0 && r1.data[2] == 6.0);

    // rows on a transposed view: the data span is not rows * columns.
    let mt0 = tensor::rows(mt, 0, 1);
    var mt0_idx: i64[2] = [0, 1];
    check("rows on a transposed view", tensor::get(mt0, mt0_idx) == 4.0);

    let mid = tensor::narrow(av, 1, 1, 2);
    var mid_idx: i64[2] = [1, 1];
    check("narrow mid axis", mid.shape[0] == 2 && mid.shape[1] == 2);
    check("narrow value", tensor::get(mid, mid_idx) == 6.0);

    var cube: f32[24] = [0.0, 1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0,
                         8.0, 9.0, 10.0, 11.0, 12.0, 13.0, 14.0, 15.0,
                         16.0, 17.0, 18.0, 19.0, 20.0, 21.0, 22.0, 23.0];
    let cube_v = tensor::contiguous(cube[..], [2, 3, 4]);
    var ord: i64[3] = [2, 0, 1];
    let pv3 = tensor::permute(cube_v, ord[..]);
    check("permute shape", pv3.shape[0] == 4 && pv3.shape[1] == 2 && pv3.shape[2] == 3);
    var p_idx: i64[3] = [1, 1, 2];
    // permuted[1,1,2] reads cube at (axis0=1, axis1=2, axis2=1) = 12 + 8 + 1.
    check("permute value", tensor::get(pv3, p_idx) == 21.0);

    let un = tensor::unsqueeze(tensor::contiguous(m[..], [2, 3]), 1);
    check("unsqueeze shape", un.rank == 3 && un.shape[1] == 1);
    check("unsqueeze stays contiguous", tensor::is_contiguous(un));
    let sq = tensor::squeeze(un, 1);
    check("squeeze restores", sq.rank == 2 && sq.shape[0] == 2 && sq.shape[1] == 3);

    // --- concat --------------------------------------------------------------
    var ca: f32[4] = [1.0, 2.0, 3.0, 4.0];
    var cb: f32[4] = [5.0, 6.0, 7.0, 8.0];
    var c0: f32[8] = [0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0];
    var c0v = tensor::contiguous(c0[..], [4, 2]);
    tensor::concat_into(c0v,
        tensor::contiguous(ca[..], [2, 2]),
        tensor::contiguous(cb[..], [2, 2]), 0);
    check("concat axis 0", c0[0] == 1.0 && c0[3] == 4.0 && c0[7] == 8.0);

    var c1: f32[8] = [0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0];
    var c1v = tensor::contiguous(c1[..], [2, 4]);
    tensor::concat_into(c1v,
        tensor::contiguous(ca[..], [2, 2]),
        tensor::contiguous(cb[..], [2, 2]), 1);
    check("concat axis 1", c1[0] == 1.0 && c1[1] == 2.0 && c1[2] == 5.0 && c1[7] == 8.0);

    // Transposed sources take the generic path: rows are columns.
    var cts: f32[8] = [0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0];
    var ctsv = tensor::contiguous(cts[..], [4, 2]);
    tensor::concat_into(ctsv,
        tensor::transpose(tensor::contiguous(ca[..], [2, 2])),
        tensor::transpose(tensor::contiguous(cb[..], [2, 2])), 0);
    check("concat of transposed views",
        cts[0] == 1.0 && cts[1] == 3.0 && cts[2] == 2.0 && cts[7] == 8.0);

    // --- dot -----------------------------------------------------------------
    check("dot", tensor::dot(tensor::contiguous(xs[..], [2, 3]),
                             tensor::contiguous(ys[..], [2, 3])) == 910.0);
    // Strided operands: two (3,2) transposed views have shape (2,3) and dots 6.
    check("dot strided", tensor::dot(mt, mt) == 91.0);
    check("dot of a longer vector", tensor::dot(tensor::contiguous(a[..], [6]),
                                                tensor::contiguous(a[..], [6])) == 91.0);

    // --- reductions ----------------------------------------------------------
    check("sum_all", tensor::sum_all(tensor::contiguous(m[..], [2, 3])) == 21.0);
    check("max_all", tensor::max_all(tensor::contiguous(m[..], [2, 3])) == 6.0);
    check("min_all", tensor::min_all(tensor::contiguous(m[..], [2, 3])) == 1.0);
    check("mean_all", tensor::mean_all(tensor::contiguous(m[..], [2, 3])) == 3.5);
    check("argmax_all", tensor::argmax_all(tensor::contiguous(m[..], [2, 3])) == 5);
    check("sum_all strided", tensor::sum_all(mt) == 21.0);
    check("max_all strided", tensor::max_all(mt) == 6.0);

    var sums: f32[2] = [0.0, 0.0];
    var sv = tensor::contiguous(sums[..], [2]);
    tensor::sum_axis_into(sv, tensor::contiguous(m[..], [2, 3]), 1);
    check("sum_axis", sums[0] == 6.0 && sums[1] == 15.0);

    tensor::mean_axis_into(sv, tensor::contiguous(m[..], [2, 3]), 1);
    check("mean_axis", sums[0] == 2.0 && sums[1] == 5.0);

    tensor::sum_axis_into(sv, mt, 0);
    check("sum_axis strided source", sums[0] == 6.0 && sums[1] == 15.0);

    // Rank-3: (2,3,4) holding i*12 + j*4 + k.
    let c3 = tensor::contiguous(cube[..], [2, 3, 4]);
    var ax01: i64[2] = [0, 1];
    var ax2:  i64[1] = [2];
    var ax0:  i64[1] = [0];
    var ax1:  i64[1] = [1];

    var red4: f32[4] = [0.0, 0.0, 0.0, 0.0];
    var red4v = tensor::contiguous(red4[..], [4]);
    tensor::sum_into(red4v, c3, ax01[..], false);
    check("sum over two axes", red4[0] == 60.0 && red4[3] == 78.0);

    var keep: f32[6] = [0.0, 0.0, 0.0, 0.0, 0.0, 0.0];
    var keepv = tensor::contiguous(keep[..], [2, 3, 1]);
    tensor::sum_into(keepv, c3, ax2[..], true);
    check("sum with keepdims", keep[0] == 6.0 && keep[5] == 86.0);

    var max2: f32[8] = [0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0];
    var max2v = tensor::contiguous(max2[..], [2, 4]);
    tensor::max_into(max2v, c3, ax1[..], false);
    check("max over an axis", max2[0] == 8.0 && max2[7] == 23.0);

    var min2: f32[12] = [0.0, 0.0, 0.0, 0.0, 0.0, 0.0,
                         0.0, 0.0, 0.0, 0.0, 0.0, 0.0];
    var min2v = tensor::contiguous(min2[..], [3, 4]);
    tensor::min_into(min2v, c3, ax0[..], false);
    check("min over an axis", min2[0] == 0.0 && min2[11] == 11.0);

    var mean2: f32[6] = [0.0, 0.0, 0.0, 0.0, 0.0, 0.0];
    var mean2v = tensor::contiguous(mean2[..], [2, 3]);
    tensor::mean_into(mean2v, c3, ax2[..], false);
    check("mean over an axis", mean2[0] == 1.5 && mean2[5] == 21.5);

    // --- strided run paths ---------------------------------------------------
    // A column broadcast has a 0 stride on the last axis: the scalar-kernel run
    // path, not the flat one.
    var colbuf: f32[2] = [10.0, 20.0];
    let colv = tensor::unsqueeze(tensor::contiguous(colbuf[..], [2]), 1);
    let colb = tensor::broadcast_to(colv, [2, 3]);
    check("column broadcast stride is 0", colb.strides[1] == 0);
    tensor::add_into(dv, tensor::contiguous(m[..], [2, 3]), colb);
    check("add column broadcast", ds[0] == 11.0 && ds[2] == 13.0 && ds[3] == 24.0);

    // fill, copy and axpy through a transposed destination.
    var tbuf: f32[6] = [0.0, 0.0, 0.0, 0.0, 0.0, 0.0];
    var tb = tensor::transpose(tensor::contiguous(tbuf[..], [3, 2]));
    tensor::fill_into(tb, 2.0);
    check("fill a strided view", tbuf[0] == 2.0 && tbuf[5] == 2.0);

    var src2: f32[6] = [1.0, 2.0, 3.0, 4.0, 5.0, 6.0];
    var dst2: f32[6] = [0.0, 0.0, 0.0, 0.0, 0.0, 0.0];
    var dst2t = tensor::transpose(tensor::contiguous(dst2[..], [3, 2]));
    tensor::copy_into(dst2t, tensor::transpose(tensor::contiguous(src2[..], [3, 2])));
    check("copy into a strided view", dst2[0] == 1.0 && dst2[5] == 6.0);

    tensor::axpy_into(tb, tensor::transpose(tensor::contiguous(src2[..], [3, 2])), 2.0);
    check("axpy on a strided view", tbuf[0] == 4.0 && tbuf[5] == 14.0);

    tensor::add_scalar_into(tb, tensor::transpose(tensor::contiguous(src2[..], [3, 2])), 1.0);
    check("add_scalar on a strided view", tbuf[0] == 2.0 && tbuf[5] == 7.0);

    // --- matmul with a wide output (the four-column kernel path) -------------
    var wide_b: f32[15] = [1.0, 1.0, 1.0, 1.0, 1.0,
                           1.0, 1.0, 1.0, 1.0, 1.0,
                           1.0, 1.0, 1.0, 1.0, 1.0];
    var wide_o: f32[10] = [0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0];
    var wide_ov = tensor::contiguous(wide_o[..], [2, 5]);
    tensor::matmul_into(wide_ov,
        tensor::contiguous(m[..], [2, 3]),
        tensor::contiguous(wide_b[..], [3, 5]));
    check("matmul wide output", wide_o[0] == 6.0 && wide_o[4] == 6.0
                                && wide_o[5] == 15.0 && wide_o[9] == 15.0);

    var scalar: f32[1] = [0.0];
    var scalar_v = tensor::contiguous(scalar[..], [1]);
    var no_axes: i64[0] = [];
    tensor::sum_into(scalar_v, c3, no_axes[..], false);
    check("full reduction", scalar[0] == 276.0);

    var scalar_kd: f32[1] = [0.0];
    var scalar_kdv = tensor::contiguous(scalar_kd[..], [1, 1, 1]);
    tensor::sum_into(scalar_kdv, c3, no_axes[..], true);
    check("full reduction with keepdims", scalar_kd[0] == 276.0);

    // --- softmax -------------------------------------------------------------
    var logits: f32[3] = [1.0, 2.0, 3.0];
    var probs: f32[3] = [0.0, 0.0, 0.0];
    var probv = tensor::contiguous(probs[..], [3]);
    tensor::softmax_into(probv, tensor::contiguous(logits[..], [3]));
    check("softmax values", near(probs[0], 0.09003) && near(probs[1], 0.24473)
                            && near(probs[2], 0.66524));
    check("softmax sums to 1", near(probs[0] + probs[1] + probs[2], 1.0));

    var bigl: f32[2] = [1000.0, 1001.0];
    var bigp: f32[2] = [0.0, 0.0];
    var bigpv = tensor::contiguous(bigp[..], [2]);
    tensor::softmax_into(bigpv, tensor::contiguous(bigl[..], [2]));
    check("softmax is stable", near(bigp[0], 0.26894) && near(bigp[1], 0.73106));

    // Rows of a (2,3) logit matrix, and the column form on axis 0.
    var mat_p: f32[6] = [0.0, 0.0, 0.0, 0.0, 0.0, 0.0];
    var mat_pv = tensor::contiguous(mat_p[..], [2, 3]);
    tensor::softmax_into(mat_pv, tensor::contiguous(m[..], [2, 3]));
    check("softmax rows sum to 1",
        near(mat_p[0] + mat_p[1] + mat_p[2], 1.0)
        && near(mat_p[3] + mat_p[4] + mat_p[5], 1.0));

    tensor::softmax_axis_into(mat_pv, tensor::contiguous(m[..], [2, 3]), 0);
    check("softmax axis 0 sums to 1", near(mat_p[0] + mat_p[3], 1.0));

    var strided_p: f32[6] = [0.0, 0.0, 0.0, 0.0, 0.0, 0.0];
    var strided_pv = tensor::contiguous(strided_p[..], [3, 2]);
    tensor::softmax_into(strided_pv, mt);
    check("softmax of a strided source",
        near(strided_p[0] + strided_p[1], 1.0)
        && near(strided_p[4] + strided_p[5], 1.0));

    // --- buffer --------------------------------------------------------------
    // Views are taken per call: one held across `reserve` would borrow the
    // growable, and the compiler rejects growing a borrowed buffer.
    var buf = tensor::buffer<f32>();
    tensor::zeros(buf, [2, 3]);
    check("buffer zeros", tensor::buffer_numel(buf) == 6);
    check("buffer view shape",
        tensor::view(buf).rank == 2 && tensor::view(buf).shape[1] == 3);
    check("buffer is zeroed", tensor::sum_all(tensor::view(buf)) == 0.0);

    buf.data[5] = 5.0;
    tensor::reserve(buf, [2, 3]);
    check("reserve keeps storage and values", buf.data[5] == 5.0);

    tensor::filled(buf, [3], 7.0);
    check("buffer filled", buf.data.len == 3 && buf.data[0] == 7.0 && buf.data[2] == 7.0);
    check("buffer reshapes in place", buf.rank == 1 && buf.shape[0] == 3);

    var ibuf = tensor::buffer<i32>();
    tensor::zeros(ibuf, [2, 2]);
    check("i32 buffer", ibuf.data.len == 4 && ibuf.data[3] == 0);

    var dbuf = tensor::buffer<f64>();
    tensor::filled(dbuf, [2], 1.25);
    check("f64 buffer", dbuf.data[1] == 1.25);

    // --- generic over an integer element type -------------------------------
    var ia: i32[4] = [1, 2, 3, 4];
    var ib: i32[4] = [10, 20, 30, 40];
    var id: i32[4] = [0, 0, 0, 0];
    var idv = tensor::contiguous(id[..], [2, 2]);
    tensor::add_into(idv,
        tensor::contiguous(ia[..], [2, 2]),
        tensor::contiguous(ib[..], [2, 2]));
    check("i32 add", id[0] == 11 && id[3] == 44);
    check("i32 sum", tensor::sum_all(tensor::contiguous(ia[..], [4])) == 10);
    check("i32 dot", tensor::dot(tensor::contiguous(ia[..], [4]),
                                 tensor::contiguous(ib[..], [4])) == 300);
    tensor::clamp_into(idv,
        tensor::contiguous(ib[..], [2, 2]), 15, 35);
    check("i32 clamp", id[0] == 15 && id[3] == 35);
    tensor::relu_into(idv, tensor::contiguous(ia[..], [2, 2]));
    check("i32 relu", id[0] == 1 && id[3] == 4);
    check("i32 max_all", tensor::max_all(tensor::contiguous(ib[..], [2, 2])) == 40);

    // --- generic over f64 ----------------------------------------------------
    var da: f64[2] = [1.5, 2.5];
    var db: f64[2] = [0.5, 0.5];
    var dd: f64[2] = [0.0, 0.0];
    var ddv = tensor::contiguous(dd[..], [2]);
    tensor::add_into(ddv,
        tensor::contiguous(da[..], [2]),
        tensor::contiguous(db[..], [2]));
    check("f64 add", dd[0] == 2.0 && dd[1] == 3.0);
    check("f64 dot", tensor::dot(tensor::contiguous(da[..], [2]),
                                 tensor::contiguous(da[..], [2])) == 8.5);
    tensor::sqrt_into(ddv, tensor::contiguous(da[..], [2]));
    check("f64 sqrt", near64(dd[0], 1.224744871391589));

    // --- view_of: a layout the caller brings ---------------------------------
    var base: f32[8] = [1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0];
    var dims2: i64[2] = [2, 3];
    var steps2: i64[2] = [3, 1];
    var vf = tensor::view_of(base[..], dims2, steps2);
    check("view_of row-major", vf.rank == 2 && vf.shape[1] == 3 && vf.strides[0] == 3);
    check("view_of trims to span", vf.data.len == 6);
    check("view_of reads", tensor::get(vf, [1, 2]) == 6.0);

    // A zero stride is a broadcast axis: three rows, one element read each time.
    var bshape: i64[2] = [3, 3];
    var bsteps: i64[2] = [0, 1];
    var vbc = tensor::view_of(base[..], bshape, bsteps);
    check("view_of zero stride repeats", tensor::get(vbc, [2, 1]) == 2.0);
    check("view_of zero stride is not contiguous", !tensor::is_contiguous(vbc));

    // The layout transpose() produces, built by hand.
    var tshape: i64[2] = [3, 2];
    var tsteps: i64[2] = [1, 3];
    var vtr = tensor::view_of(base[..], tshape, tsteps);
    var vct = tensor::contiguous(base[0..6], [2, 3]);
    check("view_of agrees with transpose",
          tensor::get(vtr, [2, 1]) == tensor::get(tensor::transpose(vct), [2, 1]));

    check("can_view_of accepts what fits", tensor::can_view_of(6, dims2, steps2));
    check("can_view_of rejects a short buffer", !tensor::can_view_of(5, dims2, steps2));
    var negsteps: i64[2] = [-1, 1];
    check("can_view_of rejects a negative stride", !tensor::can_view_of(8, dims2, negsteps));
    var mismatched: i64[3] = [2, 3, 1];
    check("can_view_of rejects a length mismatch",
          !tensor::can_view_of(8, dims2, mismatched));

    // --- f16 as a storage format ---------------------------------------------
    //
    // The conversion is checked exhaustively against numpy in xval/half.py; here
    // are the values whose bits are worth naming, plus the two operators.
    check("half 1.0 decodes", tensor::half_to_f32(0x3C00) == 1.0);
    check("half -2.0 decodes", tensor::half_to_f32(0xC000) == -2.0);
    check("half smallest subnormal is 2^-24",
          tensor::half_to_f32(0x0001) == 5.9604644775390625e-08);
    check("half +inf decodes", tensor::half_to_f32(0x7C00) > 1.0e30);
    check("half NaN decodes to NaN", tensor::half_to_f32(0x7E01) != tensor::half_to_f32(0x7E01));
    check("half 1.0 encodes", tensor::f32_to_half(1.0) == 0x3C00);
    var negzero: f32 = 0.0;
    negzero = negzero * -1.0;
    check("half -0.0 keeps its sign", tensor::f32_to_half(negzero) == 0x8000);
    check("half 65504 is the largest finite", tensor::f32_to_half(65504.0) == 0x7BFF);
    check("half overflows to inf above 65520", tensor::f32_to_half(65520.0) == 0x7C00);
    // 1 + 2^-11 is exactly halfway between 1.0 and the next half; ties go to the
    // even mantissa, which is 1.0.
    check("half rounds a tie to even", tensor::f32_to_half(1.0 + 4.8828125e-4) == 0x3C00);
    // Three halves of the way: the tie is now between mantissas 1 and 2, so it
    // rounds to 2, the even one.
    check("half rounds a tie up when the mantissa is odd",
          tensor::f32_to_half(1.0 + 1.46484375e-3) == 0x3C02);

    // Decode/encode round trip over a range, through views.
    var hb = tensor::buffer<u16>();
    var fb = tensor::buffer<f32>();
    var rb = tensor::buffer<f32>();
    tensor::zeros(hb, [8]);
    tensor::zeros(fb, [8]);
    tensor::zeros(rb, [8]);
    var hv = tensor::view(hb);
    var fv = tensor::view(fb);
    var rv = tensor::view(rb);
    var src8: f32[8] = [0.0, 1.0, -1.0, 0.5, 2.0, -0.25, 100.0, 1000.0];
    var sv: tensor::View<f32> = tensor::contiguous(src8[..], [8]);
    tensor::half_encode_into(hv, sv);
    tensor::half_decode_into(rv, hv);
    check("half round trip", near(rv.data[0], 0.0) && near(rv.data[1], 1.0) &&
          near(rv.data[2], -1.0) && near(rv.data[3], 0.5) && near(rv.data[4], 2.0) &&
          near(rv.data[5], -0.25) && near(rv.data[6], 100.0) && near(rv.data[7], 1000.0));

    // The dot accumulates in f32: 0.5 * 0.25 eight times is 1.0, exact in f32
    // and exactly representable in f16, so a half accumulate would pass too.
    // The mixed form is the one an inference loop uses.
    var ah = tensor::buffer<u16>();
    tensor::zeros(ah, [4]);
    var av2 = tensor::view(ah);
    var fourths: f32[4] = [0.5, 1.0, -0.5, 2.0];
    var fv2: tensor::View<f32> = tensor::contiguous(fourths[..], [4]);
    tensor::half_encode_into(av2, fv2);
    let d = tensor::half_dot(av2, av2);
    check("half dot of [0.5,1,-0.5,2] with itself is 5.5", near(d, 5.5));

    path_equivalence();

    print(passed, " passed, ", failed, " failed");
    if failed > 0 { exit(1); }
}
