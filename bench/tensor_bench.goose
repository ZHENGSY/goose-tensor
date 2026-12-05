// bench/tensor_bench.goose -- throughput of the paths that matter.
//
//   sh bench/run.sh          build with clang, run, compare against numpy
//   goose run bench/...      do not use for numbers: see below
//
// Build this with `goose build`, not `goose run`. `goose run` compiles the
// program in process with TinyCC, which does not vectorise, and the same
// elementwise kernel measures 4 GB/s there against 44 GB/s from a clang build.
// A number taken from `goose run` is off by an order of magnitude and says
// nothing about the library.
//
// One line per case: `name value unit`, so `bench/ref.py` can be diffed against
// it. Everything is single-threaded, buffers are sized once, and each case
// reports its best of several rounds rather than one cold pass.

import std;
import os;
import tensor from "..";
import tensor.mt;

let REPEAT = 5;

// A dot product has no side effect, so a benchmark that drops its result is
// measuring the optimiser deleting the loop. Every reduction adds into this and
// `main` tests it in a way the compiler cannot fold away.
var SINK: f64 = 0.0;

fn out(name: u8[], value: f64, unit: u8[]) {
    print(name, " ", value, " ", unit);
}

fn gbs(bytes: f64, seconds: f64) -> f64 {
    if seconds <= 0.0 { return 0.0; }
    return bytes / seconds / 1.0e9;
}

// Best of `REPEAT` rounds: the first pass pays for page faults and cold caches
// that the steady state does not.
fn best_add(n: i64, iters: i64) -> f64 {
    var a = tensor::buffer<f32>();
    var b = tensor::buffer<f32>();
    var c = tensor::buffer<f32>();
    tensor::filled(a, [n], 0.5);
    tensor::filled(b, [n], 0.25);
    tensor::zeros(c, [n]);
    var av = tensor::view(a);
    var bv = tensor::view(b);
    var cv = tensor::view(c);
    var best = 1.0e30;
    for round in REPEAT {
        let t = clock();
        for it in iters { tensor::add_into(cv, av, bv); }
        let dt = clock() - t;
        if dt < best { best = dt; }
    }
    // Two reads and one write per element.
    return gbs(12.0 * (n as f64) * (iters as f64), best);
}

fn best_bcast(rows: i64, cols: i64, iters: i64) -> f64 {
    var a = tensor::buffer<f32>();
    var c = tensor::buffer<f32>();
    tensor::filled(a, [rows, cols], 0.5);
    tensor::zeros(c, [rows, cols]);
    var av = tensor::view(a);
    var cv = tensor::view(c);
    var row = tensor::buffer<f32>();
    tensor::filled(row, [cols], 1.0);
    var rv = tensor::view(row);
    var rb = tensor::broadcast_to(rv, [rows, cols]);
    var best = 1.0e30;
    for round in REPEAT {
        let t = clock();
        for it in iters { tensor::add_into(cv, av, rb); }
        let dt = clock() - t;
        if dt < best { best = dt; }
    }
    return gbs(12.0 * (rows as f64) * (cols as f64) * (iters as f64), best);
}

// `threaded` switches the same product to the pool in `mt.goose`. The table keeps
// both, because the gap between them is the point: one call moves the operands
// across a thread boundary, and at these sizes that is a tenth of the arithmetic.
fn best_transb(m: i64, k: i64, n: i64, iters: i64, threaded: bool) -> f64 {
    var a = tensor::buffer<f32>();
    var b = tensor::buffer<f32>();
    var c = tensor::buffer<f32>();
    tensor::filled(a, [m, k], 0.5);
    tensor::filled(b, [n, k], 0.25);
    tensor::zeros(c, [m, n]);
    var av = tensor::view(a);
    var bv = tensor::view(b);
    var cv = tensor::view(c);
    var best = 1.0e30;
    for round in REPEAT {
        let t = clock();
        for it in iters {
            if threaded { mt::matmul_transb_into(cv, av, bv); }
            else { tensor::matmul_transb_into(cv, av, bv); }
        }
        let dt = clock() - t;
        if dt < best { best = dt; }
    }
    return 2.0 * (m as f64) * (n as f64) * (k as f64) * (iters as f64) / best / 1.0e9;
}

fn best_matmul(m: i64, k: i64, n: i64, iters: i64, threaded: bool) -> f64 {
    var a = tensor::buffer<f32>();
    var b = tensor::buffer<f32>();
    var c = tensor::buffer<f32>();
    tensor::filled(a, [m, k], 0.5);
    tensor::filled(b, [k, n], 0.25);
    tensor::zeros(c, [m, n]);
    var av = tensor::view(a);
    var bv = tensor::view(b);
    var cv = tensor::view(c);
    var best = 1.0e30;
    for round in REPEAT {
        let t = clock();
        for it in iters {
            if threaded { mt::matmul_into(cv, av, bv); }
            else { tensor::matmul_into(cv, av, bv); }
        }
        let dt = clock() - t;
        if dt < best { best = dt; }
    }
    return 2.0 * (m as f64) * (n as f64) * (k as f64) * (iters as f64) / best / 1.0e9;
}

fn best_softmax(rows: i64, cols: i64, iters: i64) -> f64 {
    var a = tensor::buffer<f32>();
    var p = tensor::buffer<f32>();
    tensor::filled(a, [rows, cols], 0.125);
    tensor::zeros(p, [rows, cols]);
    var av = tensor::view(a);
    var pv = tensor::view(p);
    var best = 1.0e30;
    for round in REPEAT {
        let t = clock();
        for it in iters { tensor::softmax_into(pv, av); }
        let dt = clock() - t;
        if dt < best { best = dt; }
    }
    // Five passes: read for the max, read for the exponentials, write them,
    // read and write for the scale.
    return gbs(20.0 * (rows as f64) * (cols as f64) * (iters as f64), best);
}

fn best_dot(n: i64, iters: i64) -> f64 {
    var a = tensor::buffer<f32>();
    var b = tensor::buffer<f32>();
    tensor::filled(a, [n], 0.5);
    tensor::filled(b, [n], 0.25);
    var av = tensor::view(a);
    var bv = tensor::view(b);
    var best = 1.0e30;
    for round in REPEAT {
        let t = clock();
        for it in iters { SINK += tensor::dot(av, bv); }
        let dt = clock() - t;
        if dt < best { best = dt; }
    }
    return gbs(8.0 * (n as f64) * (iters as f64), best);
}

fn best_sum(rows: i64, cols: i64, iters: i64) -> f64 {
    var a = tensor::buffer<f32>();
    var c = tensor::buffer<f32>();
    tensor::filled(a, [rows, cols], 0.125);
    tensor::zeros(c, [rows]);
    var av = tensor::view(a);
    var cv = tensor::view(c);
    var ax: i64[1] = [1];
    var best = 1.0e30;
    for round in REPEAT {
        let t = clock();
        for it in iters { tensor::sum_into(cv, av, ax[..], false); }
        let dt = clock() - t;
        if dt < best { best = dt; }
    }
    SINK += c.data[0];
    // Read the matrix, write one element per row.
    return gbs(4.0 * (rows as f64) * (cols as f64) * (iters as f64), best);
}

// --- f16 storage ---------------------------------------------------------------

fn best_half_decode(n: i64, iters: i64) -> f64 {
    var h = tensor::buffer<u16>();
    var a = tensor::buffer<f32>();
    var b = tensor::buffer<f32>();
    tensor::zeros(h, [n]);
    tensor::zeros(a, [n]);
    tensor::zeros(b, [n]);
    var hv = tensor::view(h);
    var av = tensor::view(a);
    var bv = tensor::view(b);
    tensor::fill_into(av, 0.5);
    tensor::half_encode_into(hv, av);
    var best = 1.0e30;
    for round in REPEAT {
        let t = clock();
        for it in iters { tensor::half_decode_into(bv, hv); }
        let dt = clock() - t;
        if dt < best { best = dt; }
    }
    // Two bytes in, four bytes out.
    return gbs(6.0 * (n as f64) * (iters as f64), best);
}

fn best_half_encode(n: i64, iters: i64) -> f64 {
    var h = tensor::buffer<u16>();
    var a = tensor::buffer<f32>();
    tensor::zeros(h, [n]);
    tensor::zeros(a, [n]);
    var hv = tensor::view(h);
    var av = tensor::view(a);
    tensor::fill_into(av, 0.5);
    var best = 1.0e30;
    for round in REPEAT {
        let t = clock();
        for it in iters { tensor::half_encode_into(hv, av); }
        let dt = clock() - t;
        if dt < best { best = dt; }
    }
    return gbs(6.0 * (n as f64) * (iters as f64), best);
}

fn best_half_dot(n: i64, iters: i64) -> f64 {
    var h = tensor::buffer<u16>();
    var a = tensor::buffer<f32>();
    tensor::zeros(h, [n]);
    tensor::zeros(a, [n]);
    var hv = tensor::view(h);
    var av = tensor::view(a);
    tensor::fill_into(av, 0.5);
    tensor::half_encode_into(hv, av);
    var best = 1.0e30;
    for round in REPEAT {
        let t = clock();
        for it in iters { SINK += tensor::half_dot(hv, hv); }
        let dt = clock() - t;
        if dt < best { best = dt; }
    }
    return gbs(4.0 * (n as f64) * (iters as f64), best);
}

fn best_half_matmul(m: i64, k: i64, n: i64, iters: i64) -> f64 {
    var w = tensor::buffer<u16>();
    var act = tensor::buffer<f32>();
    var out = tensor::buffer<f32>();
    tensor::zeros(w, [n, k]);
    tensor::zeros(act, [m, k]);
    tensor::zeros(out, [m, n]);
    var wv = tensor::view(w);
    var av = tensor::view(act);
    var ov = tensor::view(out);
    tensor::fill_into(av, 0.5);
    tensor::fill_into(ov, 0.5);
    tensor::half_encode_into(wv, ov);
    var best = 1.0e30;
    for round in REPEAT {
        let t = clock();
        for it in iters { tensor::half_matmul_transb_into(ov, av, wv); }
        let dt = clock() - t;
        if dt < best { best = dt; }
    }
    return 2.0 * (m as f64) * (n as f64) * (k as f64) * (iters as f64) / best / 1.0e9;
}


// exp and sqrt: one read and one write per element, but the work is a libm call,
// so neither column is a bandwidth number. What the case measures is the
// address arithmetic the operator no longer pays on a contiguous view.
fn best_unary(kind: i64, n: i64, iters: i64) -> f64 {
    var a = tensor::buffer<f32>();
    var d = tensor::buffer<f32>();
    tensor::filled(a, [n], 0.5);
    tensor::zeros(d, [n]);
    var av = tensor::view(a);
    var dv = tensor::view(d);
    var best = 1.0e30;
    for round in REPEAT {
        let t = clock();
        for it in iters {
            if kind == 0 { tensor::exp_into(dv, av); } else { tensor::sqrt_into(dv, av); }
        }
        let dt = clock() - t;
        if dt < best { best = dt; }
    }
    return gbs(8.0 * (n as f64) * (iters as f64), best);
}


// A batch of independent products, the shape attention produces. `transposed`
// carries the weights in (out, in) layout, which is how every projection in a
// transformer is stored, so the untransposed case cannot reuse `dot`.
fn best_bmm(q: i64, m: i64, k: i64, n: i64, transposed: bool, iters: i64) -> f64 {
    var a = tensor::buffer<f32>();
    var b = tensor::buffer<f32>();
    var d = tensor::buffer<f32>();
    tensor::filled(a, [q, m, k], 0.5);
    if transposed { tensor::filled(b, [q, n, k], 0.25); }
    else { tensor::filled(b, [q, k, n], 0.25); }
    tensor::zeros(d, [q, m, n]);
    var av = tensor::view(a);
    var bv = tensor::view(b);
    var dv = tensor::view(d);
    var best = 1.0e30;
    for round in REPEAT {
        let t = clock();
        for it in iters {
            if transposed { tensor::bmm_transb_into(dv, av, bv); }
            else { tensor::bmm_into(dv, av, bv); }
        }
        let dt = clock() - t;
        if dt < best { best = dt; }
    }
    return 2.0 * (q as f64) * (m as f64) * (k as f64) * (n as f64) * (iters as f64) / best / 1.0e9;
}

fn main() {
    out("add_1m", best_add(1 << 20, 20), "GB/s");
    out("add_bcast_1024", best_bcast(1024, 1024, 5), "GB/s");
    out("sum_rows_1024", best_sum(1024, 1024, 10), "GB/s");
    out("dot_1m", best_dot(1 << 20, 20), "GB/s");
    out("exp_1m", best_unary(0, 1 << 20, 10), "GB/s");
    out("sqrt_1m", best_unary(1, 1 << 20, 10), "GB/s");
    out("bmm_8x256", best_bmm(8, 256, 256, 256, false, 2), "GFLOP/s");
    out("bmm_transb_8x256", best_bmm(8, 256, 256, 256, true, 2), "GFLOP/s");
    out("matmul_128", best_transb(128, 128, 128, 20, false), "GFLOP/s");
    out("matmul_256", best_matmul(256, 256, 256, 5, false), "GFLOP/s");
    out("matmul_512", best_matmul(512, 512, 512, 2, false), "GFLOP/s");
    out("transb_256", best_transb(256, 256, 256, 5, false), "GFLOP/s");
    out("transb_512", best_transb(512, 512, 512, 2, false), "GFLOP/s");
    out("transb_1024", best_transb(1024, 1024, 1024, 1, false), "GFLOP/s");
    // The pool: 8 workers by default, and one shape that declines it.
    out("matmul_512_mt", best_matmul(512, 512, 512, 2, true), "GFLOP/s");
    out("transb_256_mt", best_transb(256, 256, 256, 5, true), "GFLOP/s");
    out("transb_512_mt", best_transb(512, 512, 512, 2, true), "GFLOP/s");
    out("transb_1024_mt", best_transb(1024, 1024, 1024, 1, true), "GFLOP/s");
    // m = 1: a decode step. Memory-bound, so `mt` falls back to the serial
    // kernel and the two rows match to the last digit.
    out("transb_token", best_transb(1, 4096, 4096, 5, false), "GFLOP/s");
    out("transb_token_mt", best_transb(1, 4096, 4096, 5, true), "GFLOP/s");
    out("softmax_256", best_softmax(256, 256, 10), "GB/s");
    out("half_decode_1m", best_half_decode(1 << 20, 20), "GB/s");
    out("half_encode_1m", best_half_encode(1 << 20, 20), "GB/s");
    out("half_dot_1m", best_half_dot(1 << 20, 20), "GB/s");
    out("half_matmul_256", best_half_matmul(256, 256, 256, 5), "GFLOP/s");
    out("half_matmul_512", best_half_matmul(512, 512, 512, 2), "GFLOP/s");
    // Keeps the reductions above from being optimised away.
    if SINK == 1.0e300 { print("unreachable"); }
}
