// bench/tensor_bench.goose -- throughput of the paths that matter.
//
//   goose run bench/tensor_bench.goose
//
// Numbers are machine-specific; the point is the ratio between the contiguous
// kernel path and the strided reference path, and the matmul rate. Everything
// runs in one process, single-threaded, with buffers sized once.

import std;
import os;
import tensor from "../tensor";

fn gbs(bytes: f64, seconds: f64) -> f64 {
    if seconds <= 0.0 { return 0.0; }
    return bytes / seconds / 1.0e9;
}

fn bench_add(n: i64, iters: i64) {
    var a = tensor::buffer<f32>();
    var b = tensor::buffer<f32>();
    var c = tensor::buffer<f32>();
    tensor::filled(a, [n], 0.5);
    tensor::filled(b, [n], 0.25);
    tensor::zeros(c, [n]);
    var av = tensor::view(a);
    var bv = tensor::view(b);
    var cv = tensor::view(c);
    let t = clock();
    for it in iters { tensor::add_into(cv, av, bv); }
    let dt = clock() - t;
    // Two reads and one write per element.
    let bytes = 12.0 * (n as f64) * (iters as f64);
    print("add       ", n, " x ", iters, "   ", gbs(bytes, dt), " GB/s");
}

// The same arithmetic with a broadcast right-hand side: the strided path, which
// recomputes one coordinate per element instead of running a flat loop.
fn bench_add_broadcast(rows: i64, cols: i64, iters: i64) {
    var a = tensor::buffer<f32>();
    var c = tensor::buffer<f32>();
    tensor::filled(a, [rows, cols], 0.5);
    tensor::zeros(c, [rows, cols]);
    var av = tensor::view(a);
    var cv = tensor::view(c);
    var rowbuf = tensor::buffer<f32>();
    tensor::filled(rowbuf, [cols], 1.0);
    var row = tensor::view(rowbuf);
    var rb = tensor::broadcast_to(row, [rows, cols]);
    let t = clock();
    for it in iters { tensor::add_into(cv, av, rb); }
    let dt = clock() - t;
    let bytes = 12.0 * (rows as f64) * (cols as f64) * (iters as f64);
    print("add bcast ", rows, "x", cols, " x ", iters, "   ", gbs(bytes, dt), " GB/s");
}

fn bench_transb(m: i64, k: i64, n: i64, iters: i64) {
    var a = tensor::buffer<f32>();
    var b = tensor::buffer<f32>();
    var c = tensor::buffer<f32>();
    tensor::filled(a, [m, k], 0.5);
    tensor::filled(b, [n, k], 0.25);
    tensor::zeros(c, [m, n]);
    var av = tensor::view(a);
    var bv = tensor::view(b);
    var cv = tensor::view(c);
    let t = clock();
    for it in iters { tensor::matmul_transb_into(cv, av, bv); }
    let dt = clock() - t;
    let flops = 2.0 * (m as f64) * (n as f64) * (k as f64) * (iters as f64);
    print("transb    ", m, "x", k, "x", n, " x ", iters, "   ",
          flops / dt / 1.0e9, " GFLOP/s");
}

fn bench_matmul(m: i64, k: i64, n: i64, iters: i64) {
    var a = tensor::buffer<f32>();
    var b = tensor::buffer<f32>();
    var c = tensor::buffer<f32>();
    tensor::filled(a, [m, k], 0.5);
    tensor::filled(b, [k, n], 0.25);
    tensor::zeros(c, [m, n]);
    var av = tensor::view(a);
    var bv = tensor::view(b);
    var cv = tensor::view(c);
    let t = clock();
    for it in iters { tensor::matmul_into(cv, av, bv); }
    let dt = clock() - t;
    let flops = 2.0 * (m as f64) * (n as f64) * (k as f64) * (iters as f64);
    print("matmul    ", m, "x", k, "x", n, " x ", iters, "   ",
          flops / dt / 1.0e9, " GFLOP/s");
}

fn bench_softmax(rows: i64, cols: i64, iters: i64) {
    var a = tensor::buffer<f32>();
    var p = tensor::buffer<f32>();
    tensor::filled(a, [rows, cols], 0.125);
    tensor::zeros(p, [rows, cols]);
    var av = tensor::view(a);
    var pv = tensor::view(p);
    let t = clock();
    for it in iters { tensor::softmax_into(pv, av); }
    let dt = clock() - t;
    let bytes = 8.0 * (rows as f64) * (cols as f64) * (iters as f64);
    print("softmax   ", rows, "x", cols, " x ", iters, "   ", gbs(bytes, dt), " GB/s");
}

fn main() {
    print("clock: seconds, single thread; verbose builds are not representative");
    bench_add(1 << 20, 20);
    bench_add_broadcast(1024, 1024, 5);
    bench_transb(128, 128, 128, 20);
    bench_transb(256, 256, 256, 5);
    bench_matmul(256, 256, 256, 5);
    bench_softmax(256, 256, 10);
}
