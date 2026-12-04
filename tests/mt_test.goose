// tests/mt_test.goose -- the threaded products agree with the serial ones, bit
// for bit, and the shapes that cannot pay for a pool do not take one.
//
// Needs `goose build`: this is the one test in the suite that spawns threads.
//
//   goose build tests/mt_test.goose -o tests/build/mt_test && ./tests/build/mt_test
//
// What is worth asserting here, and why:
//
//   * equality with the serial operator on every block boundary -- including
//     the shapes where the row count does not divide by the pool, where the
//     split axis flips from rows to columns, and where a dimension is prime.
//     Equality is the whole claim: a block is the same kernel over the same k
//     order, so a difference in the last bit would mean it is not.
//   * one value checked against arithmetic rather than against the other path.
//     Two implementations can agree and both be wrong; all-ones operands make
//     every output exactly k.
//   * that a call really went through the pool when it should, and really did
//     not when the product is memory-bound. A silent fallback would keep every
//     equality above passing while the feature did nothing.
//   * that a second call is unaffected by the first. The queues outlive a call,
//     so a leftover message would surface as a wrong block in the next one.

import std;
import tensor from "../tensor";
import mt from "../mt";

var checks: i64 = 0;

// Deterministic, and different for every index: a transposed index or a block
// offset that is off by one changes the value, which a constant fill would hide.
fn pattern(i: i64) -> f32 {
    return (((i * 37) % 101) - 50) * 0.25;
}

fn fill_pattern(v: tensor::Buffer<f32>&, rows: i64, cols: i64, salt: i64) {
    tensor::zeros(v, [rows, cols]);
    for i in rows * cols { v.data[i] = pattern(i + salt); }
}

fn differing(a: f32[:], b: f32[:], n: i64) -> i64 {
    var d: i64 = 0;
    for i in n { if a[i] != b[i] { d += 1; } }
    return d;
}

fn check(ok: bool, what: u8[:]) {
    if !ok { abort(what); }
    checks += 1;
}

// One shape, both products, threaded against serial.
fn one(m: i64, k: i64, n: i64) {
    var a = tensor::buffer<f32>();
    var b = tensor::buffer<f32>();      // (k, n), for `matmul`
    var b2 = tensor::buffer<f32>();     // (n, k), for `matmul_transb`
    var c1 = tensor::buffer<f32>();
    var c2 = tensor::buffer<f32>();
    fill_pattern(a, m, k, 0);
    fill_pattern(b, k, n, 977);
    fill_pattern(b2, n, k, 977);
    tensor::zeros(c1, [m, n]);
    tensor::zeros(c2, [m, n]);
    var av = tensor::view(a);
    var bv = tensor::view(b);
    var btv = tensor::view(b2);
    var v1 = tensor::view(c1);
    var v2 = tensor::view(c2);
    let elems = m * n;

    // flat: b is already (k, n).
    tensor::matmul_into(v1, av, bv);
    mt::matmul_into(v2, av, bv);
    check(differing(c1.data, c2.data, elems) == 0,
          str("matmul ", m, "x", k, "x", n, " differs from the serial path"));

    // transb: b is (n, k), so each output element is one contiguous dot product.
    tensor::matmul_transb_into(v1, av, btv);
    mt::matmul_transb_into(v2, av, btv);
    check(differing(c1.data, c2.data, elems) == 0,
          str("matmul_transb ", m, "x", k, "x", n, " differs from the serial path"));

    // A transposed view is not contiguous, so this one must fall back -- and
    // still agree with the operator it falls back to.
    var bnt = tensor::transpose(bv);
    tensor::matmul_transb_into(v1, av, bnt);
    mt::matmul_transb_into(v2, av, bnt);
    check(differing(c1.data, c2.data, elems) == 0,
          str("matmul_transb on a transposed view ", m, "x", k, "x", n, " differs"));
}

fn main() {
    print("threads: ", mt::num_threads());

    // The shapes that take the pool: product larger than 1<<23 multiply-adds and
    // at least two multiply-adds per byte moved.
    mt::reset_threaded_calls();
    one(301, 257, 131);   // rows split, 301 does not divide by 4
    one(256, 256, 256);   // the benchmark shape
    one(64, 512, 1024);   // m < n: columns split, 8 bands of 128
    one(211, 197, 203);   // all prime-ish, odd blocks everywhere
    check(mt::threaded_calls() >= 6,
          str("expected the pool for the shapes above, got ",
              mt::threaded_calls(), " calls"));

    // A second pass over the same sizes: nothing left in a queue may reach it.
    one(256, 256, 256);
    one(64, 512, 1024);

    // All-ones: every output element is exactly k, whatever the block layout.
    var ones_a = tensor::buffer<f32>();
    var ones_b = tensor::buffer<f32>();
    var out = tensor::buffer<f32>();
    tensor::filled(ones_a, [300, 200], 1.0);
    tensor::filled(ones_b, [260, 200], 1.0);
    tensor::zeros(out, [300, 260]);
    var oa = tensor::view(ones_a);
    var ob = tensor::view(ones_b);
    var ov = tensor::view(out);
    mt::matmul_transb_into(ov, oa, ob);
    var wrong: i64 = 0;
    for i in 300 * 260 { if out.data[i] != 200.0 { wrong += 1; } }
    check(wrong == 0, str("all-ones transb is not exactly k: ", wrong, " elements"));

    // Shapes that cannot pay for a pool: below the work floor, and memory-bound.
    mt::reset_threaded_calls();
    one(128, 128, 128);      // 2.1M multiply-adds, under 1<<23
    one(1, 4096, 4096);      // 33M, but 0.17 flops per byte: memory-bound
    one(8, 1024, 1024);      // 8.4M, still under two flops per byte
    check(mt::threaded_calls() == 0,
          str("expected no pool for these, got ", mt::threaded_calls()));

    // A pool of one is the serial path, and must still be right.
    mt::set_threads(1);
    mt::reset_threaded_calls();
    one(256, 256, 256);
    check(mt::threaded_calls() == 0, "a pool of one must not spawn");
    mt::set_threads(0);

    // The request is honoured but capped, and 0 means auto again.
    mt::set_threads(64);
    check(mt::num_threads() == 16, str("set_threads(64) gave ", mt::num_threads()));
    mt::set_threads(0);
    check(mt::num_threads() <= 8, str("auto gave ", mt::num_threads()));

    // f64 goes through the same protocol with its own queue.
    var da = tensor::buffer<f64>();
    var db = tensor::buffer<f64>();
    var d1 = tensor::buffer<f64>();
    var d2 = tensor::buffer<f64>();
    tensor::zeros(da, [200, 300]);
    tensor::zeros(db, [150, 300]);
    for i in 200 * 300 { da.data[i] = (pattern(i) as f64) * 0.5; }
    for i in 150 * 300 { db.data[i] = (pattern(i + 31) as f64) * 0.25; }
    tensor::zeros(d1, [200, 150]);
    tensor::zeros(d2, [200, 150]);
    var va = tensor::view(da);
    var vb = tensor::view(db);
    var u1 = tensor::view(d1);
    var u2 = tensor::view(d2);
    tensor::matmul_transb_into(u1, va, vb);
    mt::matmul_transb_into(u2, va, vb);
    var df: i64 = 0;
    for i in 200 * 150 { if d1.data[i] != d2.data[i] { df += 1; } }
    check(df == 0, str("f64 transb differs in ", df, " elements"));

    print(checks, " check groups passed");
}
