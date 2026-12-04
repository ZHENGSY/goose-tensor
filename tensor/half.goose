// tensor/half.goose -- f16 as a storage format, f32 for every operation.
//
// The general layer is generic over the element type, but f16 cannot be plugged
// in as `View<f16>`: Goose has no f16, and an arithmetic operator over a half
// would have to convert each element anyway. So half precision is a *storage*
// type here, not a compute type: the weights sit in `View<u16>` (same shape and
// stride machinery, two bytes per element), and every operator that touches
// them converts to f32 and accumulates in f32. This is what ggml does with
// `ggml_fp16_t`, and for the same reason: a half adder would be slower and less
// accurate than converting.
//
// Two implementations of the conversion, on purpose:
//
//   `half_to_f32` / `f32_to_half`  in Goose, bit-exact, including subnormals,
//                                  infinity and NaN. The reference.
//   `ts_h2f` / `ts_f2h`            in C, one `fcvt` from `_Float16`. The path
//                                  the operators use. 5x faster.
//
// They are checked against each other and against numpy's float16 in
// `xval/half.py`, over every one of the 65536 half patterns in one direction
// and a spreading sample in the other, so "faster" cannot quietly mean
// "different".
//
// The C path needs `goose build` (clang or gcc); `goose run` uses TinyCC, which
// has no `_Float16` and would convert wrongly rather than fail. `include/half.h`
// turns that into a build error. The Goose reference keeps working everywhere,
// and is what a target without a C compiler should call.

namespace tensor;

import std;
import core;
import views;
import ops;
import kernels;

extern fn ts_h2f(h: u16) -> f32;
extern fn ts_f2h(x: f32) -> u16;
extern fn ts_h2f_bulk(dst: f32[:], src: const u16[:]);
extern fn ts_f2h_bulk(dst: u16[:], src: const f32[:]);
extern fn ts_half_dot_mixed(a: const f32[:], b: const u16[:]) -> f32;

// --- reference conversions -----------------------------------------------------

// 2^-31 .. 2^32, so 2^k is POW2[k + 31]: the exponential part of a half spans
// 2^-24 (smallest subnormal) to 2^15 (largest finite), and the table clears both
// ends. Without a bitcast there is no cheaper way to form a power of two.
var HALF_POW2: f32[64];
var HALF_READY: bool = false;

fn half_init() {
    if HALF_READY { return; }
    var v: f32 = 4.656612873077393e-10;    // 2^-31
    for i in 64 {
        HALF_POW2[i] = v;
        v = v * 2.0;
    }
    HALF_READY = true;
}

// The 16-bit pattern read as a float. Subnormals are m * 2^-24, which is exact
// in f32; infinity and NaN keep their distinction; the sign applies last so
// -0.0 comes out as -0.0.
fn half_to_f32(h: u16) -> f32 {
    half_init();
    let sign = (h >> 15) & 1;
    let e = (h >> 10) & 31;
    let m = h & 1023;
    var v: f32 = 0.0;
    if e == 0 {
        if m != 0 { v = (m as f32) * 5.9604644775390625e-8; }   // 2^-24
    } else if e == 31 {
        if m == 0 {
            var one: f32 = 1.0;
            var zero: f32 = 0.0;
            v = one / zero;
        } else {
            var zero: f32 = 0.0;
            v = zero / zero;
        }
    } else {
        v = (1.0 + (m as f32) * 9.765625e-4) * HALF_POW2[e + 16];
    }
    if sign == 1 { return -v; }
    return v;
}

// The nearest half, ties to even -- the rounding IEEE 754 requires of a
// conversion, and the one `_Float16` performs, so the two paths agree bit for
// bit rather than within a tolerance.
fn f32_to_half(x: f32) -> u16 {
    half_init();
    if x != x { return 0x7E00; }                    // NaN, quiet, no payload
    var sign: u16 = 0;
    var a = x;
    if a < 0.0 {
        sign = 0x8000;
        a = -a;
    }
    if a == 0.0 {
        // -0.0 compares equal to 0.0, so the sign cannot come from the
        // comparison above; 1/x is -inf exactly when x is -0.0.
        var one: f32 = 1.0;
        if one / x < 0.0 { return 0x8000; }
        return 0;
    }
    if a >= 65520.0 { return sign | 0x7C00; }       // above the largest half + half ulp
    if a < 2.9802322387695312e-8 { return sign; }   // below half of the smallest subnormal

    // Bring `a` into [1, 2): the exponent is then implicit in `k`.
    var k: i64 = 0;
    var s = a;
    while s >= 2.0 {
        s = s * 0.5;
        k += 1;
    }
    while s < 1.0 {
        s = s * 2.0;
        k -= 1;
    }

    if k >= -14 {
        // Normal: 10-bit mantissa, exponent biased by 15.
        let scaled = (s - 1.0) * 1024.0;
        var mant: i64 = scaled as i64;
        let frac = scaled - (mant as f32);
        if frac > 0.5 {
            mant += 1;
        } else if frac == 0.5 {
            if (mant & 1) == 1 { mant += 1; }
        }
        var e: i64 = k + 15;
        if mant == 1024 {
            mant = 0;
            e += 1;
        }
        if e >= 31 { return sign | 0x7C00; }
        return sign | ((e as u16) << 10) | (mant as u16);
    }

    // Subnormal: the value is m * 2^-24, which is exactly what the normal path
    // would produce with a zero exponent.
    let sm = a * 16777216.0;                        // a * 2^24
    var mant: i64 = sm as i64;
    let frac = sm - (mant as f32);
    if frac > 0.5 {
        mant += 1;
    } else if frac == 0.5 {
        if (mant & 1) == 1 { mant += 1; }
    }
    if mant >= 1024 { return sign | (1 << 10); }    // rounded up into the normal range
    return sign | (mant as u16);
}

// --- conversions over views ----------------------------------------------------

// `same_shape` is generic over one T, and a decode has f32 on one side and u16
// on the other, so the comparison needs both types named.
fn same_extent<A, B>(a: View<A>, b: View<B>) -> bool {
    if a.rank != b.rank { return false; }
    for i in a.rank {
        if a.shape[i] != b.shape[i] { return false; }
    }
    return true;
}

fn half_decode_into(dst: View<f32>&, src: View<u16>) {
    if !same_extent(dst, src) {
        fail("half_decode: the destination must have the source's shape");
    }
    let n = numel(src);
    if n == 0 { return; }
    if is_contiguous(dst) && is_contiguous(src) {
        // The loop is in C, not here: clang does not vectorise the same loop
        // written in Goose with a `_Float16` conversion in it, and takes 10 GB/s
        // against numpy's 124. See the note above the bulk conversions.
        ts_h2f_bulk(dst.data[..n], src.data[..n]);
        return;
    }
    for i in n {
        dst.data[at_linear(dst, i)] = ts_h2f(src.data[at_linear(src, i)]);
    }
}

fn half_encode_into(dst: View<u16>&, src: View<f32>) {
    if !same_extent(dst, src) {
        fail("half_encode: the destination must have the source's shape");
    }
    let n = numel(src);
    if n == 0 { return; }
    if is_contiguous(dst) && is_contiguous(src) {
        ts_f2h_bulk(dst.data[..n], src.data[..n]);
        return;
    }
    for i in n {
        dst.data[at_linear(dst, i)] = ts_f2h(src.data[at_linear(src, i)]);
    }
}

// --- arithmetic ----------------------------------------------------------------

checkfree fn half_dot_k(a: const u16[:], b: const u16[:]) -> f32 {
    assert(a.len == b.len);
    let n = a.len;
    var s0: f32 = 0.0;
    var s1: f32 = 0.0;
    var s2: f32 = 0.0;
    var s3: f32 = 0.0;
    var i: i64 = 0;
    while i + 3 < n {
        s0 += ts_h2f(a[i]) * ts_h2f(b[i]);
        s1 += ts_h2f(a[i + 1]) * ts_h2f(b[i + 1]);
        s2 += ts_h2f(a[i + 2]) * ts_h2f(b[i + 2]);
        s3 += ts_h2f(a[i + 3]) * ts_h2f(b[i + 3]);
        i += 4;
    }
    while i < n {
        s0 += ts_h2f(a[i]) * ts_h2f(b[i]);
        i += 1;
    }
    return (s0 + s1) + (s2 + s3);
}

// f32 activations against f16 weights: the product an inference loop runs, and
// the reason a half type exists at all.
checkfree fn half_dot_mixed_k(a: const f32[:], b: const u16[:]) -> f32 {
    assert(a.len == b.len);
    let n = a.len;
    var s0: f32 = 0.0;
    var s1: f32 = 0.0;
    var s2: f32 = 0.0;
    var s3: f32 = 0.0;
    var i: i64 = 0;
    while i + 3 < n {
        s0 += a[i] * ts_h2f(b[i]);
        s1 += a[i + 1] * ts_h2f(b[i + 1]);
        s2 += a[i + 2] * ts_h2f(b[i + 2]);
        s3 += a[i + 3] * ts_h2f(b[i + 3]);
        i += 4;
    }
    while i < n {
        s0 += a[i] * ts_h2f(b[i]);
        i += 1;
    }
    return (s0 + s1) + (s2 + s3);
}

fn half_dot(a: View<u16>, b: View<u16>) -> f32 {
    if !same_shape(a, b) { fail("half_dot: shapes must match"); }
    let n = numel(a);
    if n == 0 { return 0.0; }
    if is_contiguous(a) && is_contiguous(b) { return half_dot_k(a.data[..n], b.data[..n]); }
    var s: f32 = 0.0;
    for i in n { s += ts_h2f(a.data[at_linear(a, i)]) * ts_h2f(b.data[at_linear(b, i)]); }
    return s;
}

// dst (m, n) f32 = a (m, k) f32 @ b (n, k)^T with `b` holding halves: the GGUF
// projection layout. Each output element is one contiguous dot over a weight row,
// decoded as it is read -- no expanded copy of the weights is made, because the
// whole point of storing them as halves is not to have one.
fn half_matmul_transb_flat_k(dst: f32[:], a: const f32[:], b: const u16[:],
                             m: i64, k: i64, n: i64) {
    if m < 0 || k < 0 || n < 0 { fail("half_matmul: negative dimension"); }
    if a.len != m * k || b.len != n * k || dst.len != m * n {
        fail(str("half_matmul: length mismatch for ", m, "x", k, " and ", n, "x", k));
    }
    for i in m {
        let abase = i * k;
        let dbase = i * n;
        let arow = a[abase..abase + k];
        for j in n {
            let bbase = j * k;
            dst[dbase + j] = ts_half_dot_mixed(arow, b[bbase..bbase + k]);
        }
    }
}

fn half_matmul_transb_into(dst: View<f32>&, a: View<f32>, b: View<u16>) {
    if a.rank != 2 { fail("half_matmul: left rank must be 2"); }
    if b.rank != 2 { fail("half_matmul: right rank must be 2"); }
    if dst.rank != 2 { fail("half_matmul: destination rank must be 2"); }
    let m = a.shape[0];
    let k = a.shape[1];
    let n = b.shape[0];
    if b.shape[1] != k {
        fail(str("half_matmul: right inner is ", b.shape[1], ", left is ", k));
    }
    if dst.shape[0] != m || dst.shape[1] != n {
        fail(str("half_matmul: destination must be ", m, "x", n));
    }
    if is_contiguous(a) && is_contiguous(b) && is_contiguous(dst) {
        half_matmul_transb_flat_k(dst.data[..m * n], a.data[..m * k],
                                  b.data[..n * k], m, k, n);
        return;
    }
    for i in m {
        for j in n {
            var s: f32 = 0.0;
            for p in k {
                s += a.data[at_linear(a, i * k + p)] * ts_h2f(b.data[at_linear(b, j * k + p)]);
            }
            dst.data[at_linear(dst, i * n + j)] = s;
        }
    }
}
