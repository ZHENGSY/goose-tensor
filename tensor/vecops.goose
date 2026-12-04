// tensor/vecops.goose -- the explicit vector path, and the overloads that pick it.
//
// `include/simd.h` holds the kernels: SSE2 plus a run-time AVX2 choice on
// x86-64, NEON on arm64, plain C everywhere else. This file is the seam. Each
// operator has two concrete overloads here (f32 and f64) and one generic
// fallback in the module that owns it (`kernels.goose`, `matmul.goose`). Goose
// monomorphises before it resolves an overload, so a call from generic code with
// `T = f32` binds the f32 overload and a call with `T = i32` binds the generic
// one. That is the whole dispatch mechanism: no type tests, no runtime tags.
//
// Why not `simd fn`: the qualifier makes the backend emit one copy of the body
// per instruction set, but the body is still scalar C and what vectorises it is
// the loop vectoriser. On x86-64 that gets an elementwise map; it does not get a
// reduction with a fixed summation tree, and Goose emits no per-ISA copies at
// all on arm64 (`GS_SIMD` is 0 outside x86-64 + clang). The explicit kernels
// replace it, which is why the kernels in `kernels.goose` no longer carry the
// qualifier.
//
// Numerics: every kernel here has the same four-stream tree as the reference
// loop it replaces, and no FMA (see the note at the top of simd.h), so
// `tests/simd_check.c` can assert bit equality rather than a tolerance. The
// grep for `fmadd` in a disassembly of that test is the second half of the
// claim.

namespace tensor;

import std;

// The C header names `sl_f64`, which the Goose-generated C only declares when
// some function mentions an f64 slice. A program that uses nothing but f32 would
// otherwise fail to compile the header, so this keeps the typedef present. It is
// never called.
fn ts_keep_f64(a: const f64[:]) -> f64 {
    if a.len == 0 { return 0.0; }
    return a[0];
}

// --- elementwise binary ------------------------------------------------------

extern fn ts_add_f32(dst: f32[:], a: const f32[:], b: const f32[:]);
extern fn ts_add_f64(dst: f64[:], a: const f64[:], b: const f64[:]);
extern fn ts_sub_f32(dst: f32[:], a: const f32[:], b: const f32[:]);
extern fn ts_sub_f64(dst: f64[:], a: const f64[:], b: const f64[:]);
extern fn ts_mul_f32(dst: f32[:], a: const f32[:], b: const f32[:]);
extern fn ts_mul_f64(dst: f64[:], a: const f64[:], b: const f64[:]);
extern fn ts_div_f32(dst: f32[:], a: const f32[:], b: const f32[:]);
extern fn ts_div_f64(dst: f64[:], a: const f64[:], b: const f64[:]);
extern fn ts_maximum_f32(dst: f32[:], a: const f32[:], b: const f32[:]);
extern fn ts_maximum_f64(dst: f64[:], a: const f64[:], b: const f64[:]);
extern fn ts_minimum_f32(dst: f32[:], a: const f32[:], b: const f32[:]);
extern fn ts_minimum_f64(dst: f64[:], a: const f64[:], b: const f64[:]);

fn add_run(dst: f32[:], a: const f32[:], b: const f32[:]) { ts_add_f32(dst, a, b); }
fn add_run(dst: f64[:], a: const f64[:], b: const f64[:]) { ts_add_f64(dst, a, b); }
fn sub_run(dst: f32[:], a: const f32[:], b: const f32[:]) { ts_sub_f32(dst, a, b); }
fn sub_run(dst: f64[:], a: const f64[:], b: const f64[:]) { ts_sub_f64(dst, a, b); }
fn mul_run(dst: f32[:], a: const f32[:], b: const f32[:]) { ts_mul_f32(dst, a, b); }
fn mul_run(dst: f64[:], a: const f64[:], b: const f64[:]) { ts_mul_f64(dst, a, b); }
fn div_run(dst: f32[:], a: const f32[:], b: const f32[:]) { ts_div_f32(dst, a, b); }
fn div_run(dst: f64[:], a: const f64[:], b: const f64[:]) { ts_div_f64(dst, a, b); }
fn maximum_run(dst: f32[:], a: const f32[:], b: const f32[:]) { ts_maximum_f32(dst, a, b); }
fn maximum_run(dst: f64[:], a: const f64[:], b: const f64[:]) { ts_maximum_f64(dst, a, b); }
fn minimum_run(dst: f32[:], a: const f32[:], b: const f32[:]) { ts_minimum_f32(dst, a, b); }
fn minimum_run(dst: f64[:], a: const f64[:], b: const f64[:]) { ts_minimum_f64(dst, a, b); }

// --- unary, and the two memory moves ----------------------------------------

extern fn ts_neg_f32(dst: f32[:], a: const f32[:]);
extern fn ts_neg_f64(dst: f64[:], a: const f64[:]);
extern fn ts_abs_f32(dst: f32[:], a: const f32[:]);
extern fn ts_abs_f64(dst: f64[:], a: const f64[:]);
extern fn ts_fill_f32(dst: f32[:], v: f32);
extern fn ts_fill_f64(dst: f64[:], v: f64);
extern fn ts_copy_f32(dst: f32[:], src: const f32[:]);
extern fn ts_copy_f64(dst: f64[:], src: const f64[:]);

fn neg_run(dst: f32[:], a: const f32[:]) { ts_neg_f32(dst, a); }
fn neg_run(dst: f64[:], a: const f64[:]) { ts_neg_f64(dst, a); }
fn abs_run(dst: f32[:], a: const f32[:]) { ts_abs_f32(dst, a); }
fn abs_run(dst: f64[:], a: const f64[:]) { ts_abs_f64(dst, a); }
fn fill_run(dst: f32[:], v: f32) { ts_fill_f32(dst, v); }
fn fill_run(dst: f64[:], v: f64) { ts_fill_f64(dst, v); }
fn copy_run(dst: f32[:], src: const f32[:]) { ts_copy_f32(dst, src); }
fn copy_run(dst: f64[:], src: const f64[:]) { ts_copy_f64(dst, src); }

// --- scalar operand ----------------------------------------------------------

extern fn ts_add_scalar_f32(dst: f32[:], a: const f32[:], s: f32);
extern fn ts_add_scalar_f64(dst: f64[:], a: const f64[:], s: f64);
extern fn ts_sub_scalar_f32(dst: f32[:], a: const f32[:], s: f32);
extern fn ts_sub_scalar_f64(dst: f64[:], a: const f64[:], s: f64);
extern fn ts_mul_scalar_f32(dst: f32[:], a: const f32[:], s: f32);
extern fn ts_mul_scalar_f64(dst: f64[:], a: const f64[:], s: f64);
extern fn ts_div_scalar_f32(dst: f32[:], a: const f32[:], s: f32);
extern fn ts_div_scalar_f64(dst: f64[:], a: const f64[:], s: f64);
extern fn ts_max_scalar_f32(dst: f32[:], a: const f32[:], s: f32);
extern fn ts_max_scalar_f64(dst: f64[:], a: const f64[:], s: f64);
extern fn ts_min_scalar_f32(dst: f32[:], a: const f32[:], s: f32);
extern fn ts_min_scalar_f64(dst: f64[:], a: const f64[:], s: f64);

fn add_scalar_run(dst: f32[:], a: const f32[:], s: f32) { ts_add_scalar_f32(dst, a, s); }
fn add_scalar_run(dst: f64[:], a: const f64[:], s: f64) { ts_add_scalar_f64(dst, a, s); }
fn sub_scalar_run(dst: f32[:], a: const f32[:], s: f32) { ts_sub_scalar_f32(dst, a, s); }
fn sub_scalar_run(dst: f64[:], a: const f64[:], s: f64) { ts_sub_scalar_f64(dst, a, s); }
fn mul_scalar_run(dst: f32[:], a: const f32[:], s: f32) { ts_mul_scalar_f32(dst, a, s); }
fn mul_scalar_run(dst: f64[:], a: const f64[:], s: f64) { ts_mul_scalar_f64(dst, a, s); }
fn div_scalar_run(dst: f32[:], a: const f32[:], s: f32) { ts_div_scalar_f32(dst, a, s); }
fn div_scalar_run(dst: f64[:], a: const f64[:], s: f64) { ts_div_scalar_f64(dst, a, s); }
fn max_scalar_run(dst: f32[:], a: const f32[:], s: f32) { ts_max_scalar_f32(dst, a, s); }
fn max_scalar_run(dst: f64[:], a: const f64[:], s: f64) { ts_max_scalar_f64(dst, a, s); }
fn min_scalar_run(dst: f32[:], a: const f32[:], s: f32) { ts_min_scalar_f32(dst, a, s); }
fn min_scalar_run(dst: f64[:], a: const f64[:], s: f64) { ts_min_scalar_f64(dst, a, s); }

extern fn ts_clamp_f32(dst: f32[:], a: const f32[:], lo: f32, hi: f32);
extern fn ts_clamp_f64(dst: f64[:], a: const f64[:], lo: f64, hi: f64);
extern fn ts_axpy_f32(dst: f32[:], x: const f32[:], alpha: f32);
extern fn ts_axpy_f64(dst: f64[:], x: const f64[:], alpha: f64);

fn clamp_run(dst: f32[:], a: const f32[:], lo: f32, hi: f32) { ts_clamp_f32(dst, a, lo, hi); }
fn clamp_run(dst: f64[:], a: const f64[:], lo: f64, hi: f64) { ts_clamp_f64(dst, a, lo, hi); }
fn axpy_run(dst: f32[:], x: const f32[:], alpha: f32) { ts_axpy_f32(dst, x, alpha); }
fn axpy_run(dst: f64[:], x: const f64[:], alpha: f64) { ts_axpy_f64(dst, x, alpha); }

// --- reductions --------------------------------------------------------------

extern fn ts_sum_f32(a: const f32[:]) -> f32;
extern fn ts_sum_f64(a: const f64[:]) -> f64;
extern fn ts_max_f32(a: const f32[:]) -> f32;
extern fn ts_max_f64(a: const f64[:]) -> f64;
extern fn ts_min_f32(a: const f32[:]) -> f32;
extern fn ts_min_f64(a: const f64[:]) -> f64;
extern fn ts_dot_f32(a: const f32[:], b: const f32[:]) -> f32;
extern fn ts_dot_f64(a: const f64[:], b: const f64[:]) -> f64;

fn sum_run(a: f32[:]) -> f32 { return ts_sum_f32(a); }
fn sum_run(a: f64[:]) -> f64 { return ts_sum_f64(a); }
fn max_run(a: f32[:]) -> f32 { return ts_max_f32(a); }
fn max_run(a: f64[:]) -> f64 { return ts_max_f64(a); }
fn min_run(a: f32[:]) -> f32 { return ts_min_f32(a); }
fn min_run(a: f64[:]) -> f64 { return ts_min_f64(a); }
fn dot_run(a: f32[:], b: f32[:]) -> f32 { return ts_dot_f32(a, b); }
fn dot_run(a: f64[:], b: f64[:]) -> f64 { return ts_dot_f64(a, b); }

// --- matrix products ---------------------------------------------------------

extern fn ts_matmul_flat_f32(dst: f32[:], a: const f32[:], b: const f32[:],
                             m: i64, k: i64, n: i64);
extern fn ts_matmul_flat_f64(dst: f64[:], a: const f64[:], b: const f64[:],
                             m: i64, k: i64, n: i64);
extern fn ts_matmul_transb_f32(dst: f32[:], a: const f32[:], b: const f32[:],
                               m: i64, k: i64, n: i64);
extern fn ts_matmul_transb_f64(dst: f64[:], a: const f64[:], b: const f64[:],
                               m: i64, k: i64, n: i64);

fn matmul_flat_run(dst: f32[:], a: const f32[:], b: const f32[:],
                   m: i64, k: i64, n: i64) { ts_matmul_flat_f32(dst, a, b, m, k, n); }
fn matmul_flat_run(dst: f64[:], a: const f64[:], b: const f64[:],
                   m: i64, k: i64, n: i64) { ts_matmul_flat_f64(dst, a, b, m, k, n); }
fn matmul_transb_run(dst: f32[:], a: const f32[:], b: const f32[:],
                     m: i64, k: i64, n: i64) { ts_matmul_transb_f32(dst, a, b, m, k, n); }
fn matmul_transb_run(dst: f64[:], a: const f64[:], b: const f64[:],
                     m: i64, k: i64, n: i64) { ts_matmul_transb_f64(dst, a, b, m, k, n); }
