/* tensor/include/simd.h -- the vector kernels, written out by hand.
 *
 * `simd fn` in Goose builds one copy of a function body per instruction set, but
 * the body stays scalar C: what makes it fast is the C compiler's loop
 * vectoriser. That works for an elementwise map and stops working for a
 * reduction, where the compiler may not reassociate, and for a dot product with
 * a fixed summation tree. It also does nothing at all on arm64, where Goose
 * compiles only the baseline (`GS_SIMD` is 0 outside x86-64 + clang).
 *
 * This header is the explicit path, and the one that runs on Intel:
 *
 *   x86-64   SSE2 is the baseline every x86-64 CPU has, so it is always built.
 *            AVX2 is chosen at run time by `ts_x86_level`, once, from cpuid.
 *   arm64    NEON, which is the baseline there; no dispatch needed.
 *   else     plain C, which is also what `goose run` gets: TinyCC has neither
 *            <immintrin.h> nor <arm_neon.h>.
 *
 * Numerics, stated because they are testable:
 *
 *   - Elementwise kernels are lane-for-lane identical to the scalar loop. There
 *     is no reassociation, and `divps`/`divpd` round once like `/` does.
 *   - Every reduction (`sum`, `max`, `min`, `dot`) keeps the four-stream tree
 *     that `kernels.goose` documents: four accumulators, lane i feeding stream
 *     i % 4, combined as `(s0 + s1) + (s2 + s3)` with the tail added to s0
 *     first. Same tree, same result, on SSE2, AVX2, NEON and scalar.
 *   - No `fmadd`. The multiply and the add are separate statements, so clang
 *     does not contract them, and a sum does not depend on whether the CPU has
 *     FMA. That costs half the peak FLOPs on the reduction paths and is the
 *     price of the previous bullet; `tests/simd_test.goose` checks it bit for
 *     bit against the scalar reference.
 *   - `maximum`/`minimum` reproduce `if x > y { x } else { y }`, including NaN:
 *     an unordered compare is false, so the right operand is kept.
 *
 * The length of every kernel is the smallest of the slices; a caller that wants
 * a precondition violation to abort checks it in Goose before calling. This
 * mirrors how the slice kernels already behave.
 */

#ifndef GOOSE_TENSOR_SIMD_H
#define GOOSE_TENSOR_SIMD_H

#include <stdint.h>
#include <math.h>

/* No contraction, anywhere in this header. clang's default is
 * `-ffp-contract=on`, and it will fuse a multiply and an add written as two
 * intrinsics into one FMA: the axpy kernel came out with a different last bit
 * on arm64 until this was here, because the vector path fused and the scalar
 * path did not. Writing the operations on separate statements is not enough
 * once they are intrinsics in one basic block. */
#if defined(__clang__)
#pragma clang fp contract(off)
#endif
/* GCC has no equivalent pragma; with it, build with -ffp-contract=off if the
 * bit-for-bit claim across instruction sets matters. clang is the toolchain
 * `goose build` picks by default, and the one the numbers in docs/ were taken
 * with. */

/* The Goose-generated C declares these before including a `c_headers` file. A
 * standalone test compiles with -DTS_STANDALONE and gets its own. */
#ifdef TS_STANDALONE
typedef struct { float  *data; int64_t len; } sl_f32;
typedef struct { double *data; int64_t len; } sl_f64;
#endif

#if defined(__TINYC__)
#define TS_SIMD 0
#elif (defined(__x86_64__) || defined(_M_X64)) && (defined(__clang__) || defined(__GNUC__))
#define TS_SIMD 2
#include <immintrin.h>
#elif (defined(__aarch64__) || defined(_M_ARM64)) && (defined(__clang__) || defined(__GNUC__))
#define TS_SIMD 1
#include <arm_neon.h>
#else
/* MSVC without clang is here too: it has no __attribute__((target)), and its
 * intrinsics need /arch flags rather than a per-function attribute. The scalar
 * path is correct, just slower -- a Windows build with clang-cl gets the
 * kernels. */
#define TS_SIMD 0
#endif

#define TS_MIN3(a, b, c) ((a) < (b) ? ((a) < (c) ? (a) : (c)) : ((b) < (c) ? (b) : (c)))

/* ===========================================================================
 * x86-64: SSE2 always, AVX2 when the CPU and the OS have it. The OS part
 * matters: an OS that does not save YMM state would corrupt it across a context
 * switch. __builtin_cpu_supports checks XCR0 for us.
 * ========================================================================= */
#if TS_SIMD == 2

static int ts_x86_level(void) {
#ifdef TS_FORCE_AVX2
    /* A test hook: Rosetta implements AVX2 but reports no support in cpuid, so
     * the only way to exercise the wide kernels on an Apple host is to ask for
     * them. tests/run.sh builds this on x86-64 macOS when it can. */
    return 1;
#else
    static int level = -1;
    int l = __atomic_load_n(&level, __ATOMIC_RELAXED);
    if (l < 0) {
        __builtin_cpu_init();
        l = __builtin_cpu_supports("avx2") ? 1 : 0;
        __atomic_store_n(&level, l, __ATOMIC_RELAXED);
    }
    return l;
#endif
}

/* --- helpers ------------------------------------------------------------- */

static inline __m128 ts_pmax_ps(__m128 x, __m128 y) {
    __m128 m = _mm_cmpgt_ps(x, y);              /* false when unordered */
    return _mm_or_ps(_mm_and_ps(m, x), _mm_andnot_ps(m, y));
}
static inline __m128 ts_pmin_ps(__m128 x, __m128 y) {
    __m128 m = _mm_cmplt_ps(x, y);
    return _mm_or_ps(_mm_and_ps(m, x), _mm_andnot_ps(m, y));
}
static inline __m128d ts_pmax_pd(__m128d x, __m128d y) {
    __m128d m = _mm_cmpgt_pd(x, y);
    return _mm_or_pd(_mm_and_pd(m, x), _mm_andnot_pd(m, y));
}
static inline __m128d ts_pmin_pd(__m128d x, __m128d y) {
    __m128d m = _mm_cmplt_pd(x, y);
    return _mm_or_pd(_mm_and_pd(m, x), _mm_andnot_pd(m, y));
}
static inline __m128 ts_sel_ps(__m128 m, __m128 t, __m128 f) {
    return _mm_or_ps(_mm_and_ps(m, t), _mm_andnot_ps(m, f));
}
static inline __m128d ts_sel_pd(__m128d m, __m128d t, __m128d f) {
    return _mm_or_pd(_mm_and_pd(m, t), _mm_andnot_pd(m, f));
}

#define TS_AVX2 __attribute__((target("avx2")))

TS_AVX2 static inline __m256 ts_pmax_ps8(__m256 x, __m256 y) {
    __m256 m = _mm256_cmp_ps(x, y, _CMP_GT_OQ);
    return _mm256_or_ps(_mm256_and_ps(m, x), _mm256_andnot_ps(m, y));
}
TS_AVX2 static inline __m256 ts_pmin_ps8(__m256 x, __m256 y) {
    __m256 m = _mm256_cmp_ps(x, y, _CMP_LT_OQ);
    return _mm256_or_ps(_mm256_and_ps(m, x), _mm256_andnot_ps(m, y));
}
TS_AVX2 static inline __m256d ts_pmax_pd4(__m256d x, __m256d y) {
    __m256d m = _mm256_cmp_pd(x, y, _CMP_GT_OQ);
    return _mm256_or_pd(_mm256_and_pd(m, x), _mm256_andnot_pd(m, y));
}
TS_AVX2 static inline __m256d ts_pmin_pd4(__m256d x, __m256d y) {
    __m256d m = _mm256_cmp_pd(x, y, _CMP_LT_OQ);
    return _mm256_or_pd(_mm256_and_pd(m, x), _mm256_andnot_pd(m, y));
}

/* --- f32 binary, SSE2 (4) and AVX2 (8) ----------------------------------- */

#define TS_X86_BIN4F(NAME, OP, OPSC)                                          \
static void ts_##NAME##_f32_sse(sl_f32 d, const sl_f32 a, const sl_f32 b) {   \
    int64_t n = TS_MIN3(d.len, a.len, b.len), i = 0;                          \
    for (; i + 3 < n; i += 4)                                                 \
        _mm_storeu_ps(d.data + i,                                             \
            OP(_mm_loadu_ps(a.data + i), _mm_loadu_ps(b.data + i)));          \
    for (; i < n; i++) d.data[i] = a.data[i] OPSC b.data[i];                  \
}

#define TS_X86_BIN8F(NAME, OP, OPSC)                                          \
TS_AVX2 static void ts_##NAME##_f32_avx(sl_f32 d, const sl_f32 a, const sl_f32 b) { \
    int64_t n = TS_MIN3(d.len, a.len, b.len), i = 0;                          \
    for (; i + 7 < n; i += 8)                                                 \
        _mm256_storeu_ps(d.data + i,                                          \
            OP(_mm256_loadu_ps(a.data + i), _mm256_loadu_ps(b.data + i)));    \
    for (; i < n; i++) d.data[i] = a.data[i] OPSC b.data[i];                  \
}

TS_X86_BIN4F(add,  _mm_add_ps, +)
TS_X86_BIN4F(sub,  _mm_sub_ps, -)
TS_X86_BIN4F(mul,  _mm_mul_ps, *)
TS_X86_BIN4F(div,  _mm_div_ps, /)
TS_X86_BIN8F(add,  _mm256_add_ps, +)
TS_X86_BIN8F(sub,  _mm256_sub_ps, -)
TS_X86_BIN8F(mul,  _mm256_mul_ps, *)
TS_X86_BIN8F(div,  _mm256_div_ps, /)

/* --- f64 binary, SSE2 (2) and AVX2 (4) ----------------------------------- */

#define TS_X86_BIN2D(NAME, OP, OPSC)                                          \
static void ts_##NAME##_f64_sse(sl_f64 d, const sl_f64 a, const sl_f64 b) {   \
    int64_t n = TS_MIN3(d.len, a.len, b.len), i = 0;                          \
    for (; i + 1 < n; i += 2)                                                 \
        _mm_storeu_pd(d.data + i,                                             \
            OP(_mm_loadu_pd(a.data + i), _mm_loadu_pd(b.data + i)));          \
    for (; i < n; i++) d.data[i] = a.data[i] OPSC b.data[i];                  \
}

#define TS_X86_BIN4D(NAME, OP, OPSC)                                          \
TS_AVX2 static void ts_##NAME##_f64_avx(sl_f64 d, const sl_f64 a, const sl_f64 b) { \
    int64_t n = TS_MIN3(d.len, a.len, b.len), i = 0;                          \
    for (; i + 3 < n; i += 4)                                                 \
        _mm256_storeu_pd(d.data + i,                                          \
            OP(_mm256_loadu_pd(a.data + i), _mm256_loadu_pd(b.data + i)));    \
    for (; i < n; i++) d.data[i] = a.data[i] OPSC b.data[i];                  \
}

TS_X86_BIN2D(add,  _mm_add_pd, +)
TS_X86_BIN2D(sub,  _mm_sub_pd, -)
TS_X86_BIN2D(mul,  _mm_mul_pd, *)
TS_X86_BIN2D(div,  _mm_div_pd, /)
TS_X86_BIN4D(add,  _mm256_add_pd, +)
TS_X86_BIN4D(sub,  _mm256_sub_pd, -)
TS_X86_BIN4D(mul,  _mm256_mul_pd, *)
TS_X86_BIN4D(div,  _mm256_div_pd, /)

/* --- f32 max/min binary -------------------------------------------------- */

static void ts_maximum_f32_sse(sl_f32 d, const sl_f32 a, const sl_f32 b) {
    int64_t n = TS_MIN3(d.len, a.len, b.len), i = 0;
    for (; i + 3 < n; i += 4)
        _mm_storeu_ps(d.data + i, ts_pmax_ps(_mm_loadu_ps(a.data + i),
                                             _mm_loadu_ps(b.data + i)));
    for (; i < n; i++) {
        float x = a.data[i], y = b.data[i];
        d.data[i] = x > y ? x : y;
    }
}
TS_AVX2 static void ts_maximum_f32_avx(sl_f32 d, const sl_f32 a, const sl_f32 b) {
    int64_t n = TS_MIN3(d.len, a.len, b.len), i = 0;
    for (; i + 7 < n; i += 8)
        _mm256_storeu_ps(d.data + i, ts_pmax_ps8(_mm256_loadu_ps(a.data + i),
                                                 _mm256_loadu_ps(b.data + i)));
    for (; i < n; i++) {
        float x = a.data[i], y = b.data[i];
        d.data[i] = x > y ? x : y;
    }
}
static void ts_minimum_f32_sse(sl_f32 d, const sl_f32 a, const sl_f32 b) {
    int64_t n = TS_MIN3(d.len, a.len, b.len), i = 0;
    for (; i + 3 < n; i += 4)
        _mm_storeu_ps(d.data + i, ts_pmin_ps(_mm_loadu_ps(a.data + i),
                                             _mm_loadu_ps(b.data + i)));
    for (; i < n; i++) {
        float x = a.data[i], y = b.data[i];
        d.data[i] = x < y ? x : y;
    }
}
TS_AVX2 static void ts_minimum_f32_avx(sl_f32 d, const sl_f32 a, const sl_f32 b) {
    int64_t n = TS_MIN3(d.len, a.len, b.len), i = 0;
    for (; i + 7 < n; i += 8)
        _mm256_storeu_ps(d.data + i, ts_pmin_ps8(_mm256_loadu_ps(a.data + i),
                                                 _mm256_loadu_ps(b.data + i)));
    for (; i < n; i++) {
        float x = a.data[i], y = b.data[i];
        d.data[i] = x < y ? x : y;
    }
}
static void ts_maximum_f64_sse(sl_f64 d, const sl_f64 a, const sl_f64 b) {
    int64_t n = TS_MIN3(d.len, a.len, b.len), i = 0;
    for (; i + 1 < n; i += 2)
        _mm_storeu_pd(d.data + i, ts_pmax_pd(_mm_loadu_pd(a.data + i),
                                             _mm_loadu_pd(b.data + i)));
    for (; i < n; i++) {
        double x = a.data[i], y = b.data[i];
        d.data[i] = x > y ? x : y;
    }
}
TS_AVX2 static void ts_maximum_f64_avx(sl_f64 d, const sl_f64 a, const sl_f64 b) {
    int64_t n = TS_MIN3(d.len, a.len, b.len), i = 0;
    for (; i + 3 < n; i += 4)
        _mm256_storeu_pd(d.data + i, ts_pmax_pd4(_mm256_loadu_pd(a.data + i),
                                                 _mm256_loadu_pd(b.data + i)));
    for (; i < n; i++) {
        double x = a.data[i], y = b.data[i];
        d.data[i] = x > y ? x : y;
    }
}
static void ts_minimum_f64_sse(sl_f64 d, const sl_f64 a, const sl_f64 b) {
    int64_t n = TS_MIN3(d.len, a.len, b.len), i = 0;
    for (; i + 1 < n; i += 2)
        _mm_storeu_pd(d.data + i, ts_pmin_pd(_mm_loadu_pd(a.data + i),
                                             _mm_loadu_pd(b.data + i)));
    for (; i < n; i++) {
        double x = a.data[i], y = b.data[i];
        d.data[i] = x < y ? x : y;
    }
}
TS_AVX2 static void ts_minimum_f64_avx(sl_f64 d, const sl_f64 a, const sl_f64 b) {
    int64_t n = TS_MIN3(d.len, a.len, b.len), i = 0;
    for (; i + 3 < n; i += 4)
        _mm256_storeu_pd(d.data + i, ts_pmin_pd4(_mm256_loadu_pd(a.data + i),
                                                 _mm256_loadu_pd(b.data + i)));
    for (; i < n; i++) {
        double x = a.data[i], y = b.data[i];
        d.data[i] = x < y ? x : y;
    }
}

/* --- unary --------------------------------------------------------------- */

#define TS_X86_UNARY4F(NAME, OP)                                              \
static void ts_##NAME##_f32_sse(sl_f32 d, const sl_f32 a) {                   \
    int64_t n = TS_MIN3(d.len, a.len, a.len), i = 0;                          \
    for (; i + 3 < n; i += 4)                                                 \
        _mm_storeu_ps(d.data + i, OP(_mm_loadu_ps(a.data + i)));              \
    for (; i < n; i++) d.data[i] = NAME##_scalar_f32(a.data[i]);              \
}

static inline float ts_neg_scalar_f32(float x) { return -x; }
static inline float ts_abs_scalar_f32(float x) { return fabsf(x); }
static inline double ts_neg_scalar_f64(double x) { return -x; }
static inline double ts_abs_scalar_f64(double x) { return fabs(x); }

static void ts_neg_f32_sse(sl_f32 d, const sl_f32 a) {
    __m128 sign = _mm_set1_ps(-0.0f);
    int64_t n = TS_MIN3(d.len, a.len, a.len), i = 0;
    for (; i + 3 < n; i += 4)
        _mm_storeu_ps(d.data + i, _mm_xor_ps(_mm_loadu_ps(a.data + i), sign));
    for (; i < n; i++) d.data[i] = -a.data[i];
}
TS_AVX2 static void ts_neg_f32_avx(sl_f32 d, const sl_f32 a) {
    __m256 sign = _mm256_set1_ps(-0.0f);
    int64_t n = TS_MIN3(d.len, a.len, a.len), i = 0;
    for (; i + 7 < n; i += 8)
        _mm256_storeu_ps(d.data + i, _mm256_xor_ps(_mm256_loadu_ps(a.data + i), sign));
    for (; i < n; i++) d.data[i] = -a.data[i];
}
static void ts_abs_f32_sse(sl_f32 d, const sl_f32 a) {
    __m128 sign = _mm_set1_ps(-0.0f);
    int64_t n = TS_MIN3(d.len, a.len, a.len), i = 0;
    for (; i + 3 < n; i += 4)
        _mm_storeu_ps(d.data + i, _mm_andnot_ps(sign, _mm_loadu_ps(a.data + i)));
    for (; i < n; i++) d.data[i] = fabsf(a.data[i]);
}
TS_AVX2 static void ts_abs_f32_avx(sl_f32 d, const sl_f32 a) {
    __m256 sign = _mm256_set1_ps(-0.0f);
    int64_t n = TS_MIN3(d.len, a.len, a.len), i = 0;
    for (; i + 7 < n; i += 8)
        _mm256_storeu_ps(d.data + i, _mm256_andnot_ps(sign, _mm256_loadu_ps(a.data + i)));
    for (; i < n; i++) d.data[i] = fabsf(a.data[i]);
}
static void ts_neg_f64_sse(sl_f64 d, const sl_f64 a) {
    __m128d sign = _mm_set1_pd(-0.0);
    int64_t n = TS_MIN3(d.len, a.len, a.len), i = 0;
    for (; i + 1 < n; i += 2)
        _mm_storeu_pd(d.data + i, _mm_xor_pd(_mm_loadu_pd(a.data + i), sign));
    for (; i < n; i++) d.data[i] = -a.data[i];
}
TS_AVX2 static void ts_neg_f64_avx(sl_f64 d, const sl_f64 a) {
    __m256d sign = _mm256_set1_pd(-0.0);
    int64_t n = TS_MIN3(d.len, a.len, a.len), i = 0;
    for (; i + 3 < n; i += 4)
        _mm256_storeu_pd(d.data + i, _mm256_xor_pd(_mm256_loadu_pd(a.data + i), sign));
    for (; i < n; i++) d.data[i] = -a.data[i];
}
static void ts_abs_f64_sse(sl_f64 d, const sl_f64 a) {
    __m128d sign = _mm_set1_pd(-0.0);
    int64_t n = TS_MIN3(d.len, a.len, a.len), i = 0;
    for (; i + 1 < n; i += 2)
        _mm_storeu_pd(d.data + i, _mm_andnot_pd(sign, _mm_loadu_pd(a.data + i)));
    for (; i < n; i++) d.data[i] = fabs(a.data[i]);
}
TS_AVX2 static void ts_abs_f64_avx(sl_f64 d, const sl_f64 a) {
    __m256d sign = _mm256_set1_pd(-0.0);
    int64_t n = TS_MIN3(d.len, a.len, a.len), i = 0;
    for (; i + 3 < n; i += 4)
        _mm256_storeu_pd(d.data + i, _mm256_andnot_pd(sign, _mm256_loadu_pd(a.data + i)));
    for (; i < n; i++) d.data[i] = fabs(a.data[i]);
}

/* --- fill / copy --------------------------------------------------------- */

static void ts_fill_f32_sse(sl_f32 d, float v) {
    __m128 s = _mm_set1_ps(v);
    int64_t n = d.len, i = 0;
    for (; i + 3 < n; i += 4) _mm_storeu_ps(d.data + i, s);
    for (; i < n; i++) d.data[i] = v;
}
TS_AVX2 static void ts_fill_f32_avx(sl_f32 d, float v) {
    __m256 s = _mm256_set1_ps(v);
    int64_t n = d.len, i = 0;
    for (; i + 7 < n; i += 8) _mm256_storeu_ps(d.data + i, s);
    for (; i < n; i++) d.data[i] = v;
}
static void ts_fill_f64_sse(sl_f64 d, double v) {
    __m128d s = _mm_set1_pd(v);
    int64_t n = d.len, i = 0;
    for (; i + 1 < n; i += 2) _mm_storeu_pd(d.data + i, s);
    for (; i < n; i++) d.data[i] = v;
}
TS_AVX2 static void ts_fill_f64_avx(sl_f64 d, double v) {
    __m256d s = _mm256_set1_pd(v);
    int64_t n = d.len, i = 0;
    for (; i + 3 < n; i += 4) _mm256_storeu_pd(d.data + i, s);
    for (; i < n; i++) d.data[i] = v;
}

static void ts_copy_f32_sse(sl_f32 d, const sl_f32 a) {
    int64_t n = TS_MIN3(d.len, a.len, a.len), i = 0;
    for (; i + 3 < n; i += 4)
        _mm_storeu_ps(d.data + i, _mm_loadu_ps(a.data + i));
    for (; i < n; i++) d.data[i] = a.data[i];
}
TS_AVX2 static void ts_copy_f32_avx(sl_f32 d, const sl_f32 a) {
    int64_t n = TS_MIN3(d.len, a.len, a.len), i = 0;
    for (; i + 7 < n; i += 8)
        _mm256_storeu_ps(d.data + i, _mm256_loadu_ps(a.data + i));
    for (; i < n; i++) d.data[i] = a.data[i];
}
static void ts_copy_f64_sse(sl_f64 d, const sl_f64 a) {
    int64_t n = TS_MIN3(d.len, a.len, a.len), i = 0;
    for (; i + 1 < n; i += 2)
        _mm_storeu_pd(d.data + i, _mm_loadu_pd(a.data + i));
    for (; i < n; i++) d.data[i] = a.data[i];
}
TS_AVX2 static void ts_copy_f64_avx(sl_f64 d, const sl_f64 a) {
    int64_t n = TS_MIN3(d.len, a.len, a.len), i = 0;
    for (; i + 3 < n; i += 4)
        _mm256_storeu_pd(d.data + i, _mm256_loadu_pd(a.data + i));
    for (; i < n; i++) d.data[i] = a.data[i];
}

/* --- scalar broadcast ---------------------------------------------------- */

#define TS_X86_SCALAR4F(NAME, OP, OPSC)                                       \
static void ts_##NAME##_f32_sse(sl_f32 d, const sl_f32 a, float s) {          \
    int64_t n = TS_MIN3(d.len, a.len, a.len), i = 0;                          \
    __m128 sv = _mm_set1_ps(s);                                               \
    for (; i + 3 < n; i += 4)                                                 \
        _mm_storeu_ps(d.data + i, OP(_mm_loadu_ps(a.data + i), sv));          \
    for (; i < n; i++) d.data[i] = a.data[i] OPSC s;                          \
}
#define TS_X86_SCALAR8F(NAME, OP, OPSC)                                       \
TS_AVX2 static void ts_##NAME##_f32_avx(sl_f32 d, const sl_f32 a, float s) {  \
    int64_t n = TS_MIN3(d.len, a.len, a.len), i = 0;                          \
    __m256 sv = _mm256_set1_ps(s);                                            \
    for (; i + 7 < n; i += 8)                                                 \
        _mm256_storeu_ps(d.data + i, OP(_mm256_loadu_ps(a.data + i), sv));    \
    for (; i < n; i++) d.data[i] = a.data[i] OPSC s;                          \
}
#define TS_X86_SCALAR2D(NAME, OP, OPSC)                                       \
static void ts_##NAME##_f64_sse(sl_f64 d, const sl_f64 a, double s) {         \
    int64_t n = TS_MIN3(d.len, a.len, a.len), i = 0;                          \
    __m128d sv = _mm_set1_pd(s);                                              \
    for (; i + 1 < n; i += 2)                                                 \
        _mm_storeu_pd(d.data + i, OP(_mm_loadu_pd(a.data + i), sv));          \
    for (; i < n; i++) d.data[i] = a.data[i] OPSC s;                          \
}
#define TS_X86_SCALAR4D(NAME, OP, OPSC)                                       \
TS_AVX2 static void ts_##NAME##_f64_avx(sl_f64 d, const sl_f64 a, double s) { \
    int64_t n = TS_MIN3(d.len, a.len, a.len), i = 0;                          \
    __m256d sv = _mm256_set1_pd(s);                                           \
    for (; i + 3 < n; i += 4)                                                 \
        _mm256_storeu_pd(d.data + i, OP(_mm256_loadu_pd(a.data + i), sv));    \
    for (; i < n; i++) d.data[i] = a.data[i] OPSC s;                          \
}

TS_X86_SCALAR4F(add_scalar, _mm_add_ps, +)
TS_X86_SCALAR4F(sub_scalar, _mm_sub_ps, -)
TS_X86_SCALAR4F(mul_scalar, _mm_mul_ps, *)
TS_X86_SCALAR4F(div_scalar, _mm_div_ps, /)
TS_X86_SCALAR8F(add_scalar, _mm256_add_ps, +)
TS_X86_SCALAR8F(sub_scalar, _mm256_sub_ps, -)
TS_X86_SCALAR8F(mul_scalar, _mm256_mul_ps, *)
TS_X86_SCALAR8F(div_scalar, _mm256_div_ps, /)
TS_X86_SCALAR2D(add_scalar, _mm_add_pd, +)
TS_X86_SCALAR2D(sub_scalar, _mm_sub_pd, -)
TS_X86_SCALAR2D(mul_scalar, _mm_mul_pd, *)
TS_X86_SCALAR2D(div_scalar, _mm_div_pd, /)
TS_X86_SCALAR4D(add_scalar, _mm256_add_pd, +)
TS_X86_SCALAR4D(sub_scalar, _mm256_sub_pd, -)
TS_X86_SCALAR4D(mul_scalar, _mm256_mul_pd, *)
TS_X86_SCALAR4D(div_scalar, _mm256_div_pd, /)

/* max_scalar / min_scalar are `if x > s { x } else { s }`, so the compare
 * semantics matter and they are written out rather than macro'd. */
static void ts_max_scalar_f32_sse(sl_f32 d, const sl_f32 a, float s) {
    __m128 sv = _mm_set1_ps(s);
    int64_t n = TS_MIN3(d.len, a.len, a.len), i = 0;
    for (; i + 3 < n; i += 4)
        _mm_storeu_ps(d.data + i, ts_pmax_ps(_mm_loadu_ps(a.data + i), sv));
    for (; i < n; i++) { float x = a.data[i]; d.data[i] = x > s ? x : s; }
}
TS_AVX2 static void ts_max_scalar_f32_avx(sl_f32 d, const sl_f32 a, float s) {
    __m256 sv = _mm256_set1_ps(s);
    int64_t n = TS_MIN3(d.len, a.len, a.len), i = 0;
    for (; i + 7 < n; i += 8)
        _mm256_storeu_ps(d.data + i, ts_pmax_ps8(_mm256_loadu_ps(a.data + i), sv));
    for (; i < n; i++) { float x = a.data[i]; d.data[i] = x > s ? x : s; }
}
static void ts_min_scalar_f32_sse(sl_f32 d, const sl_f32 a, float s) {
    __m128 sv = _mm_set1_ps(s);
    int64_t n = TS_MIN3(d.len, a.len, a.len), i = 0;
    for (; i + 3 < n; i += 4)
        _mm_storeu_ps(d.data + i, ts_pmin_ps(_mm_loadu_ps(a.data + i), sv));
    for (; i < n; i++) { float x = a.data[i]; d.data[i] = x < s ? x : s; }
}
TS_AVX2 static void ts_min_scalar_f32_avx(sl_f32 d, const sl_f32 a, float s) {
    __m256 sv = _mm256_set1_ps(s);
    int64_t n = TS_MIN3(d.len, a.len, a.len), i = 0;
    for (; i + 7 < n; i += 8)
        _mm256_storeu_ps(d.data + i, ts_pmin_ps8(_mm256_loadu_ps(a.data + i), sv));
    for (; i < n; i++) { float x = a.data[i]; d.data[i] = x < s ? x : s; }
}
static void ts_max_scalar_f64_sse(sl_f64 d, const sl_f64 a, double s) {
    __m128d sv = _mm_set1_pd(s);
    int64_t n = TS_MIN3(d.len, a.len, a.len), i = 0;
    for (; i + 1 < n; i += 2)
        _mm_storeu_pd(d.data + i, ts_pmax_pd(_mm_loadu_pd(a.data + i), sv));
    for (; i < n; i++) { double x = a.data[i]; d.data[i] = x > s ? x : s; }
}
TS_AVX2 static void ts_max_scalar_f64_avx(sl_f64 d, const sl_f64 a, double s) {
    __m256d sv = _mm256_set1_pd(s);
    int64_t n = TS_MIN3(d.len, a.len, a.len), i = 0;
    for (; i + 3 < n; i += 4)
        _mm256_storeu_pd(d.data + i, ts_pmax_pd4(_mm256_loadu_pd(a.data + i), sv));
    for (; i < n; i++) { double x = a.data[i]; d.data[i] = x > s ? x : s; }
}
static void ts_min_scalar_f64_sse(sl_f64 d, const sl_f64 a, double s) {
    __m128d sv = _mm_set1_pd(s);
    int64_t n = TS_MIN3(d.len, a.len, a.len), i = 0;
    for (; i + 1 < n; i += 2)
        _mm_storeu_pd(d.data + i, ts_pmin_pd(_mm_loadu_pd(a.data + i), sv));
    for (; i < n; i++) { double x = a.data[i]; d.data[i] = x < s ? x : s; }
}
TS_AVX2 static void ts_min_scalar_f64_avx(sl_f64 d, const sl_f64 a, double s) {
    __m256d sv = _mm256_set1_pd(s);
    int64_t n = TS_MIN3(d.len, a.len, a.len), i = 0;
    for (; i + 3 < n; i += 4)
        _mm256_storeu_pd(d.data + i, ts_pmin_pd4(_mm256_loadu_pd(a.data + i), sv));
    for (; i < n; i++) { double x = a.data[i]; d.data[i] = x < s ? x : s; }
}

/* --- clamp --------------------------------------------------------------- */

static void ts_clamp_f32_sse(sl_f32 d, const sl_f32 a, float lo, float hi) {
    __m128 lov = _mm_set1_ps(lo), hiv = _mm_set1_ps(hi);
    int64_t n = TS_MIN3(d.len, a.len, a.len), i = 0;
    for (; i + 3 < n; i += 4) {
        __m128 x = _mm_loadu_ps(a.data + i);
        __m128 r = ts_sel_ps(_mm_cmplt_ps(x, lov), lov,
                    ts_sel_ps(_mm_cmpgt_ps(x, hiv), hiv, x));
        _mm_storeu_ps(d.data + i, r);
    }
    for (; i < n; i++) {
        float x = a.data[i];
        d.data[i] = x < lo ? lo : (x > hi ? hi : x);
    }
}
TS_AVX2 static void ts_clamp_f32_avx(sl_f32 d, const sl_f32 a, float lo, float hi) {
    __m256 lov = _mm256_set1_ps(lo), hiv = _mm256_set1_ps(hi);
    int64_t n = TS_MIN3(d.len, a.len, a.len), i = 0;
    for (; i + 7 < n; i += 8) {
        __m256 x = _mm256_loadu_ps(a.data + i);
        __m256 lt = _mm256_cmp_ps(x, lov, _CMP_LT_OQ);
        __m256 gt = _mm256_cmp_ps(x, hiv, _CMP_GT_OQ);
        __m256 r = _mm256_blendv_ps(x, hiv, gt);
        r = _mm256_blendv_ps(r, lov, lt);
        _mm256_storeu_ps(d.data + i, r);
    }
    for (; i < n; i++) {
        float x = a.data[i];
        d.data[i] = x < lo ? lo : (x > hi ? hi : x);
    }
}
static void ts_clamp_f64_sse(sl_f64 d, const sl_f64 a, double lo, double hi) {
    __m128d lov = _mm_set1_pd(lo), hiv = _mm_set1_pd(hi);
    int64_t n = TS_MIN3(d.len, a.len, a.len), i = 0;
    for (; i + 1 < n; i += 2) {
        __m128d x = _mm_loadu_pd(a.data + i);
        __m128d r = ts_sel_pd(_mm_cmplt_pd(x, lov), lov,
                     ts_sel_pd(_mm_cmpgt_pd(x, hiv), hiv, x));
        _mm_storeu_pd(d.data + i, r);
    }
    for (; i < n; i++) {
        double x = a.data[i];
        d.data[i] = x < lo ? lo : (x > hi ? hi : x);
    }
}
TS_AVX2 static void ts_clamp_f64_avx(sl_f64 d, const sl_f64 a, double lo, double hi) {
    __m256d lov = _mm256_set1_pd(lo), hiv = _mm256_set1_pd(hi);
    int64_t n = TS_MIN3(d.len, a.len, a.len), i = 0;
    for (; i + 3 < n; i += 4) {
        __m256d x = _mm256_loadu_pd(a.data + i);
        __m256d lt = _mm256_cmp_pd(x, lov, _CMP_LT_OQ);
        __m256d gt = _mm256_cmp_pd(x, hiv, _CMP_GT_OQ);
        __m256d r = _mm256_blendv_pd(x, hiv, gt);
        r = _mm256_blendv_pd(r, lov, lt);
        _mm256_storeu_pd(d.data + i, r);
    }
    for (; i < n; i++) {
        double x = a.data[i];
        d.data[i] = x < lo ? lo : (x > hi ? hi : x);
    }
}

/* --- axpy: d += x * alpha ------------------------------------------------ */

static void ts_axpy_f32_sse(sl_f32 d, const sl_f32 x, float alpha) {
    __m128 av = _mm_set1_ps(alpha);
    int64_t n = TS_MIN3(d.len, x.len, x.len), i = 0;
    for (; i + 3 < n; i += 4) {
        __m128 p = _mm_mul_ps(_mm_loadu_ps(x.data + i), av);
        _mm_storeu_ps(d.data + i, _mm_add_ps(_mm_loadu_ps(d.data + i), p));
    }
    for (; i < n; i++) d.data[i] += x.data[i] * alpha;
}
TS_AVX2 static void ts_axpy_f32_avx(sl_f32 d, const sl_f32 x, float alpha) {
    __m256 av = _mm256_set1_ps(alpha);
    int64_t n = TS_MIN3(d.len, x.len, x.len), i = 0;
    for (; i + 7 < n; i += 8) {
        __m256 p = _mm256_mul_ps(_mm256_loadu_ps(x.data + i), av);
        _mm256_storeu_ps(d.data + i, _mm256_add_ps(_mm256_loadu_ps(d.data + i), p));
    }
    for (; i < n; i++) d.data[i] += x.data[i] * alpha;
}
static void ts_axpy_f64_sse(sl_f64 d, const sl_f64 x, double alpha) {
    __m128d av = _mm_set1_pd(alpha);
    int64_t n = TS_MIN3(d.len, x.len, x.len), i = 0;
    for (; i + 1 < n; i += 2) {
        __m128d p = _mm_mul_pd(_mm_loadu_pd(x.data + i), av);
        _mm_storeu_pd(d.data + i, _mm_add_pd(_mm_loadu_pd(d.data + i), p));
    }
    for (; i < n; i++) d.data[i] += x.data[i] * alpha;
}
TS_AVX2 static void ts_axpy_f64_avx(sl_f64 d, const sl_f64 x, double alpha) {
    __m256d av = _mm256_set1_pd(alpha);
    int64_t n = TS_MIN3(d.len, x.len, x.len), i = 0;
    for (; i + 3 < n; i += 4) {
        __m256d p = _mm256_mul_pd(_mm256_loadu_pd(x.data + i), av);
        _mm256_storeu_pd(d.data + i, _mm256_add_pd(_mm256_loadu_pd(d.data + i), p));
    }
    for (; i < n; i++) d.data[i] += x.data[i] * alpha;
}

/* --- reductions ----------------------------------------------------------
 * Four streams, always: lane k of the accumulator is stream k. SSE2 and NEON
 * have exactly that width for f32, and f64 uses two lanes there; the tree is
 * `(s0 + s1) + (s2 + s3)` for f32 and `s0 + s1` for f64, as in kernels.goose.
 * AVX2 is not used here on purpose: eight lanes would be a different tree.
 */

static float ts_sum_f32_sse(const sl_f32 a) {
    __m128 s = _mm_setzero_ps();
    int64_t n = a.len, i = 0;
    for (; i + 3 < n; i += 4) s = _mm_add_ps(s, _mm_loadu_ps(a.data + i));
    float t[4];
    _mm_storeu_ps(t, s);
    float s0 = t[0], s1 = t[1], s2 = t[2], s3 = t[3];
    for (; i < n; i++) s0 += a.data[i];
    return (s0 + s1) + (s2 + s3);
}
static double ts_sum_f64_sse(const sl_f64 a) {
    __m128d s = _mm_setzero_pd();
    int64_t n = a.len, i = 0;
    for (; i + 1 < n; i += 2) s = _mm_add_pd(s, _mm_loadu_pd(a.data + i));
    double t[2];
    _mm_storeu_pd(t, s);
    double s0 = t[0], s1 = t[1];
    for (; i < n; i++) s0 += a.data[i];
    return s0 + s1;
}

static float ts_max_f32_sse(const sl_f32 a) {
    int64_t n = a.len, i = 0;
    __m128 m = _mm_set1_ps(a.data[0]);
    for (; i + 3 < n; i += 4) m = ts_pmax_ps(m, _mm_loadu_ps(a.data + i));
    float t[4];
    _mm_storeu_ps(t, m);
    float m0 = t[0];
    for (; i < n; i++) { float x = a.data[i]; if (x > m0) m0 = x; }
    if (t[1] > m0) m0 = t[1];
    if (t[2] > m0) m0 = t[2];
    if (t[3] > m0) m0 = t[3];
    return m0;
}
static float ts_min_f32_sse(const sl_f32 a) {
    int64_t n = a.len, i = 0;
    __m128 m = _mm_set1_ps(a.data[0]);
    for (; i + 3 < n; i += 4) m = ts_pmin_ps(m, _mm_loadu_ps(a.data + i));
    float t[4];
    _mm_storeu_ps(t, m);
    float m0 = t[0];
    for (; i < n; i++) { float x = a.data[i]; if (x < m0) m0 = x; }
    if (t[1] < m0) m0 = t[1];
    if (t[2] < m0) m0 = t[2];
    if (t[3] < m0) m0 = t[3];
    return m0;
}
static double ts_max_f64_sse(const sl_f64 a) {
    int64_t n = a.len, i = 0;
    __m128d m = _mm_set1_pd(a.data[0]);
    for (; i + 1 < n; i += 2) m = ts_pmax_pd(m, _mm_loadu_pd(a.data + i));
    double t[2];
    _mm_storeu_pd(t, m);
    double m0 = t[0];
    for (; i < n; i++) { double x = a.data[i]; if (x > m0) m0 = x; }
    if (t[1] > m0) m0 = t[1];
    return m0;
}
static double ts_min_f64_sse(const sl_f64 a) {
    int64_t n = a.len, i = 0;
    __m128d m = _mm_set1_pd(a.data[0]);
    for (; i + 1 < n; i += 2) m = ts_pmin_pd(m, _mm_loadu_pd(a.data + i));
    double t[2];
    _mm_storeu_pd(t, m);
    double m0 = t[0];
    for (; i < n; i++) { double x = a.data[i]; if (x < m0) m0 = x; }
    if (t[1] < m0) m0 = t[1];
    return m0;
}

static float ts_dot_f32_sse(const sl_f32 a, const sl_f32 b) {
    int64_t n = TS_MIN3(a.len, b.len, b.len), i = 0;
    __m128 s = _mm_setzero_ps();
    for (; i + 3 < n; i += 4) {
        __m128 p = _mm_mul_ps(_mm_loadu_ps(a.data + i), _mm_loadu_ps(b.data + i));
        s = _mm_add_ps(s, p);
    }
    float t[4];
    _mm_storeu_ps(t, s);
    float s0 = t[0], s1 = t[1], s2 = t[2], s3 = t[3];
    for (; i < n; i++) s0 += a.data[i] * b.data[i];
    return (s0 + s1) + (s2 + s3);
}
static double ts_dot_f64_sse(const sl_f64 a, const sl_f64 b) {
    int64_t n = TS_MIN3(a.len, b.len, b.len), i = 0;
    __m128d s = _mm_setzero_pd();
    for (; i + 1 < n; i += 2) {
        __m128d p = _mm_mul_pd(_mm_loadu_pd(a.data + i), _mm_loadu_pd(b.data + i));
        s = _mm_add_pd(s, p);
    }
    double t[2];
    _mm_storeu_pd(t, s);
    double s0 = t[0], s1 = t[1];
    for (; i < n; i++) s0 += a.data[i] * b.data[i];
    return s0 + s1;
}

/* --- matmul_transb: dst (m, n) = a (m, k) @ b (n, k)^T -------------------
 * Four output columns in flight, four lanes over k inside each. The reduction
 * per column is the dot product above, so a row of the result is bit-identical
 * to calling ts_dot_f32 on the same two rows.
 */
static float ts_dot4_f32(const float *pa, const float *pb, int64_t k) {
    int64_t p = 0;
    __m128 s = _mm_setzero_ps();
    for (; p + 3 < k; p += 4) {
        __m128 x = _mm_mul_ps(_mm_loadu_ps(pa + p), _mm_loadu_ps(pb + p));
        s = _mm_add_ps(s, x);
    }
    float t[4];
    _mm_storeu_ps(t, s);
    float s0 = t[0];
    for (; p < k; p++) s0 += pa[p] * pb[p];
    return (s0 + t[1]) + (t[2] + t[3]);
}
static double ts_dot2_f64(const double *pa, const double *pb, int64_t k) {
    int64_t p = 0;
    __m128d s = _mm_setzero_pd();
    for (; p + 1 < k; p += 2) {
        __m128d x = _mm_mul_pd(_mm_loadu_pd(pa + p), _mm_loadu_pd(pb + p));
        s = _mm_add_pd(s, x);
    }
    double t[2];
    _mm_storeu_pd(t, s);
    double s0 = t[0];
    for (; p < k; p++) s0 += pa[p] * pb[p];
    return s0 + t[1];
}

static void ts_matmul_transb_f32_sse(sl_f32 d, const sl_f32 a, const sl_f32 b,
                                     int64_t m, int64_t k, int64_t n) {
    for (int64_t i = 0; i < m; i++) {
        const float *arow = a.data + i * k;
        float *drow = d.data + i * n;
        int64_t j = 0;
        for (; j + 3 < n; j += 4) {
            drow[j]     = ts_dot4_f32(arow, b.data + (j + 0) * k, k);
            drow[j + 1] = ts_dot4_f32(arow, b.data + (j + 1) * k, k);
            drow[j + 2] = ts_dot4_f32(arow, b.data + (j + 2) * k, k);
            drow[j + 3] = ts_dot4_f32(arow, b.data + (j + 3) * k, k);
        }
        for (; j < n; j++) drow[j] = ts_dot4_f32(arow, b.data + j * k, k);
    }
}
static void ts_matmul_transb_f64_sse(sl_f64 d, const sl_f64 a, const sl_f64 b,
                                     int64_t m, int64_t k, int64_t n) {
    for (int64_t i = 0; i < m; i++) {
        const double *arow = a.data + i * k;
        double *drow = d.data + i * n;
        for (int64_t j = 0; j < n; j++)
            drow[j] = ts_dot2_f64(arow, b.data + j * k, k);
    }
}

/* --- matmul_flat: dst (m, n) = a (m, k) @ b (k, n) -----------------------
 * Vectorised across columns, not along k: row p of b is contiguous, so eight
 * columns of the output are eight lanes of one accumulator, and each lane still
 * sums over k in order. That is the scalar loop's order, per column.
 */
static void ts_matmul_flat_f32_sse(sl_f32 d, const sl_f32 a, const sl_f32 b,
                                   int64_t m, int64_t k, int64_t n) {
    for (int64_t i = 0; i < m; i++) {
        const float *arow = a.data + i * k;
        float *drow = d.data + i * n;
        int64_t j = 0;
        for (; j + 3 < n; j += 4) {
            __m128 acc = _mm_setzero_ps();
            for (int64_t p = 0; p < k; p++) {
                __m128 pv = _mm_mul_ps(_mm_set1_ps(arow[p]),
                                       _mm_loadu_ps(b.data + p * n + j));
                acc = _mm_add_ps(acc, pv);
            }
            _mm_storeu_ps(drow + j, acc);
        }
        for (; j < n; j++) {
            float s = 0.0f;
            for (int64_t p = 0; p < k; p++) s += arow[p] * b.data[p * n + j];
            drow[j] = s;
        }
    }
}
TS_AVX2 static void ts_matmul_flat_f32_avx(sl_f32 d, const sl_f32 a, const sl_f32 b,
                                           int64_t m, int64_t k, int64_t n) {
    for (int64_t i = 0; i < m; i++) {
        const float *arow = a.data + i * k;
        float *drow = d.data + i * n;
        int64_t j = 0;
        for (; j + 7 < n; j += 8) {
            __m256 acc = _mm256_setzero_ps();
            for (int64_t p = 0; p < k; p++) {
                __m256 pv = _mm256_mul_ps(_mm256_set1_ps(arow[p]),
                                          _mm256_loadu_ps(b.data + p * n + j));
                acc = _mm256_add_ps(acc, pv);
            }
            _mm256_storeu_ps(drow + j, acc);
        }
        for (; j < n; j++) {
            float s = 0.0f;
            for (int64_t p = 0; p < k; p++) s += arow[p] * b.data[p * n + j];
            drow[j] = s;
        }
    }
}
static void ts_matmul_flat_f64_sse(sl_f64 d, const sl_f64 a, const sl_f64 b,
                                   int64_t m, int64_t k, int64_t n) {
    for (int64_t i = 0; i < m; i++) {
        const double *arow = a.data + i * k;
        double *drow = d.data + i * n;
        int64_t j = 0;
        for (; j + 1 < n; j += 2) {
            __m128d acc = _mm_setzero_pd();
            for (int64_t p = 0; p < k; p++) {
                __m128d pv = _mm_mul_pd(_mm_set1_pd(arow[p]),
                                        _mm_loadu_pd(b.data + p * n + j));
                acc = _mm_add_pd(acc, pv);
            }
            _mm_storeu_pd(drow + j, acc);
        }
        for (; j < n; j++) {
            double s = 0.0;
            for (int64_t p = 0; p < k; p++) s += arow[p] * b.data[p * n + j];
            drow[j] = s;
        }
    }
}
TS_AVX2 static void ts_matmul_flat_f64_avx(sl_f64 d, const sl_f64 a, const sl_f64 b,
                                           int64_t m, int64_t k, int64_t n) {
    for (int64_t i = 0; i < m; i++) {
        const double *arow = a.data + i * k;
        double *drow = d.data + i * n;
        int64_t j = 0;
        for (; j + 3 < n; j += 4) {
            __m256d acc = _mm256_setzero_pd();
            for (int64_t p = 0; p < k; p++) {
                __m256d pv = _mm256_mul_pd(_mm256_set1_pd(arow[p]),
                                           _mm256_loadu_pd(b.data + p * n + j));
                acc = _mm256_add_pd(acc, pv);
            }
            _mm256_storeu_pd(drow + j, acc);
        }
        for (; j < n; j++) {
            double s = 0.0;
            for (int64_t p = 0; p < k; p++) s += arow[p] * b.data[p * n + j];
            drow[j] = s;
        }
    }
}

#endif /* TS_SIMD == 2 */

/* ===========================================================================
 * arm64: NEON is part of the baseline, so this is the only path and there is no
 * dispatch. Widths match the x86 SSE2 ones exactly (4 x f32, 2 x f64), which is
 * what keeps the reduction trees identical.
 * ========================================================================= */
#if TS_SIMD == 1

#define TS_NEON_BIN4F(NAME, OP, OPSC)                                         \
static void ts_##NAME##_f32_neon(sl_f32 d, const sl_f32 a, const sl_f32 b) {  \
    int64_t n = TS_MIN3(d.len, a.len, b.len), i = 0;                          \
    for (; i + 3 < n; i += 4)                                                 \
        vst1q_f32(d.data + i,                                                 \
            OP(vld1q_f32(a.data + i), vld1q_f32(b.data + i)));                \
    for (; i < n; i++) d.data[i] = a.data[i] OPSC b.data[i];                  \
}
#define TS_NEON_BIN2D(NAME, OP, OPSC)                                         \
static void ts_##NAME##_f64_neon(sl_f64 d, const sl_f64 a, const sl_f64 b) {  \
    int64_t n = TS_MIN3(d.len, a.len, b.len), i = 0;                          \
    for (; i + 1 < n; i += 2)                                                 \
        vst1q_f64(d.data + i,                                                 \
            OP(vld1q_f64(a.data + i), vld1q_f64(b.data + i)));                \
    for (; i < n; i++) d.data[i] = a.data[i] OPSC b.data[i];                  \
}

TS_NEON_BIN4F(add, vaddq_f32, +)
TS_NEON_BIN4F(sub, vsubq_f32, -)
TS_NEON_BIN4F(mul, vmulq_f32, *)
TS_NEON_BIN4F(div, vdivq_f32, /)
TS_NEON_BIN2D(add, vaddq_f64, +)
TS_NEON_BIN2D(sub, vsubq_f64, -)
TS_NEON_BIN2D(mul, vmulq_f64, *)
TS_NEON_BIN2D(div, vdivq_f64, /)

static inline float32x4_t ts_pmaxq_f32(float32x4_t x, float32x4_t y) {
    return vbslq_f32(vcgtq_f32(x, y), x, y);    /* unordered keeps y */
}
static inline float32x4_t ts_pminq_f32(float32x4_t x, float32x4_t y) {
    return vbslq_f32(vcltq_f32(x, y), x, y);
}
static inline float64x2_t ts_pmaxq_f64(float64x2_t x, float64x2_t y) {
    return vbslq_f64(vcgtq_f64(x, y), x, y);
}
static inline float64x2_t ts_pminq_f64(float64x2_t x, float64x2_t y) {
    return vbslq_f64(vcltq_f64(x, y), x, y);
}

static void ts_maximum_f32_neon(sl_f32 d, const sl_f32 a, const sl_f32 b) {
    int64_t n = TS_MIN3(d.len, a.len, b.len), i = 0;
    for (; i + 3 < n; i += 4)
        vst1q_f32(d.data + i, ts_pmaxq_f32(vld1q_f32(a.data + i), vld1q_f32(b.data + i)));
    for (; i < n; i++) { float x = a.data[i], y = b.data[i]; d.data[i] = x > y ? x : y; }
}
static void ts_minimum_f32_neon(sl_f32 d, const sl_f32 a, const sl_f32 b) {
    int64_t n = TS_MIN3(d.len, a.len, b.len), i = 0;
    for (; i + 3 < n; i += 4)
        vst1q_f32(d.data + i, ts_pminq_f32(vld1q_f32(a.data + i), vld1q_f32(b.data + i)));
    for (; i < n; i++) { float x = a.data[i], y = b.data[i]; d.data[i] = x < y ? x : y; }
}
static void ts_maximum_f64_neon(sl_f64 d, const sl_f64 a, const sl_f64 b) {
    int64_t n = TS_MIN3(d.len, a.len, b.len), i = 0;
    for (; i + 1 < n; i += 2)
        vst1q_f64(d.data + i, ts_pmaxq_f64(vld1q_f64(a.data + i), vld1q_f64(b.data + i)));
    for (; i < n; i++) { double x = a.data[i], y = b.data[i]; d.data[i] = x > y ? x : y; }
}
static void ts_minimum_f64_neon(sl_f64 d, const sl_f64 a, const sl_f64 b) {
    int64_t n = TS_MIN3(d.len, a.len, b.len), i = 0;
    for (; i + 1 < n; i += 2)
        vst1q_f64(d.data + i, ts_pminq_f64(vld1q_f64(a.data + i), vld1q_f64(b.data + i)));
    for (; i < n; i++) { double x = a.data[i], y = b.data[i]; d.data[i] = x < y ? x : y; }
}

static void ts_neg_f32_neon(sl_f32 d, const sl_f32 a) {
    int64_t n = TS_MIN3(d.len, a.len, a.len), i = 0;
    for (; i + 3 < n; i += 4) vst1q_f32(d.data + i, vnegq_f32(vld1q_f32(a.data + i)));
    for (; i < n; i++) d.data[i] = -a.data[i];
}
static void ts_abs_f32_neon(sl_f32 d, const sl_f32 a) {
    int64_t n = TS_MIN3(d.len, a.len, a.len), i = 0;
    for (; i + 3 < n; i += 4) vst1q_f32(d.data + i, vabsq_f32(vld1q_f32(a.data + i)));
    for (; i < n; i++) d.data[i] = fabsf(a.data[i]);
}
static void ts_neg_f64_neon(sl_f64 d, const sl_f64 a) {
    int64_t n = TS_MIN3(d.len, a.len, a.len), i = 0;
    for (; i + 1 < n; i += 2) vst1q_f64(d.data + i, vnegq_f64(vld1q_f64(a.data + i)));
    for (; i < n; i++) d.data[i] = -a.data[i];
}
static void ts_abs_f64_neon(sl_f64 d, const sl_f64 a) {
    int64_t n = TS_MIN3(d.len, a.len, a.len), i = 0;
    for (; i + 1 < n; i += 2) vst1q_f64(d.data + i, vabsq_f64(vld1q_f64(a.data + i)));
    for (; i < n; i++) d.data[i] = fabs(a.data[i]);
}

static void ts_fill_f32_neon(sl_f32 d, float v) {
    float32x4_t s = vdupq_n_f32(v);
    int64_t n = d.len, i = 0;
    for (; i + 3 < n; i += 4) vst1q_f32(d.data + i, s);
    for (; i < n; i++) d.data[i] = v;
}
static void ts_fill_f64_neon(sl_f64 d, double v) {
    float64x2_t s = vdupq_n_f64(v);
    int64_t n = d.len, i = 0;
    for (; i + 1 < n; i += 2) vst1q_f64(d.data + i, s);
    for (; i < n; i++) d.data[i] = v;
}
static void ts_copy_f32_neon(sl_f32 d, const sl_f32 a) {
    int64_t n = TS_MIN3(d.len, a.len, a.len), i = 0;
    for (; i + 3 < n; i += 4) vst1q_f32(d.data + i, vld1q_f32(a.data + i));
    for (; i < n; i++) d.data[i] = a.data[i];
}
static void ts_copy_f64_neon(sl_f64 d, const sl_f64 a) {
    int64_t n = TS_MIN3(d.len, a.len, a.len), i = 0;
    for (; i + 1 < n; i += 2) vst1q_f64(d.data + i, vld1q_f64(a.data + i));
    for (; i < n; i++) d.data[i] = a.data[i];
}

#define TS_NEON_SCALAR4F(NAME, OP, OPSC)                                      \
static void ts_##NAME##_f32_neon(sl_f32 d, const sl_f32 a, float s) {         \
    float32x4_t sv = vdupq_n_f32(s);                                          \
    int64_t n = TS_MIN3(d.len, a.len, a.len), i = 0;                          \
    for (; i + 3 < n; i += 4)                                                 \
        vst1q_f32(d.data + i, OP(vld1q_f32(a.data + i), sv));                 \
    for (; i < n; i++) d.data[i] = a.data[i] OPSC s;                          \
}
#define TS_NEON_SCALAR2D(NAME, OP, OPSC)                                      \
static void ts_##NAME##_f64_neon(sl_f64 d, const sl_f64 a, double s) {        \
    float64x2_t sv = vdupq_n_f64(s);                                          \
    int64_t n = TS_MIN3(d.len, a.len, a.len), i = 0;                          \
    for (; i + 1 < n; i += 2)                                                 \
        vst1q_f64(d.data + i, OP(vld1q_f64(a.data + i), sv));                 \
    for (; i < n; i++) d.data[i] = a.data[i] OPSC s;                          \
}

TS_NEON_SCALAR4F(add_scalar, vaddq_f32, +)
TS_NEON_SCALAR4F(sub_scalar, vsubq_f32, -)
TS_NEON_SCALAR4F(mul_scalar, vmulq_f32, *)
TS_NEON_SCALAR4F(div_scalar, vdivq_f32, /)
TS_NEON_SCALAR2D(add_scalar, vaddq_f64, +)
TS_NEON_SCALAR2D(sub_scalar, vsubq_f64, -)
TS_NEON_SCALAR2D(mul_scalar, vmulq_f64, *)
TS_NEON_SCALAR2D(div_scalar, vdivq_f64, /)

static void ts_max_scalar_f32_neon(sl_f32 d, const sl_f32 a, float s) {
    float32x4_t sv = vdupq_n_f32(s);
    int64_t n = TS_MIN3(d.len, a.len, a.len), i = 0;
    for (; i + 3 < n; i += 4)
        vst1q_f32(d.data + i, ts_pmaxq_f32(vld1q_f32(a.data + i), sv));
    for (; i < n; i++) { float x = a.data[i]; d.data[i] = x > s ? x : s; }
}
static void ts_min_scalar_f32_neon(sl_f32 d, const sl_f32 a, float s) {
    float32x4_t sv = vdupq_n_f32(s);
    int64_t n = TS_MIN3(d.len, a.len, a.len), i = 0;
    for (; i + 3 < n; i += 4)
        vst1q_f32(d.data + i, ts_pminq_f32(vld1q_f32(a.data + i), sv));
    for (; i < n; i++) { float x = a.data[i]; d.data[i] = x < s ? x : s; }
}
static void ts_max_scalar_f64_neon(sl_f64 d, const sl_f64 a, double s) {
    float64x2_t sv = vdupq_n_f64(s);
    int64_t n = TS_MIN3(d.len, a.len, a.len), i = 0;
    for (; i + 1 < n; i += 2)
        vst1q_f64(d.data + i, ts_pmaxq_f64(vld1q_f64(a.data + i), sv));
    for (; i < n; i++) { double x = a.data[i]; d.data[i] = x > s ? x : s; }
}
static void ts_min_scalar_f64_neon(sl_f64 d, const sl_f64 a, double s) {
    float64x2_t sv = vdupq_n_f64(s);
    int64_t n = TS_MIN3(d.len, a.len, a.len), i = 0;
    for (; i + 1 < n; i += 2)
        vst1q_f64(d.data + i, ts_pminq_f64(vld1q_f64(a.data + i), sv));
    for (; i < n; i++) { double x = a.data[i]; d.data[i] = x < s ? x : s; }
}

static void ts_clamp_f32_neon(sl_f32 d, const sl_f32 a, float lo, float hi) {
    float32x4_t lov = vdupq_n_f32(lo), hiv = vdupq_n_f32(hi);
    int64_t n = TS_MIN3(d.len, a.len, a.len), i = 0;
    for (; i + 3 < n; i += 4) {
        float32x4_t x = vld1q_f32(a.data + i);
        float32x4_t r = vbslq_f32(vcltq_f32(x, lov), lov,
                         vbslq_f32(vcgtq_f32(x, hiv), hiv, x));
        vst1q_f32(d.data + i, r);
    }
    for (; i < n; i++) {
        float x = a.data[i];
        d.data[i] = x < lo ? lo : (x > hi ? hi : x);
    }
}
static void ts_clamp_f64_neon(sl_f64 d, const sl_f64 a, double lo, double hi) {
    float64x2_t lov = vdupq_n_f64(lo), hiv = vdupq_n_f64(hi);
    int64_t n = TS_MIN3(d.len, a.len, a.len), i = 0;
    for (; i + 1 < n; i += 2) {
        float64x2_t x = vld1q_f64(a.data + i);
        float64x2_t r = vbslq_f64(vcltq_f64(x, lov), lov,
                         vbslq_f64(vcgtq_f64(x, hiv), hiv, x));
        vst1q_f64(d.data + i, r);
    }
    for (; i < n; i++) {
        double x = a.data[i];
        d.data[i] = x < lo ? lo : (x > hi ? hi : x);
    }
}

static void ts_axpy_f32_neon(sl_f32 d, const sl_f32 x, float alpha) {
    float32x4_t av = vdupq_n_f32(alpha);
    int64_t n = TS_MIN3(d.len, x.len, x.len), i = 0;
    for (; i + 3 < n; i += 4) {
        float32x4_t p = vmulq_f32(vld1q_f32(x.data + i), av);
        vst1q_f32(d.data + i, vaddq_f32(vld1q_f32(d.data + i), p));
    }
    for (; i < n; i++) d.data[i] += x.data[i] * alpha;
}
static void ts_axpy_f64_neon(sl_f64 d, const sl_f64 x, double alpha) {
    float64x2_t av = vdupq_n_f64(alpha);
    int64_t n = TS_MIN3(d.len, x.len, x.len), i = 0;
    for (; i + 1 < n; i += 2) {
        float64x2_t p = vmulq_f64(vld1q_f64(x.data + i), av);
        vst1q_f64(d.data + i, vaddq_f64(vld1q_f64(d.data + i), p));
    }
    for (; i < n; i++) d.data[i] += x.data[i] * alpha;
}

static float ts_sum_f32_neon(const sl_f32 a) {
    float32x4_t s = vdupq_n_f32(0.0f);
    int64_t n = a.len, i = 0;
    for (; i + 3 < n; i += 4) s = vaddq_f32(s, vld1q_f32(a.data + i));
    float s0 = vgetq_lane_f32(s, 0), s1 = vgetq_lane_f32(s, 1);
    float s2 = vgetq_lane_f32(s, 2), s3 = vgetq_lane_f32(s, 3);
    for (; i < n; i++) s0 += a.data[i];
    return (s0 + s1) + (s2 + s3);
}
static double ts_sum_f64_neon(const sl_f64 a) {
    float64x2_t s = vdupq_n_f64(0.0);
    int64_t n = a.len, i = 0;
    for (; i + 1 < n; i += 2) s = vaddq_f64(s, vld1q_f64(a.data + i));
    double s0 = vgetq_lane_f64(s, 0), s1 = vgetq_lane_f64(s, 1);
    for (; i < n; i++) s0 += a.data[i];
    return s0 + s1;
}
static float ts_max_f32_neon(const sl_f32 a) {
    int64_t n = a.len, i = 0;
    float32x4_t m = vdupq_n_f32(a.data[0]);
    for (; i + 3 < n; i += 4) m = ts_pmaxq_f32(m, vld1q_f32(a.data + i));
    float m0 = vgetq_lane_f32(m, 0);
    for (; i < n; i++) { float x = a.data[i]; if (x > m0) m0 = x; }
    float m1 = vgetq_lane_f32(m, 1), m2 = vgetq_lane_f32(m, 2), m3 = vgetq_lane_f32(m, 3);
    if (m1 > m0) m0 = m1;
    if (m2 > m0) m0 = m2;
    if (m3 > m0) m0 = m3;
    return m0;
}
static float ts_min_f32_neon(const sl_f32 a) {
    int64_t n = a.len, i = 0;
    float32x4_t m = vdupq_n_f32(a.data[0]);
    for (; i + 3 < n; i += 4) m = ts_pminq_f32(m, vld1q_f32(a.data + i));
    float m0 = vgetq_lane_f32(m, 0);
    for (; i < n; i++) { float x = a.data[i]; if (x < m0) m0 = x; }
    float m1 = vgetq_lane_f32(m, 1), m2 = vgetq_lane_f32(m, 2), m3 = vgetq_lane_f32(m, 3);
    if (m1 < m0) m0 = m1;
    if (m2 < m0) m0 = m2;
    if (m3 < m0) m0 = m3;
    return m0;
}
static double ts_max_f64_neon(const sl_f64 a) {
    int64_t n = a.len, i = 0;
    float64x2_t m = vdupq_n_f64(a.data[0]);
    for (; i + 1 < n; i += 2) m = ts_pmaxq_f64(m, vld1q_f64(a.data + i));
    double m0 = vgetq_lane_f64(m, 0);
    for (; i < n; i++) { double x = a.data[i]; if (x > m0) m0 = x; }
    double m1 = vgetq_lane_f64(m, 1);
    if (m1 > m0) m0 = m1;
    return m0;
}
static double ts_min_f64_neon(const sl_f64 a) {
    int64_t n = a.len, i = 0;
    float64x2_t m = vdupq_n_f64(a.data[0]);
    for (; i + 1 < n; i += 2) m = ts_pminq_f64(m, vld1q_f64(a.data + i));
    double m0 = vgetq_lane_f64(m, 0);
    for (; i < n; i++) { double x = a.data[i]; if (x < m0) m0 = x; }
    double m1 = vgetq_lane_f64(m, 1);
    if (m1 < m0) m0 = m1;
    return m0;
}
static float ts_dot_f32_neon(const sl_f32 a, const sl_f32 b) {
    int64_t n = TS_MIN3(a.len, b.len, b.len), i = 0;
    float32x4_t s = vdupq_n_f32(0.0f);
    for (; i + 3 < n; i += 4) {
        float32x4_t p = vmulq_f32(vld1q_f32(a.data + i), vld1q_f32(b.data + i));
        s = vaddq_f32(s, p);
    }
    float s0 = vgetq_lane_f32(s, 0), s1 = vgetq_lane_f32(s, 1);
    float s2 = vgetq_lane_f32(s, 2), s3 = vgetq_lane_f32(s, 3);
    for (; i < n; i++) s0 += a.data[i] * b.data[i];
    return (s0 + s1) + (s2 + s3);
}
static double ts_dot_f64_neon(const sl_f64 a, const sl_f64 b) {
    int64_t n = TS_MIN3(a.len, b.len, b.len), i = 0;
    float64x2_t s = vdupq_n_f64(0.0);
    for (; i + 1 < n; i += 2) {
        float64x2_t p = vmulq_f64(vld1q_f64(a.data + i), vld1q_f64(b.data + i));
        s = vaddq_f64(s, p);
    }
    double s0 = vgetq_lane_f64(s, 0), s1 = vgetq_lane_f64(s, 1);
    for (; i < n; i++) s0 += a.data[i] * b.data[i];
    return s0 + s1;
}

static float ts_dot4_f32_neon(const float *pa, const float *pb, int64_t k) {
    int64_t p = 0;
    float32x4_t s = vdupq_n_f32(0.0f);
    for (; p + 3 < k; p += 4)
        s = vaddq_f32(s, vmulq_f32(vld1q_f32(pa + p), vld1q_f32(pb + p)));
    float t0 = vgetq_lane_f32(s, 0), t1 = vgetq_lane_f32(s, 1);
    float t2 = vgetq_lane_f32(s, 2), t3 = vgetq_lane_f32(s, 3);
    for (; p < k; p++) t0 += pa[p] * pb[p];
    return (t0 + t1) + (t2 + t3);
}
static double ts_dot2_f64_neon(const double *pa, const double *pb, int64_t k) {
    int64_t p = 0;
    float64x2_t s = vdupq_n_f64(0.0);
    for (; p + 1 < k; p += 2)
        s = vaddq_f64(s, vmulq_f64(vld1q_f64(pa + p), vld1q_f64(pb + p)));
    double t0 = vgetq_lane_f64(s, 0), t1 = vgetq_lane_f64(s, 1);
    for (; p < k; p++) t0 += pa[p] * pb[p];
    return t0 + t1;
}

static void ts_matmul_transb_f32_neon(sl_f32 d, const sl_f32 a, const sl_f32 b,
                                      int64_t m, int64_t k, int64_t n) {
    for (int64_t i = 0; i < m; i++) {
        const float *arow = a.data + i * k;
        float *drow = d.data + i * n;
        for (int64_t j = 0; j < n; j++)
            drow[j] = ts_dot4_f32_neon(arow, b.data + j * k, k);
    }
}
static void ts_matmul_transb_f64_neon(sl_f64 d, const sl_f64 a, const sl_f64 b,
                                      int64_t m, int64_t k, int64_t n) {
    for (int64_t i = 0; i < m; i++) {
        const double *arow = a.data + i * k;
        double *drow = d.data + i * n;
        for (int64_t j = 0; j < n; j++)
            drow[j] = ts_dot2_f64_neon(arow, b.data + j * k, k);
    }
}

static void ts_matmul_flat_f32_neon(sl_f32 d, const sl_f32 a, const sl_f32 b,
                                    int64_t m, int64_t k, int64_t n) {
    for (int64_t i = 0; i < m; i++) {
        const float *arow = a.data + i * k;
        float *drow = d.data + i * n;
        int64_t j = 0;
        for (; j + 3 < n; j += 4) {
            float32x4_t acc = vdupq_n_f32(0.0f);
            for (int64_t p = 0; p < k; p++)
                acc = vaddq_f32(acc, vmulq_f32(vdupq_n_f32(arow[p]),
                                               vld1q_f32(b.data + p * n + j)));
            vst1q_f32(drow + j, acc);
        }
        for (; j < n; j++) {
            float s = 0.0f;
            for (int64_t p = 0; p < k; p++) s += arow[p] * b.data[p * n + j];
            drow[j] = s;
        }
    }
}
static void ts_matmul_flat_f64_neon(sl_f64 d, const sl_f64 a, const sl_f64 b,
                                    int64_t m, int64_t k, int64_t n) {
    for (int64_t i = 0; i < m; i++) {
        const double *arow = a.data + i * k;
        double *drow = d.data + i * n;
        int64_t j = 0;
        for (; j + 1 < n; j += 2) {
            float64x2_t acc = vdupq_n_f64(0.0);
            for (int64_t p = 0; p < k; p++)
                acc = vaddq_f64(acc, vmulq_f64(vdupq_n_f64(arow[p]),
                                               vld1q_f64(b.data + p * n + j)));
            vst1q_f64(drow + j, acc);
        }
        for (; j < n; j++) {
            double s = 0.0;
            for (int64_t p = 0; p < k; p++) s += arow[p] * b.data[p * n + j];
            drow[j] = s;
        }
    }
}

#endif /* TS_SIMD == 1 */

/* ===========================================================================
 * Plain C. Also what `goose run` uses, because TinyCC has no intrinsics.
 * ========================================================================= */
#if TS_SIMD == 0

#define TS_C_BIN(NAME, SUF, T, OPSC)                                          \
static void ts_##NAME##_##SUF##_scalar(sl_##SUF d, const sl_##SUF a, const sl_##SUF b) { \
    int64_t n = TS_MIN3(d.len, a.len, b.len);                                 \
    for (int64_t i = 0; i < n; i++) d.data[i] = a.data[i] OPSC b.data[i];     \
}
#define TS_C_UNARY(NAME, SUF, OPSC)                                           \
static void ts_##NAME##_##SUF##_scalar(sl_##SUF d, const sl_##SUF a) {         \
    int64_t n = TS_MIN3(d.len, a.len, a.len);                                 \
    for (int64_t i = 0; i < n; i++) d.data[i] = OPSC(a.data[i]);              \
}
#define TS_C_SCALAR(NAME, SUF, T, OPSC)                                       \
static void ts_##NAME##_##SUF##_scalar(sl_##SUF d, const sl_##SUF a, T s) {    \
    int64_t n = TS_MIN3(d.len, a.len, a.len);                                 \
    for (int64_t i = 0; i < n; i++) d.data[i] = a.data[i] OPSC s;             \
}

TS_C_BIN(add, f32, float, +)
TS_C_BIN(sub, f32, float, -)
TS_C_BIN(mul, f32, float, *)
TS_C_BIN(div, f32, float, /)
TS_C_BIN(add, f64, double, +)
TS_C_BIN(sub, f64, double, -)
TS_C_BIN(mul, f64, double, *)
TS_C_BIN(div, f64, double, /)

static void ts_maximum_f32_scalar(sl_f32 d, const sl_f32 a, const sl_f32 b) {
    int64_t n = TS_MIN3(d.len, a.len, b.len);
    for (int64_t i = 0; i < n; i++) { float x = a.data[i], y = b.data[i]; d.data[i] = x > y ? x : y; }
}
static void ts_minimum_f32_scalar(sl_f32 d, const sl_f32 a, const sl_f32 b) {
    int64_t n = TS_MIN3(d.len, a.len, b.len);
    for (int64_t i = 0; i < n; i++) { float x = a.data[i], y = b.data[i]; d.data[i] = x < y ? x : y; }
}
static void ts_maximum_f64_scalar(sl_f64 d, const sl_f64 a, const sl_f64 b) {
    int64_t n = TS_MIN3(d.len, a.len, b.len);
    for (int64_t i = 0; i < n; i++) { double x = a.data[i], y = b.data[i]; d.data[i] = x > y ? x : y; }
}
static void ts_minimum_f64_scalar(sl_f64 d, const sl_f64 a, const sl_f64 b) {
    int64_t n = TS_MIN3(d.len, a.len, b.len);
    for (int64_t i = 0; i < n; i++) { double x = a.data[i], y = b.data[i]; d.data[i] = x < y ? x : y; }
}

TS_C_UNARY(neg, f32, -)
TS_C_UNARY(abs, f32, fabsf)
TS_C_UNARY(neg, f64, -)
TS_C_UNARY(abs, f64, fabs)

static void ts_fill_f32_scalar(sl_f32 d, float v) {
    for (int64_t i = 0; i < d.len; i++) d.data[i] = v;
}
static void ts_fill_f64_scalar(sl_f64 d, double v) {
    for (int64_t i = 0; i < d.len; i++) d.data[i] = v;
}
static void ts_copy_f32_scalar(sl_f32 d, const sl_f32 a) {
    int64_t n = TS_MIN3(d.len, a.len, a.len);
    for (int64_t i = 0; i < n; i++) d.data[i] = a.data[i];
}
static void ts_copy_f64_scalar(sl_f64 d, const sl_f64 a) {
    int64_t n = TS_MIN3(d.len, a.len, a.len);
    for (int64_t i = 0; i < n; i++) d.data[i] = a.data[i];
}

TS_C_SCALAR(add_scalar, f32, float, +)
TS_C_SCALAR(sub_scalar, f32, float, -)
TS_C_SCALAR(mul_scalar, f32, float, *)
TS_C_SCALAR(div_scalar, f32, float, /)
TS_C_SCALAR(add_scalar, f64, double, +)
TS_C_SCALAR(sub_scalar, f64, double, -)
TS_C_SCALAR(mul_scalar, f64, double, *)
TS_C_SCALAR(div_scalar, f64, double, /)

static void ts_max_scalar_f32_scalar(sl_f32 d, const sl_f32 a, float s) {
    int64_t n = TS_MIN3(d.len, a.len, a.len);
    for (int64_t i = 0; i < n; i++) { float x = a.data[i]; d.data[i] = x > s ? x : s; }
}
static void ts_min_scalar_f32_scalar(sl_f32 d, const sl_f32 a, float s) {
    int64_t n = TS_MIN3(d.len, a.len, a.len);
    for (int64_t i = 0; i < n; i++) { float x = a.data[i]; d.data[i] = x < s ? x : s; }
}
static void ts_max_scalar_f64_scalar(sl_f64 d, const sl_f64 a, double s) {
    int64_t n = TS_MIN3(d.len, a.len, a.len);
    for (int64_t i = 0; i < n; i++) { double x = a.data[i]; d.data[i] = x > s ? x : s; }
}
static void ts_min_scalar_f64_scalar(sl_f64 d, const sl_f64 a, double s) {
    int64_t n = TS_MIN3(d.len, a.len, a.len);
    for (int64_t i = 0; i < n; i++) { double x = a.data[i]; d.data[i] = x < s ? x : s; }
}
static void ts_clamp_f32_scalar(sl_f32 d, const sl_f32 a, float lo, float hi) {
    int64_t n = TS_MIN3(d.len, a.len, a.len);
    for (int64_t i = 0; i < n; i++) {
        float x = a.data[i];
        d.data[i] = x < lo ? lo : (x > hi ? hi : x);
    }
}
static void ts_clamp_f64_scalar(sl_f64 d, const sl_f64 a, double lo, double hi) {
    int64_t n = TS_MIN3(d.len, a.len, a.len);
    for (int64_t i = 0; i < n; i++) {
        double x = a.data[i];
        d.data[i] = x < lo ? lo : (x > hi ? hi : x);
    }
}
static void ts_axpy_f32_scalar(sl_f32 d, const sl_f32 x, float alpha) {
    int64_t n = TS_MIN3(d.len, x.len, x.len);
    for (int64_t i = 0; i < n; i++) d.data[i] += x.data[i] * alpha;
}
static void ts_axpy_f64_scalar(sl_f64 d, const sl_f64 x, double alpha) {
    int64_t n = TS_MIN3(d.len, x.len, x.len);
    for (int64_t i = 0; i < n; i++) d.data[i] += x.data[i] * alpha;
}

static float ts_sum_f32_scalar(const sl_f32 a) {
    int64_t n = a.len, i = 0;
    float s0 = 0.0f, s1 = 0.0f, s2 = 0.0f, s3 = 0.0f;
    for (; i + 3 < n; i += 4) {
        s0 += a.data[i]; s1 += a.data[i + 1];
        s2 += a.data[i + 2]; s3 += a.data[i + 3];
    }
    for (; i < n; i++) s0 += a.data[i];
    return (s0 + s1) + (s2 + s3);
}
static double ts_sum_f64_scalar(const sl_f64 a) {
    int64_t n = a.len, i = 0;
    double s0 = 0.0, s1 = 0.0;
    for (; i + 1 < n; i += 2) { s0 += a.data[i]; s1 += a.data[i + 1]; }
    for (; i < n; i++) s0 += a.data[i];
    return s0 + s1;
}
static float ts_max_f32_scalar(const sl_f32 a) {
    int64_t n = a.len, i = 0;
    float m0 = a.data[0], m1 = a.data[0], m2 = a.data[0], m3 = a.data[0];
    for (; i + 3 < n; i += 4) {
        float x0 = a.data[i], x1 = a.data[i + 1], x2 = a.data[i + 2], x3 = a.data[i + 3];
        if (x0 > m0) m0 = x0;
        if (x1 > m1) m1 = x1;
        if (x2 > m2) m2 = x2;
        if (x3 > m3) m3 = x3;
    }
    for (; i < n; i++) { float x = a.data[i]; if (x > m0) m0 = x; }
    if (m1 > m0) m0 = m1;
    if (m2 > m0) m0 = m2;
    if (m3 > m0) m0 = m3;
    return m0;
}
static float ts_min_f32_scalar(const sl_f32 a) {
    int64_t n = a.len, i = 0;
    float m0 = a.data[0], m1 = a.data[0], m2 = a.data[0], m3 = a.data[0];
    for (; i + 3 < n; i += 4) {
        float x0 = a.data[i], x1 = a.data[i + 1], x2 = a.data[i + 2], x3 = a.data[i + 3];
        if (x0 < m0) m0 = x0;
        if (x1 < m1) m1 = x1;
        if (x2 < m2) m2 = x2;
        if (x3 < m3) m3 = x3;
    }
    for (; i < n; i++) { float x = a.data[i]; if (x < m0) m0 = x; }
    if (m1 < m0) m0 = m1;
    if (m2 < m0) m0 = m2;
    if (m3 < m0) m0 = m3;
    return m0;
}
static double ts_max_f64_scalar(const sl_f64 a) {
    int64_t n = a.len, i = 0;
    double m0 = a.data[0], m1 = a.data[0];
    for (; i + 1 < n; i += 2) {
        double x0 = a.data[i], x1 = a.data[i + 1];
        if (x0 > m0) m0 = x0;
        if (x1 > m1) m1 = x1;
    }
    for (; i < n; i++) { double x = a.data[i]; if (x > m0) m0 = x; }
    if (m1 > m0) m0 = m1;
    return m0;
}
static double ts_min_f64_scalar(const sl_f64 a) {
    int64_t n = a.len, i = 0;
    double m0 = a.data[0], m1 = a.data[0];
    for (; i + 1 < n; i += 2) {
        double x0 = a.data[i], x1 = a.data[i + 1];
        if (x0 < m0) m0 = x0;
        if (x1 < m1) m1 = x1;
    }
    for (; i < n; i++) { double x = a.data[i]; if (x < m0) m0 = x; }
    if (m1 < m0) m0 = m1;
    return m0;
}
static float ts_dot_f32_scalar(const sl_f32 a, const sl_f32 b) {
    int64_t n = TS_MIN3(a.len, b.len, b.len), i = 0;
    float s0 = 0.0f, s1 = 0.0f, s2 = 0.0f, s3 = 0.0f;
    for (; i + 3 < n; i += 4) {
        s0 += a.data[i] * b.data[i];
        s1 += a.data[i + 1] * b.data[i + 1];
        s2 += a.data[i + 2] * b.data[i + 2];
        s3 += a.data[i + 3] * b.data[i + 3];
    }
    for (; i < n; i++) s0 += a.data[i] * b.data[i];
    return (s0 + s1) + (s2 + s3);
}
static double ts_dot_f64_scalar(const sl_f64 a, const sl_f64 b) {
    int64_t n = TS_MIN3(a.len, b.len, b.len), i = 0;
    double s0 = 0.0, s1 = 0.0;
    for (; i + 1 < n; i += 2) {
        s0 += a.data[i] * b.data[i];
        s1 += a.data[i + 1] * b.data[i + 1];
    }
    for (; i < n; i++) s0 += a.data[i] * b.data[i];
    return s0 + s1;
}

static void ts_matmul_flat_f32_scalar(sl_f32 d, const sl_f32 a, const sl_f32 b,
                                      int64_t m, int64_t k, int64_t n) {
    for (int64_t i = 0; i < m; i++) {
        for (int64_t j = 0; j < n; j++) {
            float s = 0.0f;
            for (int64_t p = 0; p < k; p++) s += a.data[i * k + p] * b.data[p * n + j];
            d.data[i * n + j] = s;
        }
    }
}
static void ts_matmul_flat_f64_scalar(sl_f64 d, const sl_f64 a, const sl_f64 b,
                                      int64_t m, int64_t k, int64_t n) {
    for (int64_t i = 0; i < m; i++) {
        for (int64_t j = 0; j < n; j++) {
            double s = 0.0;
            for (int64_t p = 0; p < k; p++) s += a.data[i * k + p] * b.data[p * n + j];
            d.data[i * n + j] = s;
        }
    }
}
static void ts_matmul_transb_f32_scalar(sl_f32 d, const sl_f32 a, const sl_f32 b,
                                        int64_t m, int64_t k, int64_t n) {
    for (int64_t i = 0; i < m; i++)
        for (int64_t j = 0; j < n; j++)
            d.data[i * n + j] = ts_dot_f32_scalar(
                (sl_f32){ a.data + i * k, k }, (sl_f32){ b.data + j * k, k });
}
static void ts_matmul_transb_f64_scalar(sl_f64 d, const sl_f64 a, const sl_f64 b,
                                        int64_t m, int64_t k, int64_t n) {
    for (int64_t i = 0; i < m; i++)
        for (int64_t j = 0; j < n; j++)
            d.data[i * n + j] = ts_dot_f64_scalar(
                (sl_f64){ a.data + i * k, k }, (sl_f64){ b.data + j * k, k });
}

#endif /* TS_SIMD == 0 */

/* ===========================================================================
 * The entry points Goose calls. One name per operator, per element type; the
 * real-width kernel is chosen here, once per call.
 * ========================================================================= */

#if TS_SIMD == 2
#define TS_PICK(NAME, SUF)                                                    \
    if (ts_x86_level() >= 1) { ts_##NAME##_##SUF##_avx(d, a, b); return; }    \
    ts_##NAME##_##SUF##_sse(d, a, b); return;
#elif TS_SIMD == 1
#define TS_PICK(NAME, SUF) ts_##NAME##_##SUF##_neon(d, a, b); return;
#else
#define TS_PICK(NAME, SUF) ts_##NAME##_##SUF##_scalar(d, a, b); return;
#endif

#if TS_SIMD == 2
#define TS_PICK1(NAME, SUF)                                                   \
    if (ts_x86_level() >= 1) { ts_##NAME##_##SUF##_avx(d, a); return; }       \
    ts_##NAME##_##SUF##_sse(d, a); return;
#define TS_PICKS(NAME, SUF)                                                   \
    if (ts_x86_level() >= 1) { ts_##NAME##_##SUF##_avx(d, a, s); return; }    \
    ts_##NAME##_##SUF##_sse(d, a, s); return;
#define TS_PICKR(NAME, SUF)                                                   \
    if (ts_x86_level() >= 1) { ts_##NAME##_##SUF##_avx(d, a); return; }       \
    ts_##NAME##_##SUF##_sse(d, a); return;
#elif TS_SIMD == 1
#define TS_PICK1(NAME, SUF) ts_##NAME##_##SUF##_neon(d, a); return;
#define TS_PICKS(NAME, SUF) ts_##NAME##_##SUF##_neon(d, a, s); return;
#else
#define TS_PICK1(NAME, SUF) ts_##NAME##_##SUF##_scalar(d, a); return;
#define TS_PICKS(NAME, SUF) ts_##NAME##_##SUF##_scalar(d, a, s); return;
#endif

/* Elementwise binary: f32 and f64. */
#define TS_BIN_ENTRY(NAME, SUF)                                               \
static void ts_##NAME##_##SUF(sl_##SUF d, const sl_##SUF a, const sl_##SUF b) { \
    TS_PICK(NAME, SUF)                                                        \
}
TS_BIN_ENTRY(add, f32)
TS_BIN_ENTRY(sub, f32)
TS_BIN_ENTRY(mul, f32)
TS_BIN_ENTRY(div, f32)
TS_BIN_ENTRY(maximum, f32)
TS_BIN_ENTRY(minimum, f32)
TS_BIN_ENTRY(add, f64)
TS_BIN_ENTRY(sub, f64)
TS_BIN_ENTRY(mul, f64)
TS_BIN_ENTRY(div, f64)
TS_BIN_ENTRY(maximum, f64)
TS_BIN_ENTRY(minimum, f64)

#define TS_UNARY_ENTRY(NAME, SUF)                                             \
static void ts_##NAME##_##SUF(sl_##SUF d, const sl_##SUF a) {                  \
    TS_PICK1(NAME, SUF)                                                       \
}
TS_UNARY_ENTRY(neg, f32)
TS_UNARY_ENTRY(abs, f32)
TS_UNARY_ENTRY(neg, f64)
TS_UNARY_ENTRY(abs, f64)

static void ts_fill_f32(sl_f32 d, float v) {
#if TS_SIMD == 2
    if (ts_x86_level() >= 1) { ts_fill_f32_avx(d, v); return; }
    ts_fill_f32_sse(d, v); return;
#elif TS_SIMD == 1
    ts_fill_f32_neon(d, v); return;
#else
    ts_fill_f32_scalar(d, v); return;
#endif
}
static void ts_fill_f64(sl_f64 d, double v) {
#if TS_SIMD == 2
    if (ts_x86_level() >= 1) { ts_fill_f64_avx(d, v); return; }
    ts_fill_f64_sse(d, v); return;
#elif TS_SIMD == 1
    ts_fill_f64_neon(d, v); return;
#else
    ts_fill_f64_scalar(d, v); return;
#endif
}
static void ts_copy_f32(sl_f32 d, const sl_f32 a) {
#if TS_SIMD == 2
    if (ts_x86_level() >= 1) { ts_copy_f32_avx(d, a); return; }
    ts_copy_f32_sse(d, a); return;
#elif TS_SIMD == 1
    ts_copy_f32_neon(d, a); return;
#else
    ts_copy_f32_scalar(d, a); return;
#endif
}
static void ts_copy_f64(sl_f64 d, const sl_f64 a) {
#if TS_SIMD == 2
    if (ts_x86_level() >= 1) { ts_copy_f64_avx(d, a); return; }
    ts_copy_f64_sse(d, a); return;
#elif TS_SIMD == 1
    ts_copy_f64_neon(d, a); return;
#else
    ts_copy_f64_scalar(d, a); return;
#endif
}

#define TS_SCALAR_ENTRY(NAME, SUF, T)                                         \
static void ts_##NAME##_##SUF(sl_##SUF d, const sl_##SUF a, T s) {            \
    TS_PICKS(NAME, SUF)                                                       \
}
TS_SCALAR_ENTRY(add_scalar, f32, float)
TS_SCALAR_ENTRY(sub_scalar, f32, float)
TS_SCALAR_ENTRY(mul_scalar, f32, float)
TS_SCALAR_ENTRY(div_scalar, f32, float)
TS_SCALAR_ENTRY(max_scalar, f32, float)
TS_SCALAR_ENTRY(min_scalar, f32, float)
TS_SCALAR_ENTRY(add_scalar, f64, double)
TS_SCALAR_ENTRY(sub_scalar, f64, double)
TS_SCALAR_ENTRY(mul_scalar, f64, double)
TS_SCALAR_ENTRY(div_scalar, f64, double)
TS_SCALAR_ENTRY(max_scalar, f64, double)
TS_SCALAR_ENTRY(min_scalar, f64, double)

static void ts_clamp_f32(sl_f32 d, const sl_f32 a, float lo, float hi) {
#if TS_SIMD == 2
    if (ts_x86_level() >= 1) { ts_clamp_f32_avx(d, a, lo, hi); return; }
    ts_clamp_f32_sse(d, a, lo, hi); return;
#elif TS_SIMD == 1
    ts_clamp_f32_neon(d, a, lo, hi); return;
#else
    ts_clamp_f32_scalar(d, a, lo, hi); return;
#endif
}
static void ts_clamp_f64(sl_f64 d, const sl_f64 a, double lo, double hi) {
#if TS_SIMD == 2
    if (ts_x86_level() >= 1) { ts_clamp_f64_avx(d, a, lo, hi); return; }
    ts_clamp_f64_sse(d, a, lo, hi); return;
#elif TS_SIMD == 1
    ts_clamp_f64_neon(d, a, lo, hi); return;
#else
    ts_clamp_f64_scalar(d, a, lo, hi); return;
#endif
}
static void ts_axpy_f32(sl_f32 d, const sl_f32 x, float alpha) {
#if TS_SIMD == 2
    if (ts_x86_level() >= 1) { ts_axpy_f32_avx(d, x, alpha); return; }
    ts_axpy_f32_sse(d, x, alpha); return;
#elif TS_SIMD == 1
    ts_axpy_f32_neon(d, x, alpha); return;
#else
    ts_axpy_f32_scalar(d, x, alpha); return;
#endif
}
static void ts_axpy_f64(sl_f64 d, const sl_f64 x, double alpha) {
#if TS_SIMD == 2
    if (ts_x86_level() >= 1) { ts_axpy_f64_avx(d, x, alpha); return; }
    ts_axpy_f64_sse(d, x, alpha); return;
#elif TS_SIMD == 1
    ts_axpy_f64_neon(d, x, alpha); return;
#else
    ts_axpy_f64_scalar(d, x, alpha); return;
#endif
}

static float ts_sum_f32(const sl_f32 a) {
#if TS_SIMD == 2
    return ts_sum_f32_sse(a);
#elif TS_SIMD == 1
    return ts_sum_f32_neon(a);
#else
    return ts_sum_f32_scalar(a);
#endif
}
static double ts_sum_f64(const sl_f64 a) {
#if TS_SIMD == 2
    return ts_sum_f64_sse(a);
#elif TS_SIMD == 1
    return ts_sum_f64_neon(a);
#else
    return ts_sum_f64_scalar(a);
#endif
}
static float ts_max_f32(const sl_f32 a) {
#if TS_SIMD == 2
    return ts_max_f32_sse(a);
#elif TS_SIMD == 1
    return ts_max_f32_neon(a);
#else
    return ts_max_f32_scalar(a);
#endif
}
static float ts_min_f32(const sl_f32 a) {
#if TS_SIMD == 2
    return ts_min_f32_sse(a);
#elif TS_SIMD == 1
    return ts_min_f32_neon(a);
#else
    return ts_min_f32_scalar(a);
#endif
}
static double ts_max_f64(const sl_f64 a) {
#if TS_SIMD == 2
    return ts_max_f64_sse(a);
#elif TS_SIMD == 1
    return ts_max_f64_neon(a);
#else
    return ts_max_f64_scalar(a);
#endif
}
static double ts_min_f64(const sl_f64 a) {
#if TS_SIMD == 2
    return ts_min_f64_sse(a);
#elif TS_SIMD == 1
    return ts_min_f64_neon(a);
#else
    return ts_min_f64_scalar(a);
#endif
}
static float ts_dot_f32(const sl_f32 a, const sl_f32 b) {
#if TS_SIMD == 2
    return ts_dot_f32_sse(a, b);
#elif TS_SIMD == 1
    return ts_dot_f32_neon(a, b);
#else
    return ts_dot_f32_scalar(a, b);
#endif
}
static double ts_dot_f64(const sl_f64 a, const sl_f64 b) {
#if TS_SIMD == 2
    return ts_dot_f64_sse(a, b);
#elif TS_SIMD == 1
    return ts_dot_f64_neon(a, b);
#else
    return ts_dot_f64_scalar(a, b);
#endif
}

static void ts_matmul_transb_f32(sl_f32 d, const sl_f32 a, const sl_f32 b,
                                 int64_t m, int64_t k, int64_t n) {
#if TS_SIMD == 2
    ts_matmul_transb_f32_sse(d, a, b, m, k, n);
#elif TS_SIMD == 1
    ts_matmul_transb_f32_neon(d, a, b, m, k, n);
#else
    ts_matmul_transb_f32_scalar(d, a, b, m, k, n);
#endif
}
static void ts_matmul_transb_f64(sl_f64 d, const sl_f64 a, const sl_f64 b,
                                 int64_t m, int64_t k, int64_t n) {
#if TS_SIMD == 2
    ts_matmul_transb_f64_sse(d, a, b, m, k, n);
#elif TS_SIMD == 1
    ts_matmul_transb_f64_neon(d, a, b, m, k, n);
#else
    ts_matmul_transb_f64_scalar(d, a, b, m, k, n);
#endif
}
static void ts_matmul_flat_f32(sl_f32 d, const sl_f32 a, const sl_f32 b,
                               int64_t m, int64_t k, int64_t n) {
#if TS_SIMD == 2
    if (ts_x86_level() >= 1) { ts_matmul_flat_f32_avx(d, a, b, m, k, n); return; }
    ts_matmul_flat_f32_sse(d, a, b, m, k, n);
#elif TS_SIMD == 1
    ts_matmul_flat_f32_neon(d, a, b, m, k, n);
#else
    ts_matmul_flat_f32_scalar(d, a, b, m, k, n);
#endif
}
static void ts_matmul_flat_f64(sl_f64 d, const sl_f64 a, const sl_f64 b,
                               int64_t m, int64_t k, int64_t n) {
#if TS_SIMD == 2
    if (ts_x86_level() >= 1) { ts_matmul_flat_f64_avx(d, a, b, m, k, n); return; }
    ts_matmul_flat_f64_sse(d, a, b, m, k, n);
#elif TS_SIMD == 1
    ts_matmul_flat_f64_neon(d, a, b, m, k, n);
#else
    ts_matmul_flat_f64_scalar(d, a, b, m, k, n);
#endif
}

/* For a host that wants to know which path a build got. */
static int ts_simd_level(void) {
#if TS_SIMD == 2
    return 1 + ts_x86_level();
#elif TS_SIMD == 1
    return 1;
#else
    return 0;
#endif
}

#endif /* GOOSE_TENSOR_SIMD_H */
