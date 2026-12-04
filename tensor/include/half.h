/* tensor/include/half.h -- the half <-> float conversion, in the C compiler.
 *
 * Goose has no f16 and no way to reinterpret bits (`as` is a numeric
 * conversion), so a half stored in a u16 cannot be read as a float without
 * either a table of powers of two in Goose or one instruction here. This header
 * is that instruction: `_Float16` converts with a single `fcvt` on ARM64 and a
 * single `vcvtph2ps` on x86-64 with F16C, and clang inlines these into the Goose
 * function that calls them.
 *
 * `goose run` compiles the program in process with TinyCC, which has no
 * `_Float16`. It does not reject the token either -- it quietly treats the union
 * member as something else and returns the bit pattern unchanged, so a program
 * built that way computes wrong numbers without saying so. Rather than let that
 * happen, TinyCC gets `ts_*_soft`: the same conversion written out in integer
 * arithmetic, correct but about 5x slower. A benchmark or a release build should
 * use `goose build`, which picks clang or gcc.
 *
 * The software path is not dead code, so it is not untested: define
 * `TS_FORCE_SOFT` and it is used even under clang, which is how `xval` checks it
 * against numpy over all 65536 half patterns.
 *
 * half.goose has the same two conversions written in Goose, kept as the
 * reference that both of these are checked against.
 */

#ifndef GOOSE_TENSOR_HALF_H
#define GOOSE_TENSOR_HALF_H

#include <stdint.h>
#include <string.h>

/* clang does not define __SIZEOF_FLOAT16__; it defines the __FLT16_* limits when
 * it has the type. Testing the wrong one silently selected the software path on
 * every build, which is correct but 5x slower -- a reminder that a feature
 * branch chosen by a preprocessor condition is only tested when the condition is
 * right. */
#if defined(__TINYC__) || defined(TS_FORCE_SOFT) || !defined(__FLT16_MANT_DIG__)
#define TS_HALF_SOFT 1
#else
#define TS_HALF_SOFT 0
#endif

#if TS_HALF_SOFT

/* A half is (sign, 5-bit exponent, 10-bit mantissa); an f32 is the same with an
 * 8-bit exponent and a 23-bit mantissa, so for a normal value the bits move by
 * a fixed shift and one exponent rebias. */
static inline float ts_h2f_soft(uint16_t h) {
    uint32_t sign = (uint32_t)(h & 0x8000u) << 16;
    uint32_t e = (uint32_t)(h >> 10) & 0x1Fu;
    uint32_t m = (uint32_t)h & 0x3FFu;
    uint32_t bits;
    float out;

    if (e == 0) {
        if (m == 0) {
            bits = sign;                       /* +0 / -0 */
        } else {
            float v = (float)m * 5.9604644775390625e-8f;   /* m * 2^-24, exact */
            return sign ? -v : v;
        }
    } else if (e == 31) {
        bits = sign | 0x7F800000u | (m << 13);           /* inf, or a NaN */
    } else {
        bits = sign | ((e + 112u) << 23) | (m << 13);    /* 127 - 15 = 112 */
    }
    memcpy(&out, &bits, sizeof out);
    return out;
}

/* Nearest, ties to even, which is what `_Float16` does. A truncating version
 * looks plausible until it is compared bit for bit; that is exactly what
 * xval/half.py does. */
static inline uint16_t ts_f2h_soft(float x) {
    uint32_t f;
    uint32_t sign, abs, m;
    int32_t e;

    memcpy(&f, &x, sizeof f);
    sign = (f >> 16) & 0x8000u;
    abs = f & 0x7FFFFFFFu;

    if (abs >= 0x7F800000u) {                    /* infinity or NaN */
        if (abs == 0x7F800000u) { return (uint16_t)(sign | 0x7C00u); }
        return (uint16_t)(sign | 0x7C00u | 0x200u | ((abs >> 13) & 0x3FFu));
    }
    if (abs == 0) { return (uint16_t)sign; }     /* keeps -0.0 */

    e = (int32_t)(abs >> 23) - 127;
    m = abs & 0x7FFFFFu;

    if (e >= -14) {
        uint32_t keep, rest;
        int32_t he;
        if (e > 15) { return (uint16_t)(sign | 0x7C00u); }   /* overflows a half */
        he = e + 15;
        keep = m >> 13;
        rest = m & 0x1FFFu;
        if (rest > 0x1000u || (rest == 0x1000u && (keep & 1u))) {
            keep += 1u;
            if (keep == 0x400u) {                    /* mantissa carried out */
                keep = 0;
                he += 1;
            }
        }
        if (he >= 31) { return (uint16_t)(sign | 0x7C00u); }
        return (uint16_t)(sign | ((uint32_t)he << 10) | keep);
    }

    {
        /* Subnormal: the value is full * 2^(e - 23) and a half subnormal is
         * m16 * 2^-24, so m16 = full * 2^(e + 1) -- a right shift of -(e+1). */
        uint32_t full = m | 0x800000u;
        int32_t shift = -(e + 1);
        uint32_t keep, rest, half;
        if (shift >= 32) { return (uint16_t)sign; }
        keep = full >> shift;
        rest = full & (((uint32_t)1 << shift) - 1u);
        half = (uint32_t)1 << (shift - 1);
        if (rest > half || (rest == half && (keep & 1u))) { keep += 1u; }
        return (uint16_t)(sign | keep);              /* may round up to normal */
    }
}

static inline float ts_h2f(uint16_t h) { return ts_h2f_soft(h); }
static inline uint16_t ts_f2h(float x) { return ts_f2h_soft(x); }

#else

static inline float ts_h2f(uint16_t h) {
    union { uint16_t u; _Float16 h; } c;
    c.u = h;
    return (float)c.h;
}

static inline uint16_t ts_f2h(float x) {
    union { uint16_t u; _Float16 h; } c;
    c.h = (_Float16)x;
    return c.u;
}

#endif /* TS_HALF_SOFT */

#endif /* GOOSE_TENSOR_HALF_H */

/* --- bulk conversions -------------------------------------------------------
 *
 * The per-element conversion above is inlined into the Goose loop that calls it,
 * and clang does not vectorise that loop: it sees a `_Float16` conversion
 * through a union and gives up. The result measured 10 GB/s against numpy's 124,
 * and a f16 matmul that decodes each weight inside the inner loop came out 5x
 * slower than the same product in f32 -- which cancels exactly the point of
 * storing f16.
 *
 * These take the whole slice, so the loop is here, where the conversion is a
 * plain array access and the vectoriser can widen it.
 * ------------------------------------------------------------------------- */

__attribute__((unused)) static void ts_h2f_bulk(sl_f32 dst, sl_u16 src) {
    int64_t n = dst.len < src.len ? dst.len : src.len;
    float *d = dst.data;
    const uint16_t *s = (const uint16_t *)src.data;
    for (int64_t i = 0; i < n; i++) { d[i] = ts_h2f(s[i]); }
}

__attribute__((unused)) static void ts_f2h_bulk(sl_u16 dst, sl_f32 src) {
    int64_t n = dst.len < src.len ? dst.len : src.len;
    uint16_t *d = (uint16_t *)dst.data;
    const float *s = src.data;
    for (int64_t i = 0; i < n; i++) { d[i] = ts_f2h(s[i]); }
}

/* f32 activations times f16 weights, accumulated in f32. Four accumulators and
 * a fixed tree, matching half_dot_mixed_k in Goose so the two agree bit for
 * bit and a caller can swap them. */
__attribute__((unused)) static float ts_half_dot_mixed(sl_f32 a, sl_u16 b) {
    int64_t n = a.len < b.len ? a.len : b.len;
    const float *ap = a.data;
    const uint16_t *bp = (const uint16_t *)b.data;
    float s0 = 0.0f, s1 = 0.0f, s2 = 0.0f, s3 = 0.0f;
    int64_t i = 0;
    for (; i + 3 < n; i += 4) {
        s0 += ap[i] * ts_h2f(bp[i]);
        s1 += ap[i + 1] * ts_h2f(bp[i + 1]);
        s2 += ap[i + 2] * ts_h2f(bp[i + 2]);
        s3 += ap[i + 3] * ts_h2f(bp[i + 3]);
    }
    for (; i < n; i++) { s0 += ap[i] * ts_h2f(bp[i]); }
    return (s0 + s1) + (s2 + s3);
}
