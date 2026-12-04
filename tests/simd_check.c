/* Standalone numerics check for tensor/include/simd.h.
 *
 * Build: clang -O2 -DTS_STANDALONE -I ../tensor/include simd_check.c -o simd_check
 *
 * Every vector kernel is compared with a scalar loop that has the same
 * summation tree, bit for bit (memcmp on the float), over lengths 0..17 plus
 * 64, 255, 1000 and a set that contains NaN, both zeros, both infinities and
 * denormals. The point is that "vectorised" never means "close enough".
 */
#define TS_STANDALONE 1
#include "simd.h"

#include <stdio.h>
#include <stdlib.h>
#include <string.h>

static int failures = 0;

static void fail(const char *what, int64_t i, float got, float want) {
    printf("FAIL %s at %lld: got %.9g want %.9g\n", what, (long long)i, got, want);
    failures++;
}

static int same_f32(float a, float b) { return memcmp(&a, &b, sizeof a) == 0; }
static int same_f64(double a, double b) { return memcmp(&a, &b, sizeof a) == 0; }

/* --- scalar references, same trees as kernels.goose ---------------------- */

static float ref_sum_f32(const float *a, int64_t n) {
    int64_t i = 0;
    float s0 = 0, s1 = 0, s2 = 0, s3 = 0;
    for (; i + 3 < n; i += 4) { s0 += a[i]; s1 += a[i+1]; s2 += a[i+2]; s3 += a[i+3]; }
    for (; i < n; i++) s0 += a[i];
    return (s0 + s1) + (s2 + s3);
}
static float ref_max_f32(const float *a, int64_t n) {
    int64_t i = 0;
    float m0 = a[0], m1 = a[0], m2 = a[0], m3 = a[0];
    for (; i + 3 < n; i += 4) {
        float x0 = a[i], x1 = a[i+1], x2 = a[i+2], x3 = a[i+3];
        if (x0 > m0) m0 = x0;
        if (x1 > m1) m1 = x1;
        if (x2 > m2) m2 = x2;
        if (x3 > m3) m3 = x3;
    }
    for (; i < n; i++) if (a[i] > m0) m0 = a[i];
    if (m1 > m0) m0 = m1;
    if (m2 > m0) m0 = m2;
    if (m3 > m0) m0 = m3;
    return m0;
}
static float ref_min_f32(const float *a, int64_t n) {
    int64_t i = 0;
    float m0 = a[0], m1 = a[0], m2 = a[0], m3 = a[0];
    for (; i + 3 < n; i += 4) {
        float x0 = a[i], x1 = a[i+1], x2 = a[i+2], x3 = a[i+3];
        if (x0 < m0) m0 = x0;
        if (x1 < m1) m1 = x1;
        if (x2 < m2) m2 = x2;
        if (x3 < m3) m3 = x3;
    }
    for (; i < n; i++) if (a[i] < m0) m0 = a[i];
    if (m1 < m0) m0 = m1;
    if (m2 < m0) m0 = m2;
    if (m3 < m0) m0 = m3;
    return m0;
}
static float ref_dot_f32(const float *a, const float *b, int64_t n) {
    int64_t i = 0;
    float s0 = 0, s1 = 0, s2 = 0, s3 = 0;
    for (; i + 3 < n; i += 4) {
        float p0 = a[i] * b[i], p1 = a[i+1] * b[i+1];
        float p2 = a[i+2] * b[i+2], p3 = a[i+3] * b[i+3];
        s0 += p0; s1 += p1; s2 += p2; s3 += p3;
    }
    for (; i < n; i++) { float p = a[i] * b[i]; s0 += p; }
    return (s0 + s1) + (s2 + s3);
}
static double ref_sum_f64(const double *a, int64_t n) {
    int64_t i = 0;
    double s0 = 0, s1 = 0;
    for (; i + 1 < n; i += 2) { s0 += a[i]; s1 += a[i+1]; }
    for (; i < n; i++) s0 += a[i];
    return s0 + s1;
}
static double ref_dot_f64(const double *a, const double *b, int64_t n) {
    int64_t i = 0;
    double s0 = 0, s1 = 0;
    for (; i + 1 < n; i += 2) {
        double p0 = a[i] * b[i], p1 = a[i+1] * b[i+1];
        s0 += p0; s1 += p1;
    }
    for (; i < n; i++) { double p = a[i] * b[i]; s0 += p; }
    return s0 + s1;
}

/* --- data ---------------------------------------------------------------- */

static float f32_at(int64_t i) {
    switch (i % 11) {
        case 0: return 0.0f;
        case 1: return -0.0f;
        case 2: return 1.0f;
        case 3: return -2.5f;
        case 4: return 1e-30f;
        case 5: return 3.4e38f;
        case 6: return 0.1f;
        case 7: return -7.75f;
        case 8: return 12345.5f;
        case 9: return -1e-38f;
        default: return (float)(i % 97) * 0.5f - 24.0f;
    }
}
static double f64_at(int64_t i) {
    switch (i % 7) {
        case 0: return 0.0;
        case 1: return -0.0;
        case 2: return 1.0 / 3.0;
        case 3: return -2.5;
        case 4: return 1e-300;
        case 5: return 1e300;
        default: return (double)(i % 89) * 0.25 - 11.0;
    }
}

static void put_specials_f32(float *p, int64_t n) {
    if (n > 0) p[0] = 0.0f / 0.0f;              /* NaN */
    if (n > 1) p[1] = 1.0f / 0.0f;              /* +inf */
    if (n > 2) p[2] = -1.0f / 0.0f;             /* -inf */
    if (n > 3) p[3] = -0.0f;
    if (n > 4) p[4] = 1e-42f;                   /* denormal */
}

/* --- elementwise --------------------------------------------------------- */

static void check_elementwise(int64_t n) {
    float *a = malloc(sizeof(float) * (size_t)n);
    float *b = malloc(sizeof(float) * (size_t)n);
    float *got = malloc(sizeof(float) * (size_t)n);
    float *want = malloc(sizeof(float) * (size_t)n);
    double *da = malloc(sizeof(double) * (size_t)n);
    double *db = malloc(sizeof(double) * (size_t)n);
    double *dgot = malloc(sizeof(double) * (size_t)n);
    double *dwant = malloc(sizeof(double) * (size_t)n);

    for (int64_t i = 0; i < n; i++) {
        a[i] = f32_at(i); b[i] = f32_at(i + 3);
        da[i] = f64_at(i); db[i] = f64_at(i + 3);
    }
    if (n >= 8) put_specials_f32(a, n);

    sl_f32 sa = { a, n }, sb = { b, n }, sg = { got, n };
    sl_f64 sda = { da, n }, sdb = { db, n }, sdg = { dgot, n };

#define BIN(NAME, OP)                                                         \
    memset(got, 0xCD, sizeof(float) * (size_t)n);                             \
    for (int64_t i = 0; i < n; i++) want[i] = a[i] OP b[i];                   \
    ts_##NAME##_f32(sg, sa, sb);                                              \
    for (int64_t i = 0; i < n; i++) if (!same_f32(got[i], want[i])) fail(#NAME " f32", i, got[i], want[i]); \
    memset(dgot, 0xCD, sizeof(double) * (size_t)n);                           \
    for (int64_t i = 0; i < n; i++) dwant[i] = da[i] OP db[i];                \
    ts_##NAME##_f64(sdg, sda, sdb);                                           \
    for (int64_t i = 0; i < n; i++) if (!same_f64(dgot[i], dwant[i])) fail(#NAME " f64", i, (float)dgot[i], (float)dwant[i]);

    BIN(add, +)
    BIN(sub, -)
    BIN(mul, *)
    BIN(div, /)
#undef BIN

#define BIN_F(NAME, EXPR)                                                     \
    for (int64_t i = 0; i < n; i++) { float x = a[i], y = b[i]; want[i] = EXPR; } \
    ts_##NAME##_f32(sg, sa, sb);                                              \
    for (int64_t i = 0; i < n; i++) if (!same_f32(got[i], want[i])) fail(#NAME " f32", i, got[i], want[i]);
    BIN_F(maximum, x > y ? x : y)
    BIN_F(minimum, x < y ? x : y)
#undef BIN_F

#define UNARY_F(NAME, EXPR)                                                   \
    for (int64_t i = 0; i < n; i++) { float x = a[i]; want[i] = EXPR; }       \
    ts_##NAME##_f32(sg, sa);                                                  \
    for (int64_t i = 0; i < n; i++) if (!same_f32(got[i], want[i])) fail(#NAME " f32", i, got[i], want[i]);
#define UNARY_D(NAME, EXPR)                                                   \
    for (int64_t i = 0; i < n; i++) { double x = da[i]; dwant[i] = EXPR; }    \
    ts_##NAME##_f64(sdg, sda);                                                \
    for (int64_t i = 0; i < n; i++) if (!same_f64(dgot[i], dwant[i])) fail(#NAME " f64", i, (float)dgot[i], (float)dwant[i]);
    UNARY_F(neg, -x)
    UNARY_D(neg, -x)
    UNARY_F(abs, fabsf(x))
    UNARY_D(abs, fabs(x))
#undef UNARY_F
#undef UNARY_D

    float v = -3.25f;
    ts_fill_f32(sg, v);
    for (int64_t i = 0; i < n; i++) if (!same_f32(got[i], v)) fail("fill f32", i, got[i], v);
    ts_copy_f32(sg, sa);
    for (int64_t i = 0; i < n; i++) if (!same_f32(got[i], a[i])) fail("copy f32", i, got[i], a[i]);

#define SCALAR(NAME, OP)                                                      \
    for (int64_t i = 0; i < n; i++) want[i] = a[i] OP 1.5f;                   \
    ts_##NAME##_f32(sg, sa, 1.5f);                                            \
    for (int64_t i = 0; i < n; i++) if (!same_f32(got[i], want[i])) fail(#NAME " f32", i, got[i], want[i]);
    SCALAR(add_scalar, +)
    SCALAR(sub_scalar, -)
    SCALAR(mul_scalar, *)
    SCALAR(div_scalar, /)
#undef SCALAR

    for (int64_t i = 0; i < n; i++) { float x = a[i]; want[i] = x > 1.5f ? x : 1.5f; }
    ts_max_scalar_f32(sg, sa, 1.5f);
    for (int64_t i = 0; i < n; i++) if (!same_f32(got[i], want[i])) fail("max_scalar f32", i, got[i], want[i]);
    for (int64_t i = 0; i < n; i++) { float x = a[i]; want[i] = x < 1.5f ? x : 1.5f; }
    ts_min_scalar_f32(sg, sa, 1.5f);
    for (int64_t i = 0; i < n; i++) if (!same_f32(got[i], want[i])) fail("min_scalar f32", i, got[i], want[i]);

    for (int64_t i = 0; i < n; i++) {
        float x = a[i];
        want[i] = x < -1.0f ? -1.0f : (x > 1.0f ? 1.0f : x);
    }
    ts_clamp_f32(sg, sa, -1.0f, 1.0f);
    for (int64_t i = 0; i < n; i++) if (!same_f32(got[i], want[i])) fail("clamp f32", i, got[i], want[i]);

    for (int64_t i = 0; i < n; i++) { float p = b[i] * 0.75f; want[i] = a[i] + p; }
    memcpy(got, a, sizeof(float) * (size_t)n);
    ts_axpy_f32(sg, sb, 0.75f);
    for (int64_t i = 0; i < n; i++) if (!same_f32(got[i], want[i])) fail("axpy f32", i, got[i], want[i]);

    free(a); free(b); free(got); free(want);
    free(da); free(db); free(dgot); free(dwant);
}

/* --- reductions ---------------------------------------------------------- */

static void check_reductions(int64_t n) {
    float *a = malloc(sizeof(float) * (size_t)n);
    float *b = malloc(sizeof(float) * (size_t)n);
    double *da = malloc(sizeof(double) * (size_t)n);
    double *db = malloc(sizeof(double) * (size_t)n);
    for (int64_t i = 0; i < n; i++) { a[i] = f32_at(i); b[i] = f32_at(i + 5); da[i] = f64_at(i); db[i] = f64_at(i + 5); }

    sl_f32 sa = { a, n }, sb = { b, n };
    sl_f64 sda = { da, n }, sdb = { db, n };

    float s = ts_sum_f32(sa);
    float rs = ref_sum_f32(a, n);
    if (!same_f32(s, rs)) fail("sum f32", n, s, rs);

    float mx = ts_max_f32(sa);
    float rmx = ref_max_f32(a, n);
    if (!same_f32(mx, rmx)) fail("max f32", n, mx, rmx);

    float mn = ts_min_f32(sa);
    float rmn = ref_min_f32(a, n);
    if (!same_f32(mn, rmn)) fail("min f32", n, mn, rmn);

    float d = ts_dot_f32(sa, sb);
    float rd = ref_dot_f32(a, b, n);
    if (!same_f32(d, rd)) fail("dot f32", n, d, rd);

    double ds = ts_sum_f64(sda);
    double rds = ref_sum_f64(da, n);
    if (!same_f64(ds, rds)) fail("sum f64", n, (float)ds, (float)rds);

    double dd = ts_dot_f64(sda, sdb);
    double rdd = ref_dot_f64(da, db, n);
    if (!same_f64(dd, rdd)) fail("dot f64", n, (float)dd, (float)rdd);

    free(a); free(b); free(da); free(db);
}

/* --- matmul -------------------------------------------------------------- */

static void check_matmul(int64_t m, int64_t k, int64_t n) {
    float *a = malloc(sizeof(float) * (size_t)(m * k));
    float *b = malloc(sizeof(float) * (size_t)(k * n));
    float *bt = malloc(sizeof(float) * (size_t)(n * k));
    float *d = malloc(sizeof(float) * (size_t)(m * n));
    float *want = malloc(sizeof(float) * (size_t)(m * n));
    for (int64_t i = 0; i < m * k; i++) a[i] = f32_at(i);
    for (int64_t i = 0; i < k * n; i++) b[i] = f32_at(i + 2);
    for (int64_t j = 0; j < n; j++)
        for (int64_t p = 0; p < k; p++) bt[j * k + p] = b[p * n + j];

    sl_f32 sa = { a, m * k }, sb = { b, k * n }, sd = { d, m * n };

    ts_matmul_flat_f32(sd, sa, sb, m, k, n);
    for (int64_t i = 0; i < m; i++)
        for (int64_t j = 0; j < n; j++) {
            float s = 0.0f;
            for (int64_t p = 0; p < k; p++) { float q = a[i * k + p] * b[p * n + j]; s += q; }
            want[i * n + j] = s;
        }
    for (int64_t i = 0; i < m * n; i++)
        if (!same_f32(d[i], want[i])) fail("matmul_flat", i, d[i], want[i]);

    /* transb is not the flat product with a different layout: each output is
     * the four-stream dot product, so it is checked against that tree. */
    float *want2 = malloc(sizeof(float) * (size_t)(m * n));
    memset(d, 0, sizeof(float) * (size_t)(m * n));
    sl_f32 sbt = { bt, n * k };
    ts_matmul_transb_f32(sd, sa, sbt, m, k, n);
    for (int64_t i = 0; i < m; i++)
        for (int64_t j = 0; j < n; j++)
            want2[i * n + j] = ref_dot_f32(a + i * k, bt + j * k, k);
    for (int64_t i = 0; i < m * n; i++)
        if (!same_f32(d[i], want2[i])) fail("matmul_transb", i, d[i], want2[i]);
    free(want2);

    free(a); free(b); free(bt); free(d); free(want);
}

int main(void) {
    printf("ts_simd_level = %d\n", ts_simd_level());

    int64_t lens[32];
    int c = 0;
    for (int64_t i = 0; i <= 17; i++) lens[c++] = i;
    lens[c++] = 31; lens[c++] = 64; lens[c++] = 65;
    lens[c++] = 255; lens[c++] = 256; lens[c++] = 1000;
    lens[c++] = 1001;

    for (int i = 0; i < c; i++) check_elementwise(lens[i]);
    printf("elementwise: %s\n", failures ? "FAIL" : "ok");

    int before = failures;
    for (int i = 0; i < c; i++) if (lens[i] > 0) check_reductions(lens[i]);
    printf("reductions:  %s\n", failures > before ? "FAIL" : "ok");

    before = failures;
    int64_t shapes[][3] = { {1,1,1}, {1,7,1}, {3,5,7}, {4,4,4}, {5,17,9}, {8,33,13} };
    for (int i = 0; i < 6; i++) check_matmul(shapes[i][0], shapes[i][1], shapes[i][2]);
    printf("matmul:      %s\n", failures > before ? "FAIL" : "ok");

    if (failures) { printf("%d failures\n", failures); return 1; }
    printf("all bit-identical\n");
    return 0;
}
