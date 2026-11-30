/*
 * Copyright (C) 2026 Bernhard M. Wiedemann
 *
 * This program is free software; you can redistribute it and/or modify
 * it under the terms of the GNU General Public License as published by
 * the Free Software Foundation; either version 2 of the License, or
 * (at your option) any later version.
 *
 * This program is distributed in the hope that it will be useful,
 * but WITHOUT ANY WARRANTY; without even the implied warranty of
 * MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE.  See the
 * GNU General Public License for more details.
 *
 * You should have received a copy of the GNU General Public License along
 * with this program; if not, see <https://www.gnu.org/licenses/>.
 */
/*
 * mandel_core.h - iteration kernels and UColor palette shared by
 * mandel (batch renderer) and mandel_sdl (interactive viewer).
 *
 * All row kernels compute n samples k = 0..n-1 of one row:
 *     Re c = x1 + (u0+k)*d,  Im c = y,   out[k] = escape count, or INSIDE
 */
#ifndef MANDEL_CORE_H
#define MANDEL_CORE_H
#include <errno.h>
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#ifdef __AVX512F__
#include <immintrin.h>
#endif

#define INSIDE 0xFFFFu
typedef uint16_t itype;

/* ------------------------------------------------------------------ */
/* iteration kernels                                                   */

static int use_cardioid = 1;

static inline int in_main_bulbs(double x, double y)
{
    double xq = x - 0.25, y2 = y * y, q = xq * xq + y2;
    if (q * (q + xq) <= 0.25 * y2) return 1;
    double xp = x + 1.0;
    return xp * xp + y2 <= 0.0625;
}

static void row_scalar_d(double x1, double d, long u0, int n, double y, int maxit, itype *out)
{
    for (int i = 0; i < n; i++) {
        double cx = x1 + (double)(u0 + i) * d, cy = y;
        if (use_cardioid && in_main_bulbs(cx, cy)) { out[i] = INSIDE; continue; }
        double zx = cx, zy = cy;
        int k;
        out[i] = INSIDE;
        for (k = 0; k < maxit; k++) {
            double sx = zx * zx, sy = zy * zy;
            if (sx + sy > 4.0) { out[i] = (itype)k; break; }
            zy = 2 * zx * zy + cy;
            zx = sx - sy + cx;
        }
    }
}

static void row_scalar_f(double x1, double d, long u0, int n, double y, int maxit, itype *out)
{
    for (int i = 0; i < n; i++) {
        double cxd = x1 + (double)(u0 + i) * d;
        if (use_cardioid && in_main_bulbs(cxd, y)) { out[i] = INSIDE; continue; }
        float cx = (float)cxd, cy = (float)y, zx = cx, zy = cy;
        out[i] = INSIDE;
        for (int k = 0; k < maxit; k++) {
            float sx = zx * zx, sy = zy * zy;
            if (sx + sy > 4.0f) { out[i] = (itype)k; break; }
            zy = 2 * zx * zy + cy;
            zx = sx - sy + cx;
        }
    }
}

/* 80-bit x87 extended precision.  The 2007 build (gcc -O3 -march=i686) used
   the x87 FPU and kept zx, zy, sqrx, sqry in 80-bit registers, while c arrived
   as a double function argument.  This reproduces those iteration counts much
   better than IEEE double (matters for deep zooms with many iterations). */
static void row_scalar_ld(double x1, double d, long u0, int n, double y, int maxit, itype *out)
{
    for (int i = 0; i < n; i++) {
        double cxd = x1 + (double)(u0 + i) * d;
        if (use_cardioid && in_main_bulbs(cxd, y)) { out[i] = INSIDE; continue; }
        long double cx = cxd, cy = y, zx = cx, zy = cy;
        out[i] = INSIDE;
        for (int k = 0; k < maxit; k++) {
            long double sx = zx * zx, sy = zy * zy;
            if (sx + sy > 4.0L) { out[i] = (itype)k; break; }
            zy = 2 * zx * zy + cy;
            zx = sx - sy + cx;
        }
    }
}

#ifdef __AVX512F__
/* vector version of in_main_bulbs(): lanes inside the main cardioid or the
   period-2 bulb (they never escape) */
static inline __mmask8 avx512_in_main_bulbs(__m512d cx, double y)
{
    const __m512d y2 = _mm512_set1_pd(y * y), y2q = _mm512_set1_pd(0.25 * y * y);
    __m512d xq = _mm512_sub_pd(cx, _mm512_set1_pd(0.25));
    __m512d q = _mm512_add_pd(_mm512_mul_pd(xq, xq), y2);
    __mmask8 card = _mm512_cmp_pd_mask(_mm512_mul_pd(q, _mm512_add_pd(q, xq)), y2q, _CMP_LE_OQ);
    __m512d xp = _mm512_add_pd(cx, _mm512_set1_pd(1.0));
    __mmask8 bulb = _mm512_cmp_pd_mask(_mm512_add_pd(_mm512_mul_pd(xp, xp), y2), _mm512_set1_pd(0.0625), _CMP_LE_OQ);
    return card | bulb;
}

/* 4 independent vectors of 8 doubles in flight to hide mul/add latency */
#define UD 4
static void row_avx512_d(double x1, double d, long u0, int n, double y, int maxit, itype *out)
{
    const __m512d four = _mm512_set1_pd(4.0), vd = _mm512_set1_pd(d), vx1 = _mm512_set1_pd(x1);
    const __m512d cy = _mm512_set1_pd(y), lane = _mm512_set_pd(7, 6, 5, 4, 3, 2, 1, 0);
    int i = 0;
    for (; i + 8 * UD <= n; i += 8 * UD) {
        __m512d cx[UD], zx[UD], zy[UD];
        __m256i res[UD];
        __mmask8 act[UD];
        for (int j = 0; j < UD; j++) {
            __m512d idx = _mm512_add_pd(_mm512_set1_pd((double)(u0 + i + 8 * j)), lane);
            cx[j] = _mm512_add_pd(vx1, _mm512_mul_pd(idx, vd));
            zx[j] = cx[j];
            zy[j] = cy;
            res[j] = _mm256_set1_epi32(INSIDE);
            act[j] = 0xFF;
            if (use_cardioid) act[j] = (__mmask8)~avx512_in_main_bulbs(cx[j], y);
        }
        for (int k = 0; k < maxit; k++) {
            int any = 0;
            for (int j = 0; j < UD; j++) {
                __m512d sx = _mm512_mul_pd(zx[j], zx[j]);
                __m512d sy = _mm512_mul_pd(zy[j], zy[j]);
                __mmask8 esc = _mm512_mask_cmp_pd_mask(act[j], _mm512_add_pd(sx, sy), four, _CMP_GT_OQ);
                res[j] = _mm256_mask_mov_epi32(res[j], esc, _mm256_set1_epi32(k));
                act[j] &= (__mmask8)~esc;
                /* zy = (2*zx)*zy + cy ; zx = (sx - sy) + cx  (exactly as the Java code) */
                zy[j] = _mm512_mask_add_pd(zy[j], act[j], _mm512_mul_pd(_mm512_add_pd(zx[j], zx[j]), zy[j]), cy);
                zx[j] = _mm512_mask_add_pd(zx[j], act[j], _mm512_sub_pd(sx, sy), cx[j]);
                any |= act[j];
            }
            if (!any) break;
        }
        for (int j = 0; j < UD; j++)
            _mm_storeu_si128((__m128i *)(out + i + 8 * j), _mm256_cvtepi32_epi16(res[j]));
    }
    if (i < n) row_scalar_d(x1, d, u0 + i, n - i, y, maxit, out + i);
}

#define UF 4
static void row_avx512_f(double x1, double d, long u0, int n, double y, int maxit, itype *out)
{
    const __m512 four = _mm512_set1_ps(4.0f), cy = _mm512_set1_ps((float)y);
    const __m512d vd = _mm512_set1_pd(d), vx1 = _mm512_set1_pd(x1);
    const __m512d lane = _mm512_set_pd(7, 6, 5, 4, 3, 2, 1, 0);
    int i = 0;
    for (; i + 16 * UF <= n; i += 16 * UF) {
        __m512 cx[UF], zx[UF], zy[UF];
        __m512i res[UF];
        __mmask16 act[UF];
        for (int j = 0; j < UF; j++) {
            /* coordinates computed in double, then rounded to float */
            __m512d i0 = _mm512_add_pd(_mm512_set1_pd((double)(u0 + i + 16 * j)), lane);
            __m512d i1 = _mm512_add_pd(_mm512_set1_pd((double)(u0 + i + 16 * j + 8)), lane);
            __m256 lo = _mm512_cvtpd_ps(_mm512_add_pd(vx1, _mm512_mul_pd(i0, vd)));
            __m256 hi = _mm512_cvtpd_ps(_mm512_add_pd(vx1, _mm512_mul_pd(i1, vd)));
            cx[j] = _mm512_insertf32x8(_mm512_castps256_ps512(lo), hi, 1);
            zx[j] = cx[j];
            zy[j] = cy;
            res[j] = _mm512_set1_epi32(INSIDE);
            act[j] = 0xFFFF;
            if (use_cardioid) {
                __mmask16 m = 0;
                for (int l = 0; l < 16; l++)
                    if (in_main_bulbs(x1 + (double)(u0 + i + 16 * j + l) * d, y)) m |= (__mmask16)(1u << l);
                act[j] = (__mmask16)~m;
            }
        }
        for (int k = 0; k < maxit; k++) {
            int any = 0;
            for (int j = 0; j < UF; j++) {
                __m512 sx = _mm512_mul_ps(zx[j], zx[j]);
                __m512 sy = _mm512_mul_ps(zy[j], zy[j]);
                __mmask16 esc = _mm512_mask_cmp_ps_mask(act[j], _mm512_add_ps(sx, sy), four, _CMP_GT_OQ);
                res[j] = _mm512_mask_mov_epi32(res[j], esc, _mm512_set1_epi32(k));
                act[j] &= (__mmask16)~esc;
                zy[j] = _mm512_mask_add_ps(zy[j], act[j], _mm512_mul_ps(_mm512_add_ps(zx[j], zx[j]), zy[j]), cy);
                zx[j] = _mm512_mask_add_ps(zx[j], act[j], _mm512_sub_ps(sx, sy), cx[j]);
                any |= act[j];
            }
            if (!any) break;
        }
        for (int j = 0; j < UF; j++)
            _mm256_storeu_si256((__m256i *)(out + i + 16 * j), _mm512_cvtepi32_epi16(res[j]));
    }
    if (i < n) row_scalar_f(x1, d, u0 + i, n - i, y, maxit, out + i);
}
#endif

/* ------------------------------------------------------------------ */
/* palette (UColor.getColorInt)                                       */

/* hue is long so callers can pass hue0 + n*hstep without int overflow;
   dark and bright must be 0..255 (callers validate) */
static uint32_t ucolor(long hue, int dark, int bright)
{
    const int ff = 255, maxhue = 6 * ff;
    int rgb[3] = {0, 0, 0};
    hue = (hue % maxhue + maxhue) % maxhue;
    int h1 = hue / ff, h2 = hue % ff;
    switch (h1) {
    case 0: rgb[0] = ff; rgb[1] = h2; break;
    case 1: rgb[0] = ff - h2; rgb[1] = ff; break;
    case 2: rgb[1] = ff; rgb[2] = h2; break;
    case 3: rgb[1] = ff - h2; rgb[2] = ff; break;
    case 4: rgb[0] = h2; rgb[2] = ff; break;
    case 5: rgb[0] = ff; rgb[2] = ff - h2; break;
    }
    for (int i = 0; i < 3; i++) {
        rgb[i] = 255 + ((rgb[i] - 255) * bright) / 255;
        rgb[i] = (rgb[i] * dark) / 255;
    }
    return ((uint32_t)rgb[0] << 16) | ((uint32_t)rgb[1] << 8) | (uint32_t)rgb[2];
}

/* ------------------------------------------------------------------ */
/* small helpers shared by both programs                               */

static void *xmalloc(size_t n)
{
    void *p = malloc(n ? n : 1);
    if (!p) { fprintf(stderr, "out of memory (%zu bytes)\n", n); exit(1); }
    return p;
}

static void *xcalloc(size_t n, size_t m)
{
    void *p = calloc(n ? n : 1, m ? m : 1);
    if (!p) { fprintf(stderr, "out of memory (%zu x %zu bytes)\n", n, m); exit(1); }
    return p;
}

/* command-line numbers: the whole string must parse and be in range */
static long arg_long(const char *opt, const char *s, long lo, long hi)
{
    char *end;
    errno = 0;
    long v = strtol(s, &end, 10);
    if (errno || end == s || *end || v < lo || v > hi) {
        fprintf(stderr, "%s: expected an integer in %ld..%ld, got '%s'\n", opt, lo, hi, s);
        exit(1);
    }
    return v;
}

static double arg_double(const char *opt, const char *s)
{
    char *end;
    errno = 0;
    double v = strtod(s, &end);
    if (errno || end == s || *end || !isfinite(v)) {
        fprintf(stderr, "%s: expected a finite number, got '%s'\n", opt, s);
        exit(1);
    }
    return v;
}

typedef void (*rowfn_t)(double x1, double d, long u0, int n, double y, int maxit, itype *out);

enum { PREC_DOUBLE, PREC_FLOAT, PREC_X87 };

static inline rowfn_t pick_rowfn(int prec)
{
    if (prec == PREC_X87) return row_scalar_ld;
#ifdef __AVX512F__
    return prec == PREC_FLOAT ? row_avx512_f : row_avx512_d;
#else
    return prec == PREC_FLOAT ? row_scalar_f : row_scalar_d;
#endif
}

/* ------------------------------------------------------------------ */
/* distance-estimate kernels                                           */
/*
 * Same iteration (bit-identical escape counts), plus the derivative
 * dz/dc (dz' = 2 z dz + 1).  At escape the distance to the set is estimated
 * as  DE = |z| ln|z| / |dz|  and turned into a weight
 *     w = clamp(DE / (thr_px * pixel size), 0, 1) * 255
 * w = 255: the colour bands are resolved at this pixel size;  w -> 0: the
 * point is closer to the set than a pixel, where escape counts (and hence
 * hues) are effectively random from pixel to pixel.  Colouring with
 * palette * w (or blending toward white) turns that noise into stable
 * filaments.  Escaping at |z| > 2 makes DE crude (about +-25 %), which is fine
 * for this purpose and keeps the original bands.
 */
typedef void (*rowdefn_t)(double x1, double d, long u0, int n, double y, int maxit,
                          itype *out, uint8_t *w, double inv_thr);

static inline uint8_t de_weight(double t) /* t = DE / threshold; NaN -> 0 */
{
    if (!(t > 0)) return 0;
    if (t >= 1) return 255;
    return (uint8_t)(t * 255 + 0.5);
}

#define DEFINE_ROW_DE_SCALAR(NAME, T)                                                     \
static void NAME(double x1, double d, long u0, int n, double y, int maxit,                \
                 itype *out, uint8_t *w, double inv_thr)                                  \
{                                                                                         \
    for (int i = 0; i < n; i++) {                                                         \
        double cxd = x1 + (double)(u0 + i) * d;                                           \
        out[i] = INSIDE; w[i] = 0;                                                        \
        if (use_cardioid && in_main_bulbs(cxd, y)) continue;                              \
        T cx = cxd, cy = y, zx = cx, zy = cy, dx = 1, dy = 0;                             \
        for (int k = 0; k < maxit; k++) {                                                 \
            T sx = zx * zx, sy = zy * zy;                                                 \
            if (sx + sy > 4) {                                                            \
                long double r2 = sx + sy, d2 = (long double)dx * dx + (long double)dy * dy; \
                out[i] = (itype)k;                                                        \
                w[i] = de_weight((double)(0.5L * logl(r2) * sqrtl(r2 / d2)) * inv_thr);  \
                break;                                                                    \
            }                                                                             \
            T ndx = 2 * (zx * dx - zy * dy) + 1, ndy = 2 * (zx * dy + zy * dx);           \
            dx = ndx; dy = ndy;                                                           \
            zy = 2 * zx * zy + cy;                                                        \
            zx = sx - sy + cx;                                                            \
        }                                                                                 \
    }                                                                                     \
}
DEFINE_ROW_DE_SCALAR(row_de_scalar_d, double)
DEFINE_ROW_DE_SCALAR(row_de_scalar_ld, long double)

#ifdef __AVX512F__
static void row_de_avx512_d(double x1, double d, long u0, int n, double y, int maxit,
                            itype *out, uint8_t *w, double inv_thr)
{
    const __m512d four = _mm512_set1_pd(4.0), vd = _mm512_set1_pd(d), vx1 = _mm512_set1_pd(x1);
    const __m512d cy = _mm512_set1_pd(y), lane = _mm512_set_pd(7, 6, 5, 4, 3, 2, 1, 0);
    const __m512d one = _mm512_set1_pd(1.0), two = _mm512_set1_pd(2.0);
    int i = 0;
    for (; i + 8 * UD <= n; i += 8 * UD) {
        __m512d cx[UD], zx[UD], zy[UD], dx[UD], dy[UD], r2[UD], d2[UD];
        __m256i res[UD];
        __mmask8 act[UD];
        for (int j = 0; j < UD; j++) {
            __m512d idx = _mm512_add_pd(_mm512_set1_pd((double)(u0 + i + 8 * j)), lane);
            cx[j] = _mm512_add_pd(vx1, _mm512_mul_pd(idx, vd));
            zx[j] = cx[j];
            zy[j] = cy;
            dx[j] = one;
            dy[j] = _mm512_setzero_pd();
            r2[j] = d2[j] = one;
            res[j] = _mm256_set1_epi32(INSIDE);
            act[j] = 0xFF;
            if (use_cardioid) act[j] = (__mmask8)~avx512_in_main_bulbs(cx[j], y);
        }
        for (int k = 0; k < maxit; k++) {
            int any = 0;
            for (int j = 0; j < UD; j++) {
                __m512d sx = _mm512_mul_pd(zx[j], zx[j]);
                __m512d sy = _mm512_mul_pd(zy[j], zy[j]);
                __m512d s = _mm512_add_pd(sx, sy);
                __mmask8 esc = _mm512_mask_cmp_pd_mask(act[j], s, four, _CMP_GT_OQ);
                if (esc) {
                    res[j] = _mm256_mask_mov_epi32(res[j], esc, _mm256_set1_epi32(k));
                    r2[j] = _mm512_mask_mov_pd(r2[j], esc, s);
                    d2[j] = _mm512_mask_mov_pd(d2[j], esc,
                            _mm512_fmadd_pd(dx[j], dx[j], _mm512_mul_pd(dy[j], dy[j])));
                    act[j] &= (__mmask8)~esc;
                }
                /* derivative (not bit-critical, FMA is fine): dz = 2 z dz + 1 */
                __m512d t = _mm512_fmsub_pd(zx[j], dx[j], _mm512_mul_pd(zy[j], dy[j]));
                __m512d u = _mm512_fmadd_pd(zx[j], dy[j], _mm512_mul_pd(zy[j], dx[j]));
                dx[j] = _mm512_mask_mov_pd(dx[j], act[j], _mm512_fmadd_pd(two, t, one));
                dy[j] = _mm512_mask_mov_pd(dy[j], act[j], _mm512_mul_pd(two, u));
                /* z exactly as in row_avx512_d */
                zy[j] = _mm512_mask_add_pd(zy[j], act[j], _mm512_mul_pd(_mm512_add_pd(zx[j], zx[j]), zy[j]), cy);
                zx[j] = _mm512_mask_add_pd(zx[j], act[j], _mm512_sub_pd(sx, sy), cx[j]);
                any |= act[j];
            }
            if (!any) break;
        }
        for (int j = 0; j < UD; j++) {
            _mm_storeu_si128((__m128i *)(out + i + 8 * j), _mm256_cvtepi32_epi16(res[j]));
            double rr[8], dd[8];
            _mm512_storeu_pd(rr, r2[j]);
            _mm512_storeu_pd(dd, d2[j]);
            for (int l = 0; l < 8; l++) {
                int o = i + 8 * j + l;
                w[o] = out[o] == INSIDE ? 0 : de_weight(0.5 * log(rr[l]) * sqrt(rr[l] / dd[l]) * inv_thr);
            }
        }
    }
    if (i < n) row_de_scalar_d(x1, d, u0 + i, n - i, y, maxit, out + i, w + i, inv_thr);
}
#endif

/* distance-estimate kernel for a precision, or NULL (float: the derivative
   would overflow single precision after ~128 iterations) */
static inline rowdefn_t pick_rowdefn(int prec)
{
    if (prec == PREC_X87) return row_de_scalar_ld;
    if (prec == PREC_FLOAT) return NULL;
#ifdef __AVX512F__
    return row_de_avx512_d;
#else
    return row_de_scalar_d;
#endif
}

#endif
