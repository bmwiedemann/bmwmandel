/*
 * mandel_core.h - iteration kernels and UColor palette shared by
 * mandel (batch renderer) and mandel_sdl (interactive viewer).
 *
 * All row kernels compute n samples of one row:
 *     c = (x1 + (u0+i)*d) + i*y,   out[i] = escape count, or INSIDE
 */
#ifndef MANDEL_CORE_H
#define MANDEL_CORE_H
#include <stdint.h>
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
/* 4 independent vectors of 8 doubles in flight to hide mul/add latency */
#define UD 4
static void row_avx512_d(double x1, double d, long u0, int n, double y, int maxit, itype *out)
{
    const __m512d four = _mm512_set1_pd(4.0), vd = _mm512_set1_pd(d), vx1 = _mm512_set1_pd(x1);
    const __m512d cy = _mm512_set1_pd(y), lane = _mm512_set_pd(7, 6, 5, 4, 3, 2, 1, 0);
    const __m512d q4 = _mm512_set1_pd(0.25), y2q = _mm512_set1_pd(0.25 * y * y);
    const __m512d one = _mm512_set1_pd(1.0), c16 = _mm512_set1_pd(0.0625), y2 = _mm512_set1_pd(y * y);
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
            if (use_cardioid) {
                __m512d xq = _mm512_sub_pd(cx[j], q4);
                __m512d q = _mm512_add_pd(_mm512_mul_pd(xq, xq), y2);
                __mmask8 card = _mm512_cmp_pd_mask(_mm512_mul_pd(q, _mm512_add_pd(q, xq)), y2q, _CMP_LE_OQ);
                __m512d xp = _mm512_add_pd(cx[j], one);
                __mmask8 bulb = _mm512_cmp_pd_mask(_mm512_add_pd(_mm512_mul_pd(xp, xp), y2), c16, _CMP_LE_OQ);
                act[j] = (__mmask8)~(card | bulb);
            }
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

static uint32_t ucolor(int hue, int dark, int bright)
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

#endif
