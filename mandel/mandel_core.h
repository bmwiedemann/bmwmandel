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
#include <string.h>

/* On x86-64 the AVX2 and AVX-512 kernels are always compiled (per-function
   target attributes), and pick_rowfn() selects one at run time from the CPU
   features, so a generic -O2 build is nearly as fast as a -march=native one. */
#if defined(__x86_64__) && (defined(__GNUC__) || defined(__clang__))
#define MANDEL_X86 1
#include <immintrin.h>
#define TGT_AVX2   __attribute__((target("avx2,fma")))
#define TGT_AVX512 __attribute__((target("avx512f,avx512vl,avx512dq,avx2,fma")))
/* On 64-bit ARM (Apple M1 and later, Raspberry Pi 3/4/5 with a 64-bit OS)
   Advanced SIMD ("NEON", 2 doubles / 4 floats per vector, IEEE compliant
   with denormals) is part of the base architecture, so the NEON kernels are
   always compiled and used.  32-bit ARM is left to the scalar code: ARMv7
   NEON has no double vectors and flushes float denormals to zero, so it
   could not give the same results. */
#elif defined(__aarch64__) && (defined(__GNUC__) || defined(__clang__))
#define MANDEL_NEON 1
#include <arm_neon.h>
#endif

#if defined(MANDEL_X86) || defined(MANDEL_NEON)
/* fully unroll the loops over the independent vectors also at -O2, so their
   state stays in registers */
#if defined(__clang__)
#define UNROLL _Pragma("clang loop unroll(full)")
#elif __GNUC__ >= 8
#define UNROLL _Pragma("GCC unroll 16")
#else
#define UNROLL
#endif
#endif

/* escape counts: 32 bit, so deep zooms can use millions of iterations.
   maxit is an int and at most MAXIT_MAX (the loops count in int). */
#define INSIDE 0xFFFFFFFFu
#define MAXIT_MAX 2147483645   /* maxit + 2 still fits in an int */
typedef uint32_t itype;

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

#ifdef MANDEL_X86
/* vector version of in_main_bulbs(): lanes inside the main cardioid or the
   period-2 bulb (they never escape) */
TGT_AVX512 static inline __mmask8 avx512_in_main_bulbs(__m512d cx, double y)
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
TGT_AVX512 static void row_avx512_d(double x1, double d, long u0, int n, double y, int maxit, itype *out)
{
    const __m512d four = _mm512_set1_pd(4.0), vd = _mm512_set1_pd(d), vx1 = _mm512_set1_pd(x1);
    const __m512d cy = _mm512_set1_pd(y), lane = _mm512_set_pd(7, 6, 5, 4, 3, 2, 1, 0);
    int i = 0;
    for (; i + 8 * UD <= n; i += 8 * UD) {
        __m512d cx[UD], zx[UD], zy[UD];
        __m256i res[UD];
        __mmask8 act[UD];
        UNROLL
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
            UNROLL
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
        UNROLL
        for (int j = 0; j < UD; j++)
            _mm256_storeu_si256((__m256i *)(out + i + 8 * j), res[j]);
    }
    if (i < n) row_scalar_d(x1, d, u0 + i, n - i, y, maxit, out + i);
}

#define UF 4
TGT_AVX512 static void row_avx512_f(double x1, double d, long u0, int n, double y, int maxit, itype *out)
{
    const __m512 four = _mm512_set1_ps(4.0f), cy = _mm512_set1_ps((float)y);
    const __m512d vd = _mm512_set1_pd(d), vx1 = _mm512_set1_pd(x1);
    const __m512d lane = _mm512_set_pd(7, 6, 5, 4, 3, 2, 1, 0);
    int i = 0;
    for (; i + 16 * UF <= n; i += 16 * UF) {
        __m512 cx[UF], zx[UF], zy[UF];
        __m512i res[UF];
        __mmask16 act[UF];
        UNROLL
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
            UNROLL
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
        UNROLL
        for (int j = 0; j < UF; j++)
            _mm512_storeu_si512((void *)(out + i + 16 * j), res[j]);
    }
    if (i < n) row_scalar_f(x1, d, u0 + i, n - i, y, maxit, out + i);
}

/* AVX2 + FMA (Haswell and later): the same arithmetic as the AVX-512
   kernels with 4 doubles / 8 floats per vector, so results are identical.
   Lanes that have escaped keep iterating (their z may run off to inf/NaN),
   but they are excluded by the act mask, so only the speed is affected. */
TGT_AVX2 static inline __m256d avx2_in_main_bulbs(__m256d cx, double y)
{
    const __m256d y2 = _mm256_set1_pd(y * y), y2q = _mm256_set1_pd(0.25 * y * y);
    __m256d xq = _mm256_sub_pd(cx, _mm256_set1_pd(0.25));
    __m256d q = _mm256_add_pd(_mm256_mul_pd(xq, xq), y2);
    __m256d card = _mm256_cmp_pd(_mm256_mul_pd(q, _mm256_add_pd(q, xq)), y2q, _CMP_LE_OQ);
    __m256d xp = _mm256_add_pd(cx, _mm256_set1_pd(1.0));
    __m256d bulb = _mm256_cmp_pd(_mm256_add_pd(_mm256_mul_pd(xp, xp), y2), _mm256_set1_pd(0.0625), _CMP_LE_OQ);
    return _mm256_or_pd(card, bulb);
}

#ifndef UA
#define UA 4
#endif
TGT_AVX2 static void row_avx2_d(double x1, double d, long u0, int n, double y, int maxit, itype *out)
{
    const __m256d four = _mm256_set1_pd(4.0), vd = _mm256_set1_pd(d), vx1 = _mm256_set1_pd(x1);
    const __m256d cy = _mm256_set1_pd(y), lane = _mm256_set_pd(3, 2, 1, 0);
    const __m256d all = _mm256_castsi256_pd(_mm256_set1_epi64x(-1));
    int i = 0;
    for (; i + 4 * UA <= n; i += 4 * UA) {
        __m256d cx[UA], zx[UA], zy[UA], act[UA];
        __m256i res[UA];
        UNROLL
        for (int j = 0; j < UA; j++) {
            __m256d idx = _mm256_add_pd(_mm256_set1_pd((double)(u0 + i + 4 * j)), lane);
            cx[j] = _mm256_add_pd(vx1, _mm256_mul_pd(idx, vd));
            zx[j] = cx[j];
            zy[j] = cy;
            res[j] = _mm256_set1_epi64x(INSIDE);
            act[j] = use_cardioid ? _mm256_andnot_pd(avx2_in_main_bulbs(cx[j], y), all) : all;
        }
        for (int k = 0; k < maxit; k++) {
            int any = 0;
            const __m256i vk = _mm256_set1_epi64x(k);
            UNROLL
            for (int j = 0; j < UA; j++) {
                __m256d sx = _mm256_mul_pd(zx[j], zx[j]);
                __m256d sy = _mm256_mul_pd(zy[j], zy[j]);
                __m256d esc = _mm256_and_pd(_mm256_cmp_pd(_mm256_add_pd(sx, sy), four, _CMP_GT_OQ), act[j]);
                res[j] = _mm256_blendv_epi8(res[j], vk, _mm256_castpd_si256(esc));
                act[j] = _mm256_andnot_pd(esc, act[j]);
                zy[j] = _mm256_add_pd(_mm256_mul_pd(_mm256_add_pd(zx[j], zx[j]), zy[j]), cy);
                zx[j] = _mm256_add_pd(_mm256_sub_pd(sx, sy), cx[j]);
                any |= _mm256_movemask_pd(act[j]);
            }
            if (!any) break;
        }
        UNROLL
        for (int j = 0; j < UA; j++) {
            long long r[4];
            _mm256_storeu_si256((__m256i *)r, res[j]);
            for (int l = 0; l < 4; l++) out[i + 4 * j + l] = (itype)r[l];
        }
    }
    if (i < n) row_scalar_d(x1, d, u0 + i, n - i, y, maxit, out + i);
}

#ifndef UAF
#define UAF 4
#endif
TGT_AVX2 static void row_avx2_f(double x1, double d, long u0, int n, double y, int maxit, itype *out)
{
    const __m256 four = _mm256_set1_ps(4.0f), cy = _mm256_set1_ps((float)y);
    const __m256d vd = _mm256_set1_pd(d), vx1 = _mm256_set1_pd(x1);
    const __m256d lane = _mm256_set_pd(3, 2, 1, 0);
    int i = 0;
    for (; i + 8 * UAF <= n; i += 8 * UAF) {
        __m256 cx[UAF], zx[UAF], zy[UAF], act[UAF];
        __m256i res[UAF];
        UNROLL
        for (int j = 0; j < UAF; j++) {
            /* coordinates computed in double, then rounded to float */
            __m256d i0 = _mm256_add_pd(_mm256_set1_pd((double)(u0 + i + 8 * j)), lane);
            __m256d i1 = _mm256_add_pd(_mm256_set1_pd((double)(u0 + i + 8 * j + 4)), lane);
            __m128 lo = _mm256_cvtpd_ps(_mm256_add_pd(vx1, _mm256_mul_pd(i0, vd)));
            __m128 hi = _mm256_cvtpd_ps(_mm256_add_pd(vx1, _mm256_mul_pd(i1, vd)));
            cx[j] = _mm256_insertf128_ps(_mm256_castps128_ps256(lo), hi, 1);
            zx[j] = cx[j];
            zy[j] = cy;
            res[j] = _mm256_set1_epi32(INSIDE);
            int m[8];
            for (int l = 0; l < 8; l++)
                m[l] = use_cardioid && in_main_bulbs(x1 + (double)(u0 + i + 8 * j + l) * d, y) ? 0 : -1;
            act[j] = _mm256_castsi256_ps(_mm256_loadu_si256((const __m256i *)m));
        }
        for (int k = 0; k < maxit; k++) {
            int any = 0;
            const __m256i vk = _mm256_set1_epi32(k);
            UNROLL
            for (int j = 0; j < UAF; j++) {
                __m256 sx = _mm256_mul_ps(zx[j], zx[j]);
                __m256 sy = _mm256_mul_ps(zy[j], zy[j]);
                __m256 esc = _mm256_and_ps(_mm256_cmp_ps(_mm256_add_ps(sx, sy), four, _CMP_GT_OQ), act[j]);
                res[j] = _mm256_blendv_epi8(res[j], vk, _mm256_castps_si256(esc));
                act[j] = _mm256_andnot_ps(esc, act[j]);
                zy[j] = _mm256_add_ps(_mm256_mul_ps(_mm256_add_ps(zx[j], zx[j]), zy[j]), cy);
                zx[j] = _mm256_add_ps(_mm256_sub_ps(sx, sy), cx[j]);
                any |= _mm256_movemask_ps(act[j]);
            }
            if (!any) break;
        }
        UNROLL
        for (int j = 0; j < UAF; j++) {
            int r[8];
            _mm256_storeu_si256((__m256i *)r, res[j]);
            for (int l = 0; l < 8; l++) out[i + 8 * j + l] = (itype)r[l];
        }
    }
    if (i < n) row_scalar_f(x1, d, u0 + i, n - i, y, maxit, out + i);
}
#endif


#ifdef MANDEL_NEON
/* AArch64 Advanced SIMD.  The same multiplies and adds as the other kernels
   (no FMA in the z iteration), so the escape counts are identical.  Instead
   of blending k into the result, each lane counts the iterations it stays
   active: a lane escaping at iteration k has been counted k times.  Lanes
   inside the main bulbs start at INSIDE and are never active; lanes still
   active after maxit become INSIDE at the end.  As in the AVX2 kernels,
   escaped lanes keep iterating (masked out by act). */
static inline uint64x2_t neon_in_main_bulbs(float64x2_t cx, double y)
{
    const float64x2_t y2 = vdupq_n_f64(y * y), y2q = vdupq_n_f64(0.25 * (y * y));
    float64x2_t xq = vsubq_f64(cx, vdupq_n_f64(0.25));
    float64x2_t q = vaddq_f64(vmulq_f64(xq, xq), y2);
    uint64x2_t card = vcleq_f64(vmulq_f64(q, vaddq_f64(q, xq)), y2q);
    float64x2_t xp = vaddq_f64(cx, vdupq_n_f64(1.0));
    uint64x2_t bulb = vcleq_f64(vaddq_f64(vmulq_f64(xp, xp), y2), vdupq_n_f64(0.0625));
    return vorrq_u64(card, bulb);
}

static inline uint64x2_t neon_not_u64(uint64x2_t a)
{
    return vreinterpretq_u64_u32(vmvnq_u32(vreinterpretq_u32_u64(a)));
}

static inline int neon_any_u64(uint64x2_t a)
{
    return vmaxvq_u32(vreinterpretq_u32_u64(a)) != 0;
}

/* lane coordinates x1 + (u0 + l) * d, l = 0, 1 */
static inline float64x2_t neon_cx(double x1, double d, long u0)
{
    const float64x2_t lane = {0, 1};
    return vaddq_f64(vdupq_n_f64(x1), vmulq_f64(vaddq_f64(vdupq_n_f64((double)u0), lane), vdupq_n_f64(d)));
}

/* 4 independent vectors of 2 doubles in flight to hide mul/add latency
   (M1: 4 FP pipes, Cortex-A72: 2); must be even */
#ifndef UN
#define UN 4
#endif
#if UN % 2
#error "UN must be even"
#endif
static void row_neon_d(double x1, double d, long u0, int n, double y, int maxit, itype *out)
{
    const float64x2_t four = vdupq_n_f64(4.0), cy = vdupq_n_f64(y);
    const uint64x2_t inside = vdupq_n_u64(INSIDE);
    int i = 0;
    for (; i + 2 * UN <= n; i += 2 * UN) {
        float64x2_t cx[UN], zx[UN], zy[UN];
        uint64x2_t act[UN], cnt[UN];
        UNROLL
        for (int j = 0; j < UN; j++) {
            cx[j] = neon_cx(x1, d, u0 + i + 2 * j);
            zx[j] = cx[j];
            zy[j] = cy;
            uint64x2_t in = use_cardioid ? neon_in_main_bulbs(cx[j], y) : vdupq_n_u64(0);
            act[j] = neon_not_u64(in);
            cnt[j] = vandq_u64(in, inside);
        }
        for (int k = 0; k < maxit; k++) {
            uint64x2_t any = vdupq_n_u64(0);
            UNROLL
            for (int j = 0; j < UN; j++) {
                float64x2_t sx = vmulq_f64(zx[j], zx[j]);
                float64x2_t sy = vmulq_f64(zy[j], zy[j]);
                act[j] = vandq_u64(act[j], vcleq_f64(vaddq_f64(sx, sy), four));
                cnt[j] = vsubq_u64(cnt[j], act[j]); /* act lanes are -1 */
                /* zy = (2*zx)*zy + cy ; zx = (sx - sy) + cx  (exactly as the Java code) */
                zy[j] = vaddq_f64(vmulq_f64(vaddq_f64(zx[j], zx[j]), zy[j]), cy);
                zx[j] = vaddq_f64(vsubq_f64(sx, sy), cx[j]);
                any = vorrq_u64(any, act[j]);
            }
            if (!neon_any_u64(any)) break;
        }
        UNROLL
        for (int j = 0; j < UN; j += 2) {
            uint64x2_t r0 = vbslq_u64(act[j], inside, cnt[j]);
            uint64x2_t r1 = vbslq_u64(act[j + 1], inside, cnt[j + 1]);
            vst1q_u32(out + i + 2 * j, vcombine_u32(vmovn_u64(r0), vmovn_u64(r1)));
        }
    }
    if (i < n) row_scalar_d(x1, d, u0 + i, n - i, y, maxit, out + i);
}

#ifndef UNF
#define UNF 4
#endif
static void row_neon_f(double x1, double d, long u0, int n, double y, int maxit, itype *out)
{
    const float32x4_t four = vdupq_n_f32(4.0f), cy = vdupq_n_f32((float)y);
    const uint32x4_t inside = vdupq_n_u32(INSIDE);
    int i = 0;
    for (; i + 4 * UNF <= n; i += 4 * UNF) {
        float32x4_t cx[UNF], zx[UNF], zy[UNF];
        uint32x4_t act[UNF], cnt[UNF];
        UNROLL
        for (int j = 0; j < UNF; j++) {
            /* coordinates computed in double, then rounded to float */
            float64x2_t c0 = neon_cx(x1, d, u0 + i + 4 * j);
            float64x2_t c1 = neon_cx(x1, d, u0 + i + 4 * j + 2);
            cx[j] = vcombine_f32(vcvt_f32_f64(c0), vcvt_f32_f64(c1));
            zx[j] = cx[j];
            zy[j] = vdupq_n_f32((float)y);
            uint32x4_t in = vdupq_n_u32(0);
            if (use_cardioid) /* tested in double, as in row_scalar_f */
                in = vcombine_u32(vmovn_u64(neon_in_main_bulbs(c0, y)), vmovn_u64(neon_in_main_bulbs(c1, y)));
            act[j] = vmvnq_u32(in);
            cnt[j] = vandq_u32(in, inside);
        }
        for (int k = 0; k < maxit; k++) {
            uint32x4_t any = vdupq_n_u32(0);
            UNROLL
            for (int j = 0; j < UNF; j++) {
                float32x4_t sx = vmulq_f32(zx[j], zx[j]);
                float32x4_t sy = vmulq_f32(zy[j], zy[j]);
                act[j] = vandq_u32(act[j], vcleq_f32(vaddq_f32(sx, sy), four));
                cnt[j] = vsubq_u32(cnt[j], act[j]);
                zy[j] = vaddq_f32(vmulq_f32(vaddq_f32(zx[j], zx[j]), zy[j]), cy);
                zx[j] = vaddq_f32(vsubq_f32(sx, sy), cx[j]);
                any = vorrq_u32(any, act[j]);
            }
            if (!vmaxvq_u32(any)) break;
        }
        UNROLL
        for (int j = 0; j < UNF; j++)
            vst1q_u32(out + i + 4 * j, vbslq_u32(act[j], inside, cnt[j]));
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

/* the colour of each escape count: ucolor(hue0 + n*hstep) repeats after
   1530/gcd(hstep, 1530) counts (its hue is taken modulo 6*255), so a table
   of one period serves any count; counts >= maxit (and INSIDE) are black */
typedef struct {
    uint32_t c[6 * 255];
    unsigned period;
    itype maxit;
} palette_t;

static void palette_init(palette_t *p, long hue0, long hstep, int dark, int bright, int maxit)
{
    long a = labs(hstep) % 1530, b = 1530;
    while (a) { long t = b % a; b = a; a = t; }  /* b = gcd(hstep, 1530) */
    p->period = (unsigned)(1530 / b);
    p->maxit = (itype)maxit;
    for (unsigned n = 0; n < p->period; n++) p->c[n] = ucolor(hue0 + (long)n * hstep, dark, bright);
}

static inline uint32_t palette_get(const palette_t *p, itype n)
{
    return n >= p->maxit ? 0 : p->c[n % p->period];
}

/* ------------------------------------------------------------------ */
/* small helpers shared by both programs                               */

static void *xmalloc(size_t n)
{
    void *p = malloc(n ? n : 1);
    if (!p) { fprintf(stderr, "out of memory (%zu bytes)\n", n); exit(1); }
    return p;
}

static __attribute__((unused)) void *xcalloc(size_t n, size_t m)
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

/* ------------------------------------------------------------------ */
/* run-time SIMD selection                                            */

enum { SIMD_SCALAR, SIMD_AVX2, SIMD_AVX512, SIMD_NEON, SIMD_N };
static const char *const simd_names[] = { "scalar", "avx2", "avx512", "neon" };
static int simd_cached = -1;

/* can kernel set want run where best is the fastest one? */
static int simd_ok(int want, int best)
{
    return want == SIMD_SCALAR || want == best || (want == SIMD_AVX2 && best == SIMD_AVX512);
}

/* best kernel set this CPU (and OS) supports, lowered by MANDEL_SIMD=
   scalar|avx2|avx512|neon for testing.  Call once from main() before
   starting threads; later calls just return the cached value. */
static int simd_level(void)
{
    if (simd_cached >= 0) return simd_cached;
    int best = SIMD_SCALAR;
#ifdef MANDEL_X86
    __builtin_cpu_init();
    if (__builtin_cpu_supports("avx512f") && __builtin_cpu_supports("avx512vl") &&
        __builtin_cpu_supports("avx512dq"))
        best = SIMD_AVX512;
    else if (__builtin_cpu_supports("avx2") && __builtin_cpu_supports("fma"))
        best = SIMD_AVX2;
#elif defined(MANDEL_NEON)
    best = SIMD_NEON; /* mandatory on AArch64 */
#endif
    const char *e = getenv("MANDEL_SIMD");
    if (e && *e) {
        int want = -1;
        for (int i = 0; i < SIMD_N; i++)
            if (!strcmp(e, simd_names[i])) want = i;
        if (want < 0)
            fprintf(stderr, "MANDEL_SIMD: expected scalar, avx2, avx512 or neon, got '%s'\n", e);
        else if (!simd_ok(want, best))
            fprintf(stderr, "MANDEL_SIMD=%s: not supported here, using %s\n", e, simd_names[best]);
        else
            best = want;
    }
    return simd_cached = best;
}

static inline const char *simd_name(void) { return simd_names[simd_level()]; }

static inline rowfn_t pick_rowfn(int prec)
{
    if (prec == PREC_X87) return row_scalar_ld;
    switch (simd_level()) {
#ifdef MANDEL_X86
    case SIMD_AVX512: return prec == PREC_FLOAT ? row_avx512_f : row_avx512_d;
    case SIMD_AVX2:   return prec == PREC_FLOAT ? row_avx2_f : row_avx2_d;
#endif
#ifdef MANDEL_NEON
    case SIMD_NEON:   return prec == PREC_FLOAT ? row_neon_f : row_neon_d;
#endif
    }
    return prec == PREC_FLOAT ? row_scalar_f : row_scalar_d;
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

#ifdef MANDEL_X86
TGT_AVX512 static void row_de_avx512_d(double x1, double d, long u0, int n, double y, int maxit,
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
        UNROLL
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
            UNROLL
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
        UNROLL
        for (int j = 0; j < UD; j++) {
            _mm256_storeu_si256((__m256i *)(out + i + 8 * j), res[j]);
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

TGT_AVX2 static void row_de_avx2_d(double x1, double d, long u0, int n, double y, int maxit,
                                   itype *out, uint8_t *w, double inv_thr)
{
    const __m256d four = _mm256_set1_pd(4.0), vd = _mm256_set1_pd(d), vx1 = _mm256_set1_pd(x1);
    const __m256d cy = _mm256_set1_pd(y), lane = _mm256_set_pd(3, 2, 1, 0);
    const __m256d one = _mm256_set1_pd(1.0), two = _mm256_set1_pd(2.0);
    const __m256d all = _mm256_castsi256_pd(_mm256_set1_epi64x(-1));
    int i = 0;
    for (; i + 4 * UA <= n; i += 4 * UA) {
        __m256d cx[UA], zx[UA], zy[UA], dx[UA], dy[UA], r2[UA], d2[UA], act[UA];
        __m256i res[UA];
        UNROLL
        for (int j = 0; j < UA; j++) {
            __m256d idx = _mm256_add_pd(_mm256_set1_pd((double)(u0 + i + 4 * j)), lane);
            cx[j] = _mm256_add_pd(vx1, _mm256_mul_pd(idx, vd));
            zx[j] = cx[j];
            zy[j] = cy;
            dx[j] = one;
            dy[j] = _mm256_setzero_pd();
            r2[j] = d2[j] = one;
            res[j] = _mm256_set1_epi64x(INSIDE);
            act[j] = use_cardioid ? _mm256_andnot_pd(avx2_in_main_bulbs(cx[j], y), all) : all;
        }
        for (int k = 0; k < maxit; k++) {
            int any = 0;
            UNROLL
            for (int j = 0; j < UA; j++) {
                __m256d sx = _mm256_mul_pd(zx[j], zx[j]);
                __m256d sy = _mm256_mul_pd(zy[j], zy[j]);
                __m256d s = _mm256_add_pd(sx, sy);
                __m256d esc = _mm256_and_pd(_mm256_cmp_pd(s, four, _CMP_GT_OQ), act[j]);
                if (_mm256_movemask_pd(esc)) {
                    res[j] = _mm256_blendv_epi8(res[j], _mm256_set1_epi64x(k), _mm256_castpd_si256(esc));
                    r2[j] = _mm256_blendv_pd(r2[j], s, esc);
                    d2[j] = _mm256_blendv_pd(d2[j],
                            _mm256_fmadd_pd(dx[j], dx[j], _mm256_mul_pd(dy[j], dy[j])), esc);
                    act[j] = _mm256_andnot_pd(esc, act[j]);
                }
                /* derivative (not bit-critical, FMA is fine): dz = 2 z dz + 1 */
                __m256d t = _mm256_fmsub_pd(zx[j], dx[j], _mm256_mul_pd(zy[j], dy[j]));
                __m256d u = _mm256_fmadd_pd(zx[j], dy[j], _mm256_mul_pd(zy[j], dx[j]));
                dx[j] = _mm256_fmadd_pd(two, t, one);
                dy[j] = _mm256_mul_pd(two, u);
                /* z exactly as in row_avx2_d */
                zy[j] = _mm256_add_pd(_mm256_mul_pd(_mm256_add_pd(zx[j], zx[j]), zy[j]), cy);
                zx[j] = _mm256_add_pd(_mm256_sub_pd(sx, sy), cx[j]);
                any |= _mm256_movemask_pd(act[j]);
            }
            if (!any) break;
        }
        UNROLL
        for (int j = 0; j < UA; j++) {
            long long r[4];
            double rr[4], dd[4];
            _mm256_storeu_si256((__m256i *)r, res[j]);
            _mm256_storeu_pd(rr, r2[j]);
            _mm256_storeu_pd(dd, d2[j]);
            for (int l = 0; l < 4; l++) {
                int o = i + 4 * j + l;
                out[o] = (itype)r[l];
                w[o] = out[o] == INSIDE ? 0 : de_weight(0.5 * log(rr[l]) * sqrt(rr[l] / dd[l]) * inv_thr);
            }
        }
    }
    if (i < n) row_de_scalar_d(x1, d, u0 + i, n - i, y, maxit, out + i, w + i, inv_thr);
}
#endif

#ifdef MANDEL_NEON
static void row_de_neon_d(double x1, double d, long u0, int n, double y, int maxit,
                          itype *out, uint8_t *w, double inv_thr)
{
    const float64x2_t four = vdupq_n_f64(4.0), cy = vdupq_n_f64(y);
    const float64x2_t one = vdupq_n_f64(1.0), two = vdupq_n_f64(2.0);
    const uint64x2_t inside = vdupq_n_u64(INSIDE);
    int i = 0;
    for (; i + 2 * UN <= n; i += 2 * UN) {
        float64x2_t cx[UN], zx[UN], zy[UN], dx[UN], dy[UN];
        uint64x2_t act[UN], cnt[UN];
        /* |z|^2 and |dz|^2 at escape: written rarely, kept in memory so
           the hot state fits in the 32 vector registers */
        double r2[2 * UN], d2[2 * UN];
        UNROLL
        for (int j = 0; j < UN; j++) {
            cx[j] = neon_cx(x1, d, u0 + i + 2 * j);
            zx[j] = cx[j];
            zy[j] = cy;
            dx[j] = one;
            dy[j] = vdupq_n_f64(0);
            vst1q_f64(r2 + 2 * j, one);
            vst1q_f64(d2 + 2 * j, one);
            uint64x2_t in = use_cardioid ? neon_in_main_bulbs(cx[j], y) : vdupq_n_u64(0);
            act[j] = neon_not_u64(in);
            cnt[j] = vandq_u64(in, inside);
        }
        for (int k = 0; k < maxit; k++) {
            uint64x2_t any = vdupq_n_u64(0);
            UNROLL
            for (int j = 0; j < UN; j++) {
                float64x2_t sx = vmulq_f64(zx[j], zx[j]);
                float64x2_t sy = vmulq_f64(zy[j], zy[j]);
                float64x2_t s = vaddq_f64(sx, sy);
                uint64x2_t stay = vcleq_f64(s, four);
                uint64x2_t esc = vbicq_u64(act[j], stay);
                if (neon_any_u64(esc)) {
                    vst1q_f64(r2 + 2 * j, vbslq_f64(esc, s, vld1q_f64(r2 + 2 * j)));
                    vst1q_f64(d2 + 2 * j, vbslq_f64(esc,
                              vfmaq_f64(vmulq_f64(dy[j], dy[j]), dx[j], dx[j]), vld1q_f64(d2 + 2 * j)));
                }
                act[j] = vandq_u64(act[j], stay);
                cnt[j] = vsubq_u64(cnt[j], act[j]);
                /* derivative (not bit-critical, FMA is fine): dz = 2 z dz + 1,
                   rounded as in the AVX kernels */
                float64x2_t t = vfmaq_f64(vnegq_f64(vmulq_f64(zy[j], dy[j])), zx[j], dx[j]);
                float64x2_t u = vfmaq_f64(vmulq_f64(zy[j], dx[j]), zx[j], dy[j]);
                dx[j] = vfmaq_f64(one, two, t);
                dy[j] = vmulq_f64(two, u);
                /* z exactly as in row_neon_d */
                zy[j] = vaddq_f64(vmulq_f64(vaddq_f64(zx[j], zx[j]), zy[j]), cy);
                zx[j] = vaddq_f64(vsubq_f64(sx, sy), cx[j]);
                any = vorrq_u64(any, act[j]);
            }
            if (!neon_any_u64(any)) break;
        }
        UNROLL
        for (int j = 0; j < UN; j += 2) {
            uint64x2_t r0 = vbslq_u64(act[j], inside, cnt[j]);
            uint64x2_t r1 = vbslq_u64(act[j + 1], inside, cnt[j + 1]);
            vst1q_u32(out + i + 2 * j, vcombine_u32(vmovn_u64(r0), vmovn_u64(r1)));
        }
        for (int l = 0; l < 2 * UN; l++) {
            int o = i + l;
            w[o] = out[o] == INSIDE ? 0 : de_weight(0.5 * log(r2[l]) * sqrt(r2[l] / d2[l]) * inv_thr);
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
    switch (simd_level()) {
#ifdef MANDEL_X86
    case SIMD_AVX512: return row_de_avx512_d;
    case SIMD_AVX2:   return row_de_avx2_d;
#endif
#ifdef MANDEL_NEON
    case SIMD_NEON:   return row_de_neon_d;
#endif
    }
    return row_de_scalar_d;
}

#endif
