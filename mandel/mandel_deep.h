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
 * mandel_deep.h - deep zoom beyond the precision of double:
 *
 *   hp_t       2048-bit fixed-point coordinates (views, command line, output)
 *   ref_t      a reference orbit Z_n, iterated at just the precision the view
 *              needs (up to 2048 bits) and stored rounded to double
 *   row_deep_* perturbation kernels: each pixel c = C + dc iterates only its
 *              offset from the reference orbit, in double:
 *                  dz' = 2 Z dz + dz^2 + dc,     z = Z + dz
 *              with rebasing (dz = z, restart at Z_0 = 0 whenever |z| < |dz|
 *              or the reference has escaped), so one reference suffices
 *   frame_t    renders the rows of one view: plain kernels while double is
 *              precise enough, perturbation kernels from DEEP_FROM levels
 *              before the double limit on (precision "double" only)
 *
 * Exponent range.  dc and dz start at the size of a pixel, which goes down
 * to 2^-2000, far below the smallest double (2^-1074).  So every lane starts
 * in a scaled phase: dz and dc are stored times 2^E (E chosen per view so
 * that a pixel is 1..2), and the term dz^2 is computed as dz * (2^-E dz),
 * where the unscaled factor may underflow harmlessly.  Once |dz| reaches
 * 2^-1000 (or the lane has to rebase) it switches to unscaled doubles for
 * good.  The derivative for the distance estimate is rescaled by 2^-512
 * whenever it grows past 2^500, and the exponents are added back at escape.
 *
 * View geometry (view_t): xl, yt are the coordinates of the centre of the
 * top left pixel, d is the pixel size times 2^DSH, so that a double covers
 * all sizes from 2^20 down to 2^-2020.  All relative quantities in that
 * scale are called "scaled" below.
 */
#ifndef MANDEL_DEEP_H
#define MANDEL_DEEP_H
#include <limits.h>
#include "mandel_core.h"

#define HP_N 33                     /* limbs: 32 fraction + 1 integer (signed) */
#define HP_FRAC (64 * (HP_N - 1))   /* 2048 fraction bits */
#define DSH 1000                    /* view scale: d is in units of 2^-DSH */
#define DEEP_MAX_E 1990             /* smallest pixel: 2^-DEEP_MAX_E */
#define DEEP_FROM 42                /* perturbation for pixels < 2^-42 * |c| */
#define DEEP_T 0x1p-1000            /* |dz| from which a lane is unscaled */
#define MAYBE_UNUSED __attribute__((unused))

/* signed two's complement fixed point: value = l / 2^HP_FRAC, l[0] lowest */
typedef struct { uint64_t l[HP_N]; } hp_t;

/* a view: pixel (px,py) <-> c = (xl + px*d') + i*(yt - py*d'),  d' = d * 2^-DSH */
typedef struct { hp_t xl, yt; double d; } view_t;

/* ------------------------------------------------------------------ */
/* multi-limb arithmetic on n limbs (the top limb holds the integer part) */

static inline void mul64(uint64_t a, uint64_t b, uint64_t *hi, uint64_t *lo)
{
#ifdef __SIZEOF_INT128__
    unsigned __int128 p = (unsigned __int128)a * b;
    *hi = (uint64_t)(p >> 64); *lo = (uint64_t)p;
#else
    uint64_t a0 = (uint32_t)a, a1 = a >> 32, b0 = (uint32_t)b, b1 = b >> 32;
    uint64_t p00 = a0 * b0, p01 = a0 * b1, p10 = a1 * b0, p11 = a1 * b1;
    uint64_t mid = (p00 >> 32) + (uint32_t)p01 + (uint32_t)p10;
    *lo = (mid << 32) | (uint32_t)p00;
    *hi = p11 + (p01 >> 32) + (p10 >> 32) + (mid >> 32);
#endif
}

static inline void lv_add(uint64_t *r, const uint64_t *a, const uint64_t *b, int n)
{
    uint64_t c = 0;
    for (int i = 0; i < n; i++) {
        uint64_t s = a[i] + b[i], c1 = s < a[i];
        uint64_t t = s + c;
        c = c1 | (t < s);
        r[i] = t;
    }
}

static inline void lv_sub(uint64_t *r, const uint64_t *a, const uint64_t *b, int n)
{
    uint64_t c = 0;
    for (int i = 0; i < n; i++) {
        uint64_t s = a[i] - b[i], c1 = a[i] < b[i];
        uint64_t t = s - c;
        c = c1 | (s < c);
        r[i] = t;
    }
}

static inline void lv_neg(uint64_t *r, const uint64_t *a, int n)
{
    uint64_t c = 1;
    for (int i = 0; i < n; i++) {
        uint64_t v = ~a[i], s = v + c;
        c = c && s == 0;
        r[i] = s;
    }
}

static inline void lv_abs(uint64_t *r, const uint64_t *a, int n)
{
    if ((int64_t)a[n - 1] < 0) lv_neg(r, a, n);
    else if (r != a) memcpy(r, a, sizeof(uint64_t) * n);
}

/* r = a^2 for a >= 0 (a < 2^63 in the integer limb), truncated to n limbs:
   only the partial products that reach the kept limbs (and the carries
   into them from one limb below) are summed, column by column */
static void lv_sqr(const uint64_t *a, uint64_t *r, int n)
{
#ifdef __SIZEOF_INT128__
    /* per column: the cross products summed once in 128+64 bits, doubled,
       plus the square term, added to the carry from the column below */
    typedef unsigned __int128 u128;
    u128 acc = 0;        /* carry into this column: low 128 bits */
    uint64_t acc2 = 0;   /* ... and bits 128..191 */
    for (int p = n >= 2 ? n - 2 : 0; p <= 2 * n - 2; p++) {
        /* low and high halves summed apart: no carry checks (< 2^70 each) */
        u128 sl = 0, sh = 0;
        for (int i = p - (n - 1) > 0 ? p - (n - 1) : 0; 2 * i < p; i++) {
            u128 pr = (u128)a[i] * a[p - i];
            sl += (uint64_t)pr;
            sh += (uint64_t)(pr >> 64);
        }
        u128 lo = sl + ((u128)(uint64_t)sh << 64);
        uint64_t hi = (uint64_t)(sh >> 64) + (lo < sl);
        hi = hi << 1 | (uint64_t)(lo >> 127);
        lo <<= 1;
        if (!(p & 1)) {
            u128 sq = (u128)a[p / 2] * a[p / 2];
            lo += sq;
            hi += lo < sq;
        }
        acc += lo;
        acc2 += hi + (acc < lo);
        if (p >= n - 1) r[p - (n - 1)] = (uint64_t)acc;
        acc = acc >> 64 | (u128)acc2 << 64;
        acc2 = 0;
    }
#else
    uint64_t c0 = 0, c1 = 0, c2 = 0;
    for (int p = n >= 2 ? n - 2 : 0; p <= 2 * n - 2; p++) {
        for (int i = p - (n - 1) > 0 ? p - (n - 1) : 0; 2 * i <= p; i++) {
            uint64_t hi, lo;
            mul64(a[i], a[p - i], &hi, &lo);
            if (2 * i != p) { c2 += hi >> 63; hi = hi << 1 | lo >> 63; lo <<= 1; }
            uint64_t t = c0 + lo, cy = t < lo;
            c0 = t;
            t = c1 + hi;
            uint64_t cy2 = t < hi;
            t += cy;
            cy2 += t < cy;
            c1 = t; c2 += cy2;
        }
        if (p >= n - 1) r[p - (n - 1)] = c0;
        c0 = c1; c1 = c2; c2 = 0;
    }
#endif
}

/* a * 2^e as the nearest double (a has n limbs, 64(n-1) fraction bits) */
static double lv_to_d(const uint64_t *a0, int n, int e)
{
    uint64_t t[HP_N];
    const uint64_t *a = a0;
    int neg = (int64_t)a0[n - 1] < 0;
    if (neg) { lv_neg(t, a0, n); a = t; }
    int k = n - 1;
    while (k >= 0 && !a[k]) k--;
    if (k < 0) return 0;
    int lz = __builtin_clzll(a[k]);
    uint64_t top = a[k] << lz, rest = 0;
    if (k > 0) {
        if (lz) { top |= a[k - 1] >> (64 - lz); rest = a[k - 1] << lz; }
        else rest = a[k - 1];
        for (int i = k - 2; i >= 0 && !rest; i--) rest |= a[i];
    }
    /* sticky bit: correct rounding of the bits below the 64 taken */
    double v = ldexp((double)(top | (rest != 0)), 64 * k - lz - 64 * (n - 1) + e);
    return neg ? -v : v;
}

/* ------------------------------------------------------------------ */
/* hp_t: full 2048-bit numbers                                          */

static inline int hp_isneg(const hp_t *a) { return (int64_t)a->l[HP_N - 1] < 0; }
static inline hp_t hp_add(hp_t a, hp_t b) { lv_add(a.l, a.l, b.l, HP_N); return a; }
static inline hp_t hp_sub(hp_t a, hp_t b) { lv_sub(a.l, a.l, b.l, HP_N); return a; }
static inline hp_t hp_neg(hp_t a) { lv_neg(a.l, a.l, HP_N); return a; }
static inline double hp_to_d(hp_t a, int e) { return lv_to_d(a.l, HP_N, e); } /* a * 2^e */

/* x * 2^-e, exact down to 2^-HP_FRAC (|x * 2^-e| must be < 2^62) */
static hp_t hp_from_d(double x, int e)
{
    hp_t r;
    memset(&r, 0, sizeof r);
    if (x == 0 || !isfinite(x)) return r;
    int ex;
    double f = frexp(fabs(x), &ex);          /* |x| = f 2^ex, f in [0.5, 1) */
    uint64_t m = (uint64_t)ldexp(f, 64);     /* exact: 53 significant bits */
    long s = (long)ex - 64 - e + HP_FRAC;    /* |x| 2^-e 2^HP_FRAC = m 2^s */
    if (s <= -64) return r;
    if (s < 0) { m >>= -s; s = 0; }
    int li = (int)(s / 64), b = (int)(s % 64);
    if (li < HP_N) r.l[li] = m << b;
    if (b && li + 1 < HP_N) r.l[li + 1] = m >> (64 - b);
    return x < 0 ? hp_neg(r) : r;
}

static inline hp_t hp_addd(hp_t a, double x, int e) { return hp_add(a, hp_from_d(x, e)); } /* a + x 2^-e */
static inline double hp_diff(hp_t a, hp_t b) { return hp_to_d(hp_sub(a, b), DSH); }      /* scaled a - b */

/* keep only the top nl limbs */
static inline hp_t hp_trunc(hp_t a, int nl)
{
    memset(a.l, 0, sizeof(uint64_t) * (HP_N - nl));
    return a;
}

/* divide a non-negative number by 10 (fraction bits beyond 2^-2048 are lost) */
static void hp_div10(hp_t *a)
{
    uint64_t rem = 0;
    for (int i = HP_N - 1; i >= 0; i--) {
        uint64_t hi = rem << 32 | a->l[i] >> 32, qh = hi / 10;
        rem = hi % 10;
        uint64_t lo = rem << 32 | (a->l[i] & 0xFFFFFFFFu), ql = lo / 10;
        rem = lo % 10;
        a->l[i] = qh << 32 | ql;
    }
}

/* multiply the fraction of a non-negative number by 10, return the digit
   that moves into the integer part (which is assumed 0) */
static int hp_frac_mul10(hp_t *a)
{
    uint64_t carry = 0;
    for (int i = 0; i < HP_N - 1; i++) {
        uint64_t hi, lo;
        mul64(a->l[i], 10, &hi, &lo);
        lo += carry;
        hi += lo < carry;
        a->l[i] = lo;
        carry = hi;
    }
    return (int)carry;
}

/* parse a decimal number ("-0.75", "1.5e-300", "12"), any number of digits.
   *res10 (if not NULL) gets the decimal exponent of the last digit given,
   i.e. the resolution of the number.  Returns 0 if it is malformed or not
   in (-1e18, 1e18). */
static int hp_parse(const char *s, hp_t *out, int *res10)
{
    int neg = 0, m = 0, intd = 0, seen_pt = 0;
    long ex = 0;
    size_t L = strlen(s);
    char *dg = xmalloc(L + 1);
    if (*s == '+' || *s == '-') neg = *s++ == '-';
    for (; *s; s++) {
        if (*s >= '0' && *s <= '9') { dg[m++] = (char)(*s - '0'); if (!seen_pt) intd++; }
        else if (*s == '.' && !seen_pt) seen_pt = 1;
        else break;
    }
    if (m == 0) { free(dg); return 0; }
    if (*s == 'e' || *s == 'E') {
        char *end;
        errno = 0;
        ex = strtol(s + 1, &end, 10);
        if (errno || end == s + 1 || ex < -100000 || ex > 100000) { free(dg); return 0; }
        s = end;
    }
    if (*s) { free(dg); return 0; }
    long p = intd + ex;   /* value = 0.d0 d1 d2 ... * 10^p */
    hp_t x;
    memset(&x, 0, sizeof x);
    /* fraction by Horner from the last digit: x = (d_k + x) / 10 */
    for (long k = m - 1; k >= (p > 0 ? p : 0); k--) {
        x.l[HP_N - 1] += (uint64_t)dg[k];
        hp_div10(&x);
    }
    for (long k = p; k < 0; k++) { /* leading zeros of the fraction */
        int nz = 0;
        for (int i = 0; i < HP_N && !nz; i++) nz = x.l[i] != 0;
        if (!nz) break;
        hp_div10(&x);
    }
    uint64_t ip = 0;
    for (long k = 0; k < p; k++) {
        if (ip >= 100000000000000000ull) { free(dg); return 0; }
        ip = ip * 10 + (k < m ? (uint64_t)dg[k] : 0);
    }
    free(dg);
    x.l[HP_N - 1] += ip;
    *out = neg ? hp_neg(x) : x;
    if (res10) {
        long r = p - m;
        *res10 = r < INT_MIN / 2 ? INT_MIN / 2 : r > INT_MAX / 2 ? INT_MAX / 2 : (int)r;
    }
    return 1;
}

/* command-line number with any number of digits; *res10 as hp_parse */
static MAYBE_UNUSED hp_t arg_hp_res(const char *opt, const char *s, int *res10)
{
    hp_t x;
    if (!hp_parse(s, &x, res10)) {
        fprintf(stderr, "%s: expected a decimal number of magnitude < 1e18, got '%s'\n", opt, s);
        exit(1);
    }
    return x;
}
static MAYBE_UNUSED hp_t arg_hp(const char *opt, const char *s) { return arg_hp_res(opt, s, NULL); }

/* a complex width, scaled by 2^DSH: positive and below 2^20 */
static MAYBE_UNUSED double arg_width(const char *opt, const char *s)
{
    double w = hp_to_d(arg_hp(opt, s), DSH);
    if (!(w > 0 && w < 0x1p1020)) {
        fprintf(stderr, "%s: expected a width > 0 and < 1e6, got '%s'\n", opt, s);
        exit(1);
    }
    return w;
}

/* decimal with fd fraction digits (rounded), trailing zeros dropped */
static void hp_format(char *buf, size_t bn, hp_t x, int fd)
{
    int neg = hp_isneg(&x);
    if (neg) x = hp_neg(x);
    uint64_t ip = x.l[HP_N - 1];
    x.l[HP_N - 1] = 0;
    char *dg = xmalloc((size_t)fd + 2);
    for (int k = 0; k <= fd; k++) dg[k] = (char)('0' + hp_frac_mul10(&x));
    int up = dg[fd] >= '5';
    for (int k = fd - 1; k >= 0 && up; k--) {
        if (dg[k] == '9') dg[k] = '0';
        else { dg[k]++; up = 0; }
    }
    if (up) ip++;
    int e = fd;
    while (e > 0 && dg[e - 1] == '0') e--;
    snprintf(buf, bn, "%s%llu%s%.*s", neg && (ip || e) ? "-" : "", (unsigned long long)ip, e ? "." : "", e, dg);
    free(dg);
}

/* a coordinate of a view with scaled pixel size d, with enough digits to
   put it 1e-20 pixels exactly (and at least 24 fraction digits, so that the
   doubles the plain kernels get come out the same when it is read back) */
static MAYBE_UNUSED void fmt_coord(char *buf, size_t bn, hp_t x, double d)
{
    double l10 = (DSH - log2(d)) * log10(2.0);
    int fd = (int)ceil(l10) + 20;
    if (fd < 24) fd = 24;
    if (fd > 680) fd = 680;
    hp_format(buf, bn, x, fd);
}

/* x * 2^-DSH like printf("%.*g", sig, ...), also below the double range */
static MAYBE_UNUSED void fmt_scaled(char *buf, size_t bn, double xs, int sig)
{
    double v = ldexp(xs, -DSH);
    if (xs == 0 || fabs(v) >= 1e-300) { snprintf(buf, bn, "%.*g", sig, v); return; }
    hp_t x = hp_from_d(fabs(xs), DSH);
    char dg[40];
    int nd = 0, lead = 0;
    if (sig > 30) sig = 30;
    while (nd <= sig && lead < 2100) {
        int c = hp_frac_mul10(&x);
        if (nd == 0 && c == 0) { lead++; continue; }
        dg[nd++] = (char)('0' + c);
    }
    if (nd == 0) { snprintf(buf, bn, "0"); return; }
    int e = -(lead + 1), up = dg[sig] >= '5';
    for (int k = sig - 1; k >= 0 && up; k--) {
        if (dg[k] == '9') dg[k] = '0';
        else { dg[k]++; up = 0; }
    }
    if (up) { dg[0] = '1'; e++; }
    int last = sig;
    while (last > 1 && dg[last - 1] == '0') last--;
    snprintf(buf, bn, "%s%c%s%.*se%d", xs < 0 ? "-" : "", dg[0], last > 1 ? "." : "", last - 1, dg + 1, e);
}

/* a view size like "1e+300 x" for a ratio given as log2 */
static MAYBE_UNUSED void fmt_pow2(char *buf, size_t bn, double l2)
{
    double l10 = l2 * log10(2.0);
    if (l10 < 300) { snprintf(buf, bn, "%.3g", exp2(l2)); return; }
    double e = floor(l10), m = pow(10, l10 - e);
    if (m >= 9.995) { m /= 10; e++; }
    snprintf(buf, bn, "%.2fe%.0f", m, e);
}

/* ------------------------------------------------------------------ */
/* reference orbit                                                      */

typedef struct {
    hp_t cx, cy;         /* reference point C (truncated to nl limbs) */
    int nl;              /* limbs of precision the orbit was computed with */
    int maxit;           /* ... and the iteration count */
    int n;               /* Z_0 .. Z_{n-1} stored */
    int escaped;         /* |Z_{n-1}| > 2, else n = maxit + 2 */
    double *zx, *zy;
    int cap;
} ref_t;

/* lifetime: the count with which the pixel at C escapes (INT_MAX: never) */
static inline int ref_life(const ref_t *r) { return r->escaped ? r->n - 2 : INT_MAX; }

/* Z_0 = 0, Z_{k+1} = Z_k^2 + C with nl limbs; 0 if cancelled */
static int ref_compute(ref_t *r, hp_t cx, hp_t cy, int nl, int maxit, int (*cancel)(void *), void *arg)
{
    if (r->cap < (long)maxit + 2) {
        free(r->zx); free(r->zy);
        r->cap = maxit + 2;
        r->zx = xmalloc(sizeof(double) * r->cap);
        r->zy = xmalloc(sizeof(double) * r->cap);
    }
    r->n = 0;
    r->cx = hp_trunc(cx, nl); r->cy = hp_trunc(cy, nl);
    const uint64_t *Cx = r->cx.l + HP_N - nl, *Cy = r->cy.l + HP_N - nl;
    uint64_t x[HP_N] = {0}, y[HP_N] = {0}, a[HP_N], sx[HP_N], sy[HP_N], sxy[HP_N];
    for (int i = 0;; i++) {
        double zx = lv_to_d(x, nl, 0), zy = lv_to_d(y, nl, 0);
        r->zx[i] = zx; r->zy[i] = zy;
        if (zx * zx + zy * zy > 4) { r->n = i + 1; r->escaped = 1; break; }
        if (i == maxit + 1) { r->n = i + 1; r->escaped = 0; break; }
        if (!(i & 1023) && cancel && cancel(arg)) return 0;
        /* 2 x y = (x + y)^2 - x^2 - y^2: three squarings */
        lv_abs(a, x, nl); lv_sqr(a, sx, nl);
        lv_abs(a, y, nl); lv_sqr(a, sy, nl);
        lv_add(a, x, y, nl); lv_abs(a, a, nl); lv_sqr(a, sxy, nl);
        lv_sub(x, sx, sy, nl); lv_add(x, x, Cx, nl);
        lv_sub(y, sxy, sx, nl); lv_sub(y, y, sy, nl); lv_add(y, y, Cy, nl);
    }
    r->nl = nl; r->maxit = maxit;
    return 1;
}

/* ------------------------------------------------------------------ */
/* perturbation kernels                                                 */
/*
 * Pixels k = 0..n-1 of a row: dc = (x1 + (u0+k) d, y) * 2^-E relative to
 * the reference point.  Same escape test and count as the plain kernels
 * (z_1 = c is tested at k = 0).  w != NULL: distance-estimate weights too,
 * inv_thr = 1 / (threshold in pixels * d).
 */
typedef void (*rowpfn_t)(const ref_t *r, int E, double x1, double d, long u0, int n, double y,
                         int maxit, itype *out, uint8_t *w, double inv_thr);

static void row_deep_scalar(const ref_t *r, int E, double x1, double d, long u0, int n, double y,
                            int maxit, itype *out, uint8_t *w, double inv_thr)
{
    /* 2^-E in two steps: each factor is a normal double */
    const double s1 = ldexp(1, -(E / 2)), s2 = ldexp(1, -(E - E / 2));
    const double *ZX = r->zx, *ZY = r->zy;
    const int last = r->n - 1;
    for (int i = 0; i < n; i++) {
        double cx = x1 + (double)(u0 + i) * d, cy = y, dx = cx, dy = cy;
        double ddx = 1, ddy = 0, one = 1;
        int scaled = 1, m = 1, dexp = 0;
        out[i] = INSIDE;
        if (w) w[i] = 0;
        for (int k = 0; k < maxit; k++) {
            double Zx = ZX[m], Zy = ZY[m], rx = dx, ry = dy;
            if (scaled) { rx = dx * s1 * s2; ry = dy * s1 * s2; }
            double zx = Zx + rx, zy = Zy + ry, r2 = zx * zx + zy * zy;
            if (r2 > 4) {
                out[i] = (itype)k;
                if (w) {
                    double d2 = ddx * ddx + ddy * ddy;
                    w[i] = de_weight(ldexp(0.5 * log(r2) * sqrt(r2 / d2) * inv_thr, E - dexp));
                }
                break;
            }
            if (scaled && (fmax(fabs(rx), fabs(ry)) > DEEP_T || m == last)) {
                dx = rx; dy = ry; cx = cx * s1 * s2; cy = cy * s1 * s2; scaled = 0;
            }
            if (!scaled && (r2 < rx * rx + ry * ry || m == last)) {
                dx = rx = zx; dy = ry = zy; Zx = Zy = 0; m = 0;
            }
            if (w) { /* dz/dc = 2 z dz/dc + 1, stored times 2^-dexp */
                double ndx = 2 * (zx * ddx - zy * ddy) + one, ndy = 2 * (zx * ddy + zy * ddx);
                ddx = ndx; ddy = ndy;
                if (fmax(fabs(ddx), fabs(ddy)) > 0x1p500) {
                    ddx *= 0x1p-512; ddy *= 0x1p-512; one *= 0x1p-512; dexp += 512;
                }
            }
            /* dz = (2 Z + r) dz + dc, r = dz unscaled */
            double ax = 2 * Zx + rx, ay = 2 * Zy + ry;
            double ndx = ax * dx - ay * dy + cx, ndy = ax * dy + ay * dx + cy;
            dx = ndx; dy = ndy; m++;
        }
    }
}

#ifdef MANDEL_X86
/* 2 independent vectors of 8 lanes (more state would not fit in the
   registers).  While no lane of a vector has rebased, all its lanes are at
   the same reference index and Z is broadcast; after that it is gathered per
   lane.  Once no lane is scaled any more, that part is skipped.  Every
   operation is the scalar kernel's, in the same order (no FMA, 2^-E in two
   multiplications), so all deep kernels give the same results. */
#define UPMAX 2
TGT_AVX512 static inline __attribute__((always_inline))
void row_deep_avx512_impl(const ref_t *r, int E, double x1, double d, long u0, int n, double y,
                          int maxit, itype *out, uint8_t *w, double inv_thr, const int de)
{
    const int UP = UPMAX;
    const __m512d four = _mm512_set1_pd(4.0), thr = _mm512_set1_pd(DEEP_T), zero = _mm512_setzero_pd();
    const __m512d vd = _mm512_set1_pd(d), vx1 = _mm512_set1_pd(x1), lane = _mm512_set_pd(7, 6, 5, 4, 3, 2, 1, 0);
    const __m512d two = _mm512_set1_pd(2.0), one = _mm512_set1_pd(1.0);
    const __m512d s1 = _mm512_set1_pd(ldexp(1, -(E / 2))), s2 = _mm512_set1_pd(ldexp(1, -(E - E / 2)));
    const __m512d dbig = _mm512_set1_pd(0x1p500), dsmall = _mm512_set1_pd(0x1p-512), p512 = _mm512_set1_pd(512.0);
    const __m512d absm = _mm512_castsi512_pd(_mm512_set1_epi64(0x7FFFFFFFFFFFFFFFLL));
    const __m512i vlast = _mm512_set1_epi64(r->n - 1), ione = _mm512_set1_epi64(1), izero = _mm512_setzero_si512();
    const double *ZX = r->zx, *ZY = r->zy;
    const int nz = r->n;
    int i = 0;
    for (; i + 8 * UP <= n; i += 8 * UP) {
        __m512d dx[UPMAX], dy[UPMAX], cx[UPMAX], cy[UPMAX];
        __m512d ddx[UPMAX], ddy[UPMAX], o1[UPMAX], dex[UPMAX], r2s[UPMAX], d2s[UPMAX], dexs[UPMAX];
        __m512i m[UPMAX];
        __m256i res[UPMAX];
        __mmask8 act[UPMAX], scm[UPMAX];   /* active, scaled lanes */
        int uni = (1 << UP) - 1, scl = 1;  /* bit j: all lanes of vector j at index k+1;
                                              some lane still scaled */
        UNROLL
        for (int j = 0; j < UP; j++) {
            __m512d idx = _mm512_add_pd(_mm512_set1_pd((double)(u0 + i + 8 * j)), lane);
            cx[j] = _mm512_add_pd(vx1, _mm512_mul_pd(idx, vd));
            cy[j] = _mm512_set1_pd(y);
            dx[j] = cx[j]; dy[j] = cy[j];
            scm[j] = 0xFF;
            m[j] = ione;
            ddx[j] = one; ddy[j] = zero; o1[j] = one; dex[j] = zero;
            r2s[j] = d2s[j] = one; dexs[j] = zero;
            res[j] = _mm256_set1_epi32(INSIDE);
            act[j] = 0xFF;
        }
        for (int k = 0; k < maxit; k++) {
            int any = 0, anysc = 0;
            __m512d Zxu = zero, Zyu = zero;
            /* a vector whose lanes have all escaped keeps its uni bit, while
               the other one goes on: never read past the orbit */
            if (uni && k + 1 >= nz) uni = 0;
            if (uni) { Zxu = _mm512_set1_pd(ZX[k + 1]); Zyu = _mm512_set1_pd(ZY[k + 1]); }
            UNROLL
            for (int j = 0; j < UP; j++) {
                __m512d Zx = uni >> j & 1 ? Zxu : _mm512_mask_i64gather_pd(zero, act[j], m[j], ZX, 8);
                __m512d Zy = uni >> j & 1 ? Zyu : _mm512_mask_i64gather_pd(zero, act[j], m[j], ZY, 8);
                __m512d rx = dx[j], ry = dy[j];
                if (scl) {
                    rx = _mm512_mask_mul_pd(dx[j], scm[j], _mm512_mul_pd(dx[j], s1), s2);
                    ry = _mm512_mask_mul_pd(dy[j], scm[j], _mm512_mul_pd(dy[j], s1), s2);
                }
                __m512d zx = _mm512_add_pd(Zx, rx), zy = _mm512_add_pd(Zy, ry);
                __m512d r2 = _mm512_add_pd(_mm512_mul_pd(zx, zx), _mm512_mul_pd(zy, zy));
                __mmask8 esc = _mm512_mask_cmp_pd_mask(act[j], r2, four, _CMP_GT_OQ);
                if (esc) {
                    res[j] = _mm256_mask_mov_epi32(res[j], esc, _mm256_set1_epi32(k));
                    if (de) {
                        r2s[j] = _mm512_mask_mov_pd(r2s[j], esc, r2);
                        d2s[j] = _mm512_mask_mov_pd(d2s[j], esc,
                                 _mm512_add_pd(_mm512_mul_pd(ddx[j], ddx[j]), _mm512_mul_pd(ddy[j], ddy[j])));
                        dexs[j] = _mm512_mask_mov_pd(dexs[j], esc, dex[j]);
                    }
                    act[j] &= (__mmask8)~esc;
                }
                __mmask8 atlast = _mm512_mask_cmpeq_epi64_mask(act[j], m[j], vlast);
                /* scaled lanes whose dz has grown (or that must rebase): unscale */
                __mmask8 sc = scl ? act[j] & scm[j] : 0;
                if (sc) {
                    __m512d mx = _mm512_max_pd(_mm512_and_pd(rx, absm), _mm512_and_pd(ry, absm));
                    __mmask8 sw = _mm512_mask_cmp_pd_mask(sc, mx, thr, _CMP_GT_OQ) | (sc & atlast);
                    if (sw) {
                        dx[j] = _mm512_mask_mov_pd(dx[j], sw, rx);
                        dy[j] = _mm512_mask_mov_pd(dy[j], sw, ry);
                        cx[j] = _mm512_mask_mul_pd(cx[j], sw, _mm512_mul_pd(cx[j], s1), s2);
                        cy[j] = _mm512_mask_mul_pd(cy[j], sw, _mm512_mul_pd(cy[j], s1), s2);
                        scm[j] &= (__mmask8)~sw;
                    }
                    anysc |= sc & ~sw;
                }
                /* rebase: |z| < |dz|, or the end of the reference orbit */
                __mmask8 us = act[j] & (__mmask8)~scm[j];
                __mmask8 rb = _mm512_mask_cmp_pd_mask(us, r2, _mm512_add_pd(_mm512_mul_pd(rx, rx), _mm512_mul_pd(ry, ry)),
                                                      _CMP_LT_OQ) | (us & atlast);
                if (rb) {
                    dx[j] = _mm512_mask_mov_pd(dx[j], rb, zx);
                    dy[j] = _mm512_mask_mov_pd(dy[j], rb, zy);
                    rx = _mm512_mask_mov_pd(rx, rb, zx);
                    ry = _mm512_mask_mov_pd(ry, rb, zy);
                    Zx = _mm512_mask_mov_pd(Zx, rb, zero);
                    Zy = _mm512_mask_mov_pd(Zy, rb, zero);
                    m[j] = _mm512_mask_mov_epi64(m[j], rb, izero);
                    uni &= ~(1 << j);
                }
                if (de) { /* dz/dc = 2 z dz/dc + 1, stored times 2^-dex */
                    __m512d t = _mm512_sub_pd(_mm512_mul_pd(zx, ddx[j]), _mm512_mul_pd(zy, ddy[j]));
                    __m512d u = _mm512_add_pd(_mm512_mul_pd(zx, ddy[j]), _mm512_mul_pd(zy, ddx[j]));
                    ddx[j] = _mm512_mask_mov_pd(ddx[j], act[j], _mm512_add_pd(_mm512_mul_pd(two, t), o1[j]));
                    ddy[j] = _mm512_mask_mov_pd(ddy[j], act[j], _mm512_mul_pd(two, u));
                    __m512d mx = _mm512_max_pd(_mm512_and_pd(ddx[j], absm), _mm512_and_pd(ddy[j], absm));
                    __mmask8 rs = _mm512_mask_cmp_pd_mask(act[j], mx, dbig, _CMP_GT_OQ);
                    if (rs) {
                        ddx[j] = _mm512_mask_mul_pd(ddx[j], rs, ddx[j], dsmall);
                        ddy[j] = _mm512_mask_mul_pd(ddy[j], rs, ddy[j], dsmall);
                        o1[j] = _mm512_mask_mul_pd(o1[j], rs, o1[j], dsmall);
                        dex[j] = _mm512_mask_add_pd(dex[j], rs, dex[j], p512);
                    }
                }
                /* dz = (2 Z + r) dz + dc */
                __m512d ax = _mm512_add_pd(_mm512_mul_pd(two, Zx), rx), ay = _mm512_add_pd(_mm512_mul_pd(two, Zy), ry);
                __m512d nx = _mm512_add_pd(_mm512_sub_pd(_mm512_mul_pd(ax, dx[j]), _mm512_mul_pd(ay, dy[j])), cx[j]);
                __m512d ny = _mm512_add_pd(_mm512_add_pd(_mm512_mul_pd(ax, dy[j]), _mm512_mul_pd(ay, dx[j])), cy[j]);
                dx[j] = _mm512_mask_mov_pd(dx[j], act[j], nx);
                dy[j] = _mm512_mask_mov_pd(dy[j], act[j], ny);
                m[j] = _mm512_mask_add_epi64(m[j], act[j], m[j], ione);
                any |= act[j];
            }
            if (!any) break;
            scl = anysc != 0;
        }
        UNROLL
        for (int j = 0; j < UP; j++) {
            itype *o = out + i + 8 * j;
            _mm256_storeu_si256((__m256i *)o, res[j]);
            if (!de) continue;
            double rr[8], dd[8], ee[8];
            _mm512_storeu_pd(rr, r2s[j]);
            _mm512_storeu_pd(dd, d2s[j]);
            _mm512_storeu_pd(ee, dexs[j]);
            for (int l = 0; l < 8; l++)
                w[i + 8 * j + l] = o[l] == INSIDE ? 0 :
                    de_weight(ldexp(0.5 * log(rr[l]) * sqrt(rr[l] / dd[l]) * inv_thr, E - (int)ee[l]));
        }
    }
    if (i < n) row_deep_scalar(r, E, x1, d, u0 + i, n - i, y, maxit, out + i, w ? w + i : NULL, inv_thr);
}

TGT_AVX512 static void row_deep_avx512(const ref_t *r, int E, double x1, double d, long u0, int n, double y,
                                       int maxit, itype *out, uint8_t *w, double inv_thr)
{
    if (w) row_deep_avx512_impl(r, E, x1, d, u0, n, y, maxit, out, w, inv_thr, 1);
    else row_deep_avx512_impl(r, E, x1, d, u0, n, y, maxit, out, NULL, inv_thr, 0);
}
#endif

#if defined(MANDEL_X86) || defined(MANDEL_NEON)
/* The same algorithm with 4 doubles per vector in GCC/clang vector
   extensions, compiled for AVX2 (one register) and AArch64 NEON (two).
   Scaled lanes multiply by 2^-E in two steps instead of AVX-512's scalef;
   masks are all-ones lanes.  Without FMA (-ffp-contract=off). */
typedef double v4d __attribute__((vector_size(32)));
typedef long long v4l __attribute__((vector_size(32)));
#define V4SEL(m, a, b) ((v4d)(((v4l)(a) & (m)) | ((v4l)(b) & ~(m))))
#define V4ANY(m) (((m)[0] | (m)[1] | (m)[2] | (m)[3]) != 0)
#define V4ABS(a) ((v4d)((v4l)(a) & 0x7FFFFFFFFFFFFFFFLL))
#define UV 2
static inline __attribute__((always_inline))
void row_deep_v4_impl(const ref_t *r, int E, double x1, double d, long u0, int n, double y,
                      int maxit, itype *out, uint8_t *w, double inv_thr, const int de)
{
    const double s1 = ldexp(1, -(E / 2)), s2 = ldexp(1, -(E - E / 2));
    const v4d zero = {0, 0, 0, 0}, vone = zero + 1, four = zero + 4, two = zero + 2, thr = zero + DEEP_T;
    const v4d dbig = zero + 0x1p500, dsmall = zero + 0x1p-512;
    const v4l lzero = {0, 0, 0, 0}, vlast = lzero + (r->n - 1), l512 = lzero + 512;
    const double *ZX = r->zx, *ZY = r->zy;
    int i = 0;
    for (; i + 4 * UV <= n; i += 4 * UV) {
        v4d dx[UV], dy[UV], cx[UV], cy[UV], f1[UV], f2[UV];
        v4d ddx[UV], ddy[UV], o1[UV], r2s[UV], d2s[UV];
        v4l m[UV], act[UV], res[UV], scm[UV], dex[UV], dexs[UV];
        int uni = (1 << UV) - 1, scl = 1;
        for (int j = 0; j < UV; j++) {
            for (int l = 0; l < 4; l++) cx[j][l] = x1 + (double)(u0 + i + 4 * j + l) * d;
            cy[j] = zero + y;
            dx[j] = cx[j]; dy[j] = cy[j];
            f1[j] = zero + s1; f2[j] = zero + s2;
            scm[j] = act[j] = lzero - 1;
            m[j] = lzero + 1;
            res[j] = lzero + INSIDE;
            ddx[j] = vone; ddy[j] = zero; o1[j] = vone; r2s[j] = d2s[j] = vone;
            dex[j] = dexs[j] = lzero;
        }
        for (int k = 0; k < maxit; k++) {
            v4l any = lzero;
            int anysc = 0;
            if (uni && k + 1 >= r->n) uni = 0; /* never read past the orbit */
            for (int j = 0; j < UV; j++) {
                v4d Zx, Zy;
                if (uni >> j & 1) { Zx = zero + ZX[k + 1]; Zy = zero + ZY[k + 1]; }
                else for (int l = 0; l < 4; l++) { Zx[l] = ZX[m[j][l]]; Zy[l] = ZY[m[j][l]]; }
                v4d rx = dx[j], ry = dy[j];
                if (scl) { rx = V4SEL(scm[j], dx[j] * f1[j] * f2[j], dx[j]); ry = V4SEL(scm[j], dy[j] * f1[j] * f2[j], dy[j]); }
                v4d zx = Zx + rx, zy = Zy + ry, r2 = zx * zx + zy * zy;
                v4l esc = act[j] & (r2 > four);
                if (V4ANY(esc)) {
                    res[j] = ((lzero + k) & esc) | (res[j] & ~esc);
                    if (de) {
                        r2s[j] = V4SEL(esc, r2, r2s[j]);
                        d2s[j] = V4SEL(esc, ddx[j] * ddx[j] + ddy[j] * ddy[j], d2s[j]);
                        dexs[j] = (dex[j] & esc) | (dexs[j] & ~esc);
                    }
                    act[j] &= ~esc;
                }
                v4l atlast = act[j] & (m[j] == vlast);
                if (scl) {
                    v4l sc = act[j] & scm[j];
                    if (V4ANY(sc)) {
                        v4d mx = V4ABS(rx), my = V4ABS(ry);
                        v4l sw = sc & ((V4SEL(mx > my, mx, my) > thr) | atlast);
                        if (V4ANY(sw)) {
                            dx[j] = V4SEL(sw, rx, dx[j]); dy[j] = V4SEL(sw, ry, dy[j]);
                            cx[j] = V4SEL(sw, cx[j] * f1[j] * f2[j], cx[j]);
                            cy[j] = V4SEL(sw, cy[j] * f1[j] * f2[j], cy[j]);
                            scm[j] &= ~sw;
                        }
                        anysc |= V4ANY(sc & ~sw);
                    }
                }
                v4l rb = act[j] & ~scm[j] & ((r2 < rx * rx + ry * ry) | atlast);
                if (V4ANY(rb)) {
                    dx[j] = V4SEL(rb, zx, dx[j]); dy[j] = V4SEL(rb, zy, dy[j]);
                    rx = V4SEL(rb, zx, rx); ry = V4SEL(rb, zy, ry);
                    Zx = V4SEL(rb, zero, Zx); Zy = V4SEL(rb, zero, Zy);
                    m[j] &= ~rb;
                    uni &= ~(1 << j);
                }
                if (de) {
                    v4d t = zx * ddx[j] - zy * ddy[j], u = zx * ddy[j] + zy * ddx[j];
                    ddx[j] = V4SEL(act[j], two * t + o1[j], ddx[j]);
                    ddy[j] = V4SEL(act[j], two * u, ddy[j]);
                    v4d mx = V4ABS(ddx[j]), my = V4ABS(ddy[j]);
                    v4l rs = act[j] & (V4SEL(mx > my, mx, my) > dbig);
                    if (V4ANY(rs)) {
                        ddx[j] = V4SEL(rs, ddx[j] * dsmall, ddx[j]);
                        ddy[j] = V4SEL(rs, ddy[j] * dsmall, ddy[j]);
                        o1[j] = V4SEL(rs, o1[j] * dsmall, o1[j]);
                        dex[j] += rs & l512;
                    }
                }
                /* dz = (2 Z + r) dz + dc */
                v4d ax = two * Zx + rx, ay = two * Zy + ry;
                v4d nx = ax * dx[j] - ay * dy[j] + cx[j], ny = ax * dy[j] + ay * dx[j] + cy[j];
                dx[j] = V4SEL(act[j], nx, dx[j]);
                dy[j] = V4SEL(act[j], ny, dy[j]);
                m[j] -= act[j];
                any |= act[j];
            }
            if (!V4ANY(any)) break;
            scl = anysc;
        }
        for (int j = 0; j < UV; j++)
            for (int l = 0; l < 4; l++) {
                int o = i + 4 * j + l;
                out[o] = (itype)res[j][l];
                if (de) w[o] = out[o] == INSIDE ? 0 :
                    de_weight(ldexp(0.5 * log(r2s[j][l]) * sqrt(r2s[j][l] / d2s[j][l]) * inv_thr, E - (int)dexs[j][l]));
            }
    }
    if (i < n) row_deep_scalar(r, E, x1, d, u0 + i, n - i, y, maxit, out + i, w ? w + i : NULL, inv_thr);
}

#ifdef MANDEL_X86
#define TGT_V4 TGT_AVX2
#else
#define TGT_V4
#endif
TGT_V4 static void row_deep_v4(const ref_t *r, int E, double x1, double d, long u0, int n, double y,
                               int maxit, itype *out, uint8_t *w, double inv_thr)
{
    if (w) row_deep_v4_impl(r, E, x1, d, u0, n, y, maxit, out, w, inv_thr, 1);
    else row_deep_v4_impl(r, E, x1, d, u0, n, y, maxit, out, NULL, inv_thr, 0);
}
#endif

static inline rowpfn_t pick_rowpfn(void)
{
    switch (simd_level()) {
#ifdef MANDEL_X86
    case SIMD_AVX512: return row_deep_avx512;
    case SIMD_AVX2:   return row_deep_v4;
#endif
#ifdef MANDEL_NEON
    case SIMD_NEON:   return row_deep_v4;
#endif
    }
    return row_deep_scalar;
}

/* ------------------------------------------------------------------ */
/* choosing the reference                                               */
/*
 * Pixels that live longer than the reference rebase at its end and then go
 * on without its help, losing precision.  So the reference should not escape
 * before the pixels do.  The first candidate is the hint (if any, and in
 * the view) or the view centre.  If it escapes before maxit, a grid of
 * probe pixels is iterated (with perturbation, cheap) and the one with the
 * highest count becomes the next candidate, a few times, each time probing
 * a smaller area around the best point.
 *
 * A reference is kept for following views while it lies within about a
 * view of them, has the precision and iterations they need, and either
 * outlives maxit or was chosen for a view of about the same place and size.
 */
typedef struct {
    ref_t r[3];
    int cur, have;        /* r[cur] is the current reference */
    hp_t sx, sy;          /* centre, scaled pixel and size of the view it */
    double sd;            /* was chosen for */
    int sw, sh;
} refcache_t;

#define PROBE_G 32
#define PROBE_ROUNDS 4

static const ref_t *ref_get(refcache_t *rc, hp_t cx, hp_t cy, double ds, int w, int h, int E,
                            int maxit, const hp_t *hint, int (*cancel)(void *), void *arg)
{
    int nl = 1 + (E + 64 + 63) / 64;
    if (nl > HP_N) nl = HP_N;
    if (nl < 2) nl = 2;
    if (rc->have) {
        const ref_t *r = &rc->r[rc->cur];
        int good = ref_life(r) >= maxit;
        int same = fabs(log2(rc->sd) - log2(ds)) <= 2 && fabs(hp_diff(cx, rc->sx)) <= rc->sw * rc->sd / 2 &&
                   fabs(hp_diff(cy, rc->sy)) <= rc->sh * rc->sd / 2;
        if (r->nl >= nl && (r->maxit >= maxit || r->escaped) &&
            fabs(hp_diff(r->cx, cx)) <= w * ds && fabs(hp_diff(r->cy, cy)) <= h * ds && (good || same))
            return r;
    }
    /* some headroom, so that the next views can keep it (the orbit takes 16
       bytes per iteration: at most a million more) */
    int cnl = nl + 1 > HP_N ? HP_N : nl + 1;
    long cm = (long)maxit + (maxit < (1 << 20) ? maxit : (1 << 20));
    int cmax = cm < MAXIT_MAX ? (int)cm : MAXIT_MAX;
    int best = rc->have ? (rc->cur + 1) % 3 : 0, spare = rc->have ? (rc->cur + 2) % 3 : 1;
    hp_t px = cx, py = cy;
    if (hint && fabs(hp_diff(hint[0], cx)) <= w * ds / 2 && fabs(hp_diff(hint[1], cy)) <= h * ds / 2) {
        px = hint[0]; py = hint[1];
    }
    if (!ref_compute(&rc->r[best], px, py, cnl, cmax, cancel, arg)) return NULL;
    rowpfn_t rowp = pick_rowpfn();
    double bw = w * ds, bh = h * ds;   /* probe area (scaled), around (bx, by) */
    hp_t bx = cx, by = cy;
    itype *cnt = xmalloc(sizeof(itype) * PROBE_G * PROBE_G);
    for (int round = 0; round < PROBE_ROUNDS && ref_life(&rc->r[best]) < maxit; round++) {
        const ref_t *r = &rc->r[best];
        const double f = ldexp(1, E - DSH);  /* scaled -> 2^E units */
        double ox = hp_to_d(hp_sub(bx, r->cx), E), oy = hp_to_d(hp_sub(by, r->cy), E);
        double stx = bw / PROBE_G * f, sty = bh / PROBE_G * f, c0 = (PROBE_G - 1) / 2.0;
#pragma omp parallel for schedule(dynamic, 1)
        for (int g = 0; g < PROBE_G; g++)
            rowp(r, E, ox - c0 * stx, stx, 0, PROBE_G, oy + (g - c0) * sty, maxit, cnt + g * PROBE_G, NULL, 0);
        if (cancel && cancel(arg)) { free(cnt); return NULL; }
        int bi = -1;
        double bdist = 0;
        for (int k = 0; k < PROBE_G * PROBE_G; k++) {
            double gx = k % PROBE_G - c0, gy = k / PROBE_G - c0, dist = gx * gx + gy * gy;
            if (bi < 0 || cnt[k] > cnt[bi] || (cnt[k] == cnt[bi] && dist < bdist)) { bi = k; bdist = dist; }
        }
        if (cnt[bi] != INSIDE && (long)cnt[bi] <= ref_life(r)) break; /* nothing outlives it */
        double dx = ox + (bi % PROBE_G - c0) * stx, dy = oy + (bi / PROBE_G - c0) * sty;
        hp_t nx = hp_addd(r->cx, dx, E), ny = hp_addd(r->cy, dy, E);
        if (!ref_compute(&rc->r[spare], nx, ny, cnl, cmax, cancel, arg)) { free(cnt); return NULL; }
        if (ref_life(&rc->r[spare]) > ref_life(r)) { int t = best; best = spare; spare = t; }
        bx = nx; by = ny; bw /= 2; bh /= 2;
    }
    free(cnt);
    rc->cur = best; rc->have = 1;
    rc->sx = cx; rc->sy = cy; rc->sd = ds; rc->sw = w; rc->sh = h;
    return &rc->r[best];
}

/* ------------------------------------------------------------------ */
/* frames: the rows of one view, plain or perturbation kernels          */

typedef struct {
    int deep;            /* perturbation kernels */
    int de;              /* distance-estimate weights are computed */
    int maxit;
    double ysign;        /* +1: row r at yt - r d (imaginary axis up), -1: yt + r d */
    /* plain */
    rowfn_t rowfn;
    rowdefn_t rowde;
    hp_t yt;
    double ds, x1, dt, inv_thr;
    /* perturbation */
    rowpfn_t rowp;
    const ref_t *ref;
    int E;
    double x1e, de_, y0e, inv_thre;
} frame_t;

/* is a view with scaled pixel size d around a point of size mag deep? */
static inline int view_deep(int prec, double d, double mag)
{
    /* d > 0: mandel_sdl's render thread may see an all-zero view before the first request */
    return prec == PREC_DOUBLE && d > 0 && isfinite(d) && log2(d) - DSH < log2(mag) - DEEP_FROM;
}

/* centre of a w x h view and the magnitude used for the precision limits */
static MAYBE_UNUSED void view_centre(const view_t *v, int w, int h, int ysign, hp_t *cx, hp_t *cy, double *mag)
{
    *cx = hp_addd(v->xl, v->d * (w - 1) / 2.0, DSH);
    *cy = hp_addd(v->yt, -ysign * v->d * (h - 1) / 2.0, DSH);
    if (mag) *mag = fmax(1.0, fmax(fabs(hp_to_d(*cx, 0)), fabs(hp_to_d(*cy, 0))));
}

/* set up view v (w x h pixels, row direction ysign) for frame_row; shade:
   compute distance weights for a threshold of de_pix pixels.  rc keeps the
   reference between frames; hint: optional preferred reference point (two
   numbers).  Returns 0 if cancel() said so while computing the reference. */
static int frame_init(frame_t *f, const view_t *v, int w, int h, int ysign, int maxit, int prec,
                      int shade, double de_pix, refcache_t *rc, const hp_t *hint,
                      int (*cancel)(void *), void *arg)
{
    hp_t cx, cy;
    double mag;
    memset(f, 0, sizeof *f);
    view_centre(v, w, h, ysign, &cx, &cy, &mag);
    f->maxit = maxit;
    f->ysign = ysign;
    f->deep = view_deep(prec, v->d, mag);
    if (!f->deep) {
        f->rowfn = pick_rowfn(prec);
        f->rowde = shade ? pick_rowdefn(prec) : NULL;
        f->de = f->rowde != NULL;
        f->yt = v->yt; f->ds = v->d;
        f->x1 = hp_to_d(v->xl, 0);
        f->dt = ldexp(v->d, -DSH);
        f->inv_thr = 1.0 / (de_pix * f->dt);
        return 1;
    }
    f->E = DSH - ilogb(v->d);   /* a pixel is 1..2 in 2^E units */
    f->ref = ref_get(rc, cx, cy, v->d, w, h, f->E, maxit, hint, cancel, arg);
    if (!f->ref) return 0;
    f->rowp = pick_rowpfn();
    f->de = shade;
    f->de_ = ldexp(v->d, f->E - DSH);
    f->x1e = hp_to_d(hp_sub(v->xl, f->ref->cx), f->E);
    f->y0e = hp_to_d(hp_sub(v->yt, f->ref->cy), f->E);
    f->inv_thre = 1.0 / (de_pix * f->de_);
    return 1;
}

/* pixels u0..u0+n-1 of row `row`; wt: distance weights if f->de */
static void frame_row(const frame_t *f, long row, long u0, int n, itype *out, uint8_t *wt)
{
    if (f->deep) {
        double y = f->y0e - f->ysign * (double)row * f->de_;
        f->rowp(f->ref, f->E, f->x1e, f->de_, u0, n, y, f->maxit, out, f->de ? wt : NULL, f->inv_thre);
        return;
    }
    double y = hp_to_d(hp_addd(f->yt, -f->ysign * (double)row * f->ds, DSH), 0);
    if (f->rowde) f->rowde(f->x1, f->dt, u0, n, y, f->maxit, out, wt, f->inv_thr);
    else f->rowfn(f->x1, f->dt, u0, n, y, f->maxit, out);
}

/* one line about the kernels a frame uses */
static MAYBE_UNUSED void frame_desc(char *buf, size_t bn, const frame_t *f)
{
    if (!f->deep) { snprintf(buf, bn, "plain"); return; }
    const ref_t *r = f->ref;
    char life[32];
    if (ref_life(r) == INT_MAX || ref_life(r) >= f->maxit) snprintf(life, sizeof life, "outlives maxit");
    else snprintf(life, sizeof life, "escapes at %d", ref_life(r));
    snprintf(buf, bn, "perturbation, reference %d bits (%s)", 64 * (r->nl - 1), life);
}

#endif
