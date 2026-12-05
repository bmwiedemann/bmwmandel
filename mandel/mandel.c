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
 * mandel.c - fast re-implementation of the 1998/2007 Fractal.java / fractal.c
 * Mandelbrot renderer (same iteration, same UColor palette), with
 * supersampling + ImageMagick-style downscaling, cropping and PNG output.
 *
 * Iteration (identical to Fractal.java / fractal.c, IEEE double, no FMA):
 *     n = 0; z = c
 *     while n < maxit:  if zx^2+zy^2 > 4: escaped with n;  n++; z = z^2 + c
 * Color: UColor.getColorInt(hue0 + n*hstep, dark, bright), inside = black.
 *
 * Geometry: the canvas is W x H output pixels (--size), centred on --x/--y
 * and --width wide, with the imaginary axis up -- the same parameters as
 * mandel_sdl, so its `p`/`s` output works for both.  --x/--y may have any
 * number of digits (2048-bit fixed point, see mandel_deep.h); from about
 * 1e-13 relative pixel size on, double iteration uses perturbation.
 * Output pixel (i,j) is at
 *     x = cx + (i - W/2)*d,  y = cy - (j - H/2)*d,   d = width/W
 * like the screen pixels of mandel_sdl.  It is rendered as (W*ss) x (H*ss)
 * samples, sample (u,v) at x = x1 + u*ds and y = y1 + (SH-1-v)*ds (ds = d/ss),
 * x1/y1 chosen so that each output pixel is centred on its samples.  --y-down
 * (and the presets) instead put row 0 at the bottom in math terms, as
 * fractal.c did (sample row v at y1 + v*ds: the complex conjugate of the
 * normal view); the presets give x1/y1 directly, so the 2007 images are
 * reproduced bit for bit.  The samples are then reduced by factor ss with a
 * resize filter (box / lanczos / mitchell), and finally cropped.
 *
 * Reverse-engineered from the 2007 PNGs (see README.md):
 *   - both: 9000x9000 canvas rendered at 18000x18000 (ss=2), maxit=30000,
 *     hue = 1000 + 70*n, then ImageMagick "-resize 9000x9000" (Lanczos, Q16)
 *     and a crop
 *   - fractal.png: x1=-2, y1=-1.5, span 3, bright=205, crop 9000x7000+0+1000
 *   - fractal-07518+01441.png: fractal.c main() region x1=-0.7518, y1=0.1441,
 *     span 0.0154, bright=255, crop 6750x9000+1350+0 (Makefile comment)
 *   - iteration ran on the x87 FPU (80-bit): --x87 reproduces it best
 */
#define _GNU_SOURCE
#include <math.h>
#include <png.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>
#ifdef _OPENMP
#include <omp.h>
#endif

#include "mandel_deep.h"

/* ------------------------------------------------------------------ */
/* resize filters (ImageMagick semantics)                              */

enum { F_BOX, F_LANCZOS, F_MITCHELL, F_TRIANGLE };

static double sinc(double x) { if (x == 0) return 1; x *= M_PI; return sin(x) / x; }

static double filt(int f, double x, double *support)
{
    x = fabs(x);
    switch (f) {
    case F_BOX: *support = 0.5; return x <= 0.5; /* make_weights uses plain box weights */
    case F_TRIANGLE: *support = 1; return x < 1 ? 1 - x : 0;
    case F_LANCZOS: *support = 3; return x < 3 ? sinc(x) * sinc(x / 3) : 0;
    case F_MITCHELL: {
        *support = 2;
        const double B = 1.0 / 3, C = 1.0 / 3;
        if (x < 1) return ((12 - 9 * B - 6 * C) * x * x * x + (-18 + 12 * B + 6 * C) * x * x + (6 - 2 * B)) / 6;
        if (x < 2) return ((-B - 6 * C) * x * x * x + (6 * B + 30 * C) * x * x + (-12 * B - 48 * C) * x + (8 * B + 24 * C)) / 6;
        return 0;
    }
    }
    return 0;
}

typedef struct { long start; int count; float *w; } wspan;

/* weights for output pixels [o0, o0+no) of a 1-D downscale by integer factor ss,
   source indices clamped to [0, nsrc) (weights renormalised at the border) */
static wspan *make_weights(int f, int ss, long o0, int no, long nsrc, long *smin, long *smax)
{
    double support;
    filt(f, 0, &support);
    double sup = support * ss; /* filter is stretched by the scale factor */
    wspan *ws = xcalloc(no, sizeof *ws);
    *smin = nsrc; *smax = -1;
    for (int j = 0; j < no; j++) {
        double center = (o0 + j + 0.5) * ss;
        long a = (long)floor(center - sup + 0.5), b = (long)ceil(center + sup - 0.5);
        if (f == F_BOX) { a = (o0 + j) * ss; b = a + ss - 1; }
        if (a < 0) a = 0;
        if (b > nsrc - 1) b = nsrc - 1;
        ws[j].start = a; ws[j].count = (int)(b - a + 1);
        ws[j].w = xmalloc(sizeof(float) * ws[j].count);
        double sum = 0, tmp[ws[j].count];
        for (long u = a; u <= b; u++) {
            double s;
            double w = (f == F_BOX) ? 1.0 : filt(f, ((u + 0.5) - center) / ss, &s);
            tmp[u - a] = w; sum += w;
        }
        for (int k = 0; k < ws[j].count; k++) ws[j].w[k] = (float)(tmp[k] / sum);
        if (a < *smin) *smin = a;
        if (b > *smax) *smax = b;
    }
    return ws;
}

/* ------------------------------------------------------------------ */

static double now(void)
{
    struct timespec t;
    clock_gettime(CLOCK_MONOTONIC, &t);
    return t.tv_sec + 1e-9 * t.tv_nsec;
}

static void usage(void)
{
    fprintf(stderr,
        "usage: mandel [options] -o out.png\n"
        "  --preset NAME       full     : fractal.png (9000x7000, x -2..1)\n"
        "                      07518+01441 : fractal-07518+01441.png (6750x9000)\n"
        "  --x X --y Y         centre of the canvas (default -0.5 0)\n"
        "  --width S           complex width of the canvas (height = S*H/W; default 3),\n"
        "                      down to about 1e-590 (deep zoom: perturbation)\n"
        "  --size WxH          canvas size in output pixels (default 1000x1000)\n"
        "  --crop WxH+X+Y      output only this part of the canvas\n"
        "  --ss K              supersampling factor (render K*W x K*H, then reduce)\n"
        "  --filter F          box|lanczos|mitchell|triangle (default lanczos)\n"
        "  --resize M          im: emulate ImageMagick 6 Q16 -resize (vertical pass\n"
        "                      first, intermediate clamped/rounded to 16 bit, final\n"
        "                      Q16->8 bit truncation; default), exact: float, rounded\n"
        "  --iter N            max iterations (up to 2147483645, default 1000)\n"
        "  --hue0 H --hstep S  hue = H + n*S (default 1000, 70)\n"
        "  --bright B --dark D UColor parameters (default 255 255)\n"
        "  --y-down            imaginary axis down, as fractal.c (the presets set it)\n"
        "  --x87               80-bit long double scalar iteration (slow; mimics the\n"
        "                      2007 i686 build -- presets enable it)\n"
        "  --double            IEEE double iteration, SIMD (fast; default)\n"
        "  --float             32-bit float iteration (faster, less exact)\n"
        "  --shade M           off|dark|light: fade samples closer to the set than\n"
        "                      --de-px output pixels to black/white, using a distance\n"
        "                      estimate (default off; not with --float)\n"
        "  --de-px F           distance threshold in output pixels (default 1)\n"
        "  --no-cardioid       don't skip main cardioid / period-2 bulb\n"
        "  --iter-double L --iter-max N --zoom PCT   accepted and ignored (mandel_sdl\n"
        "                      options),\n"
        "                      so its printed parameters work here unchanged\n"
        "  -o FILE             .png or .ppm output\n");
    exit(1);
}

int main(int argc, char **argv)
{
    hp_t cx = hp_from_d(-0.5, 0), cy = hp_from_d(0, 0);
    double span = ldexp(3, DSH), x1 = 0, y1 = 0;   /* span: scaled by 2^DSH */
    int corner = 0;   /* x1/y1 given (by a preset), unless --x/--y/--width follow */
    long W = 1000, H = 1000, cw = -1, ch = -1, cx0 = 0, cy0 = 0;
    int ss = 1, f = F_LANCZOS, maxit = 1000, hue0 = 1000, hstep = 70, bright = 255, dark = 255;
    int ydown = 0, fl32 = 0, x87 = 0, im = 1, shade = 0;
    double de_px = 1.0;
    const char *outname = NULL;

    /* a preset sets everything, so apply it first: the other options then
       modify it regardless of their position on the command line */
    for (int i = 1; i < argc; i++) {
        if (strcmp(argv[i], "--preset")) continue;
        if (i + 1 >= argc) usage();
        const char *p = argv[i + 1];
        {
            if (!strcmp(p, "full")) {
                /* fractal.png: 9000x9000 canvas over [-2,1]^2-ish, cropped to 9000x7000 */
                x1 = -2; y1 = -1.5; span = ldexp(3, DSH); W = H = 9000; cw = 9000; ch = 7000; cx0 = 0; cy0 = 1000;
                maxit = 30000; bright = 205; ss = 2; f = F_LANCZOS; im = 1; x87 = 1;
                corner = ydown = 1;
            } else if (!strcmp(p, "07518+01441")) {
                /* fractal.c main(): s=0.0154, x1=-0.7518, y1=0.1441; Makefile:
                   resize 9000x9000 -crop 6750x9000+1350+0 */
                x1 = -0.7518; y1 = 0.1441; span = ldexp(0.0154, DSH); W = H = 9000; cw = 6750; ch = 9000; cx0 = 1350; cy0 = 0;
                maxit = 30000; bright = 255; ss = 2; f = F_LANCZOS; im = 1; x87 = 1;
                corner = ydown = 1;
            } else usage();
            /* the same view as a centre, for --x/--y/--width modifying it */
            cx = hp_addd(hp_from_d(x1, 0), span / 2, DSH);
            cy = hp_addd(hp_from_d(y1, 0), span * H / W / 2, DSH);
        }
    }

    for (int i = 1; i < argc; i++) {
        const char *a = argv[i];
#define ARG (i + 1 < argc ? argv[++i] : (usage(), ""))
        char tail;
        if (!strcmp(a, "--preset")) (void)ARG; /* applied above */
        else if (!strcmp(a, "--x")) { cx = arg_hp(a, ARG); corner = 0; }
        else if (!strcmp(a, "--y")) { cy = arg_hp(a, ARG); corner = 0; }
        else if (!strcmp(a, "--width")) { span = arg_width(a, ARG); corner = 0; }
        else if (!strcmp(a, "--iter-double") || !strcmp(a, "--iter-max") || !strcmp(a, "--zoom")) (void)ARG;
        else if (!strcmp(a, "--size")) {
            if (sscanf(ARG, "%ldx%ld%c", &W, &H, &tail) != 2 || W < 1 || H < 1 || W > 1000000 || H > 1000000) {
                fprintf(stderr, "--size: expected WxH, 1..1000000\n"); return 1;
            }
        }
        else if (!strcmp(a, "--crop")) {
            if (sscanf(ARG, "%ldx%ld+%ld+%ld%c", &cw, &ch, &cx0, &cy0, &tail) != 4 || cw < 1 || ch < 1 || cx0 < 0 || cy0 < 0) {
                fprintf(stderr, "--crop: expected WxH+X+Y with W,H >= 1 and X,Y >= 0\n"); return 1;
            }
        }
        else if (!strcmp(a, "--ss")) ss = (int)arg_long(a, ARG, 1, 64);
        else if (!strcmp(a, "--filter")) {
            const char *p = ARG;
            f = !strcmp(p, "box") ? F_BOX : !strcmp(p, "lanczos") ? F_LANCZOS
              : !strcmp(p, "mitchell") ? F_MITCHELL : !strcmp(p, "triangle") ? F_TRIANGLE : (usage(), 0);
        }
        else if (!strcmp(a, "--iter")) maxit = (int)arg_long(a, ARG, 1, MAXIT_MAX);
        else if (!strcmp(a, "--hue0")) hue0 = (int)arg_long(a, ARG, -1000000000, 1000000000);
        else if (!strcmp(a, "--hstep")) hstep = (int)arg_long(a, ARG, -1000000, 1000000);
        else if (!strcmp(a, "--bright")) bright = (int)arg_long(a, ARG, 0, 255);
        else if (!strcmp(a, "--dark")) dark = (int)arg_long(a, ARG, 0, 255);
        else if (!strcmp(a, "--y-down")) ydown = 1;
        else if (!strcmp(a, "--float")) { fl32 = 1; x87 = 0; }
        else if (!strcmp(a, "--shade")) {
            const char *p = ARG;
            shade = !strcmp(p, "off") ? 0 : !strcmp(p, "dark") ? 1 : !strcmp(p, "light") ? 2 : (usage(), 0);
        }
        else if (!strcmp(a, "--de-px")) de_px = arg_double(a, ARG);
        else if (!strcmp(a, "--x87")) { x87 = 1; fl32 = 0; }
        else if (!strcmp(a, "--double")) x87 = fl32 = 0;
        else if (!strcmp(a, "--no-cardioid")) use_cardioid = 0;
        else if (!strcmp(a, "--resize")) {
            const char *p = ARG;
            im = !strcmp(p, "im") ? 1 : !strcmp(p, "exact") ? 0 : (usage(), 0);
        }
        else if (!strcmp(a, "-o")) outname = ARG;
        else usage();
    }
    if (!outname) usage();
    if (!(de_px > 0)) { fprintf(stderr, "--de-px must be > 0\n"); return 1; }
    if (!(span > 0)) { fprintf(stderr, "--width must be > 0\n"); return 1; }
    if (shade && fl32) { fprintf(stderr, "--shade needs --double or --x87\n"); return 1; }
    if (cw < 0) { cw = W; ch = H; cx0 = cy0 = 0; }
    if (cx0 < 0 || cy0 < 0 || cx0 + cw > W || cy0 + ch > H) { fprintf(stderr, "crop outside canvas\n"); return 1; }

    long SW = W * ss, SH = H * ss;
    double d = span / (double)SW;   /* sample spacing, scaled */
    if (!(log2(d) - DSH >= -DEEP_MAX_E)) {
        fprintf(stderr, "--width: too deep, samples must be larger than 2^-%d\n", DEEP_MAX_E); return 1;
    }
    /* the sample grid as a view: sample row v at yt - ysign * v * d */
    view_t v;
    int ysign = ydown ? -1 : 1;
    v.d = d;
    if (!corner) {
        /* output pixel centres where mandel_sdl has its screen pixels (same
           expressions, so with --ss 1 the samples are the same numbers) */
        double dp = span / W, c = (ss - 1) / 2.0;
        v.xl = hp_addd(hp_addd(cx, -dp * W / 2, DSH), -c * d, DSH);
        v.yt = ydown ? hp_addd(hp_addd(cy, -dp * H / 2, DSH), -c * d, DSH)
                     : hp_addd(hp_addd(cy, dp * H / 2, DSH), c * d, DSH);
    } else {
        v.xl = hp_from_d(x1, 0);
        v.yt = ydown ? hp_from_d(y1, 0) : hp_addd(hp_from_d(y1, 0), ((double)SH - 1) * d, DSH);
    }

    /* which samples are needed for the cropped output */
    long ux0, ux1, vy0, vy1;
    wspan *wx = make_weights(f, ss, cx0, (int)cw, SW, &ux0, &ux1);
    wspan *wy = make_weights(f, ss, cy0, (int)ch, SH, &vy0, &vy1);
    long RW = ux1 - ux0 + 1, RH = vy1 - vy0 + 1;
    fprintf(stderr, "canvas %ldx%ld, ss=%d -> %ldx%ld samples (%.3g Msamples), maxit=%d, %s%s%s\n",
            W, H, ss, RW, RH, RW * RH / 1e6, maxit, x87 ? "x87" : fl32 ? "float" : "double",
            x87 ? "" : " ", x87 ? "" : simd_name());

    itype *it = xmalloc(sizeof(itype) * RW * RH);

    double t0 = now();
    static refcache_t rc;
    frame_t fr;
    /* threshold in output pixels = de_px * ss samples */
    frame_init(&fr, &v, (int)SW, (int)SH, ysign, maxit, x87 ? PREC_X87 : fl32 ? PREC_FLOAT : PREC_DOUBLE,
               shade, de_px * ss, &rc, NULL, NULL, NULL);
    if (fr.deep) {
        char desc[160];
        frame_desc(desc, sizeof desc, &fr);
        fprintf(stderr, "  %s, %.2fs\n", desc, now() - t0);
    }
    uint8_t *dew = fr.de ? xmalloc((size_t)RW * RH) : NULL; /* distance weights */

    long done = 0;
#pragma omp parallel for schedule(dynamic, 1)
    for (long r = 0; r < RH; r++) {
        frame_row(&fr, vy0 + r, ux0, (int)RW, it + r * RW, dew ? dew + r * RW : NULL);
        long dn;
#pragma omp atomic capture
        dn = ++done;
        if (dn % 256 == 0 || dn == RH)
            fprintf(stderr, "\r  rows %ld/%ld  %.1fs", dn, RH, now() - t0);
    }
    fprintf(stderr, "\n  iteration done in %.2fs\n", now() - t0);

    /* palette: one period of colours (palette_t), as floats; entry `period`
       is black, for counts >= maxit */
    palette_t pt;
    palette_init(&pt, hue0, hstep, dark, bright, maxit);
    const unsigned per = pt.period;
    float (*pal)[3] = xmalloc(sizeof(float[3]) * (per + 1));
    for (unsigned n = 0; n <= per; n++) {
        uint32_t c = n == per ? 0 : pt.c[n];
        pal[n][0] = (float)(c >> 16); pal[n][1] = (float)((c >> 8) & 255); pal[n][2] = (float)(c & 255);
    }
#define PAL(n) pal[(n) >= (itype)maxit ? per : (n) % per]

    /* downscale: vertical pass into a row buffer, then horizontal */
    uint8_t *img = xmalloc((size_t)3 * cw * ch);
#pragma omp parallel
    {
        float *colbuf = xmalloc(sizeof(float) * 3 * RW);
#pragma omp for schedule(dynamic, 4)
        for (long j = 0; j < ch; j++) {
            memset(colbuf, 0, sizeof(float) * 3 * RW);
            for (int k = 0; k < wy[j].count; k++) {
                const itype *src = it + (wy[j].start + k - vy0) * RW;
                float w = wy[j].w[k];
                if (dew) { /* shade by distance estimate (inside stays black) */
                    const uint8_t *sw = dew + (wy[j].start + k - vy0) * RW;
                    for (long u = 0; u < RW; u++) {
                        const float *p = PAL(src[u]);
                        float a = src[u] >= (itype)maxit ? 1.0f : sw[u] * (1.0f / 255);
                        float add = shade == 2 && src[u] < (itype)maxit ? 255 * (1 - a) : 0;
                        colbuf[3 * u] += w * (p[0] * a + add);
                        colbuf[3 * u + 1] += w * (p[1] * a + add);
                        colbuf[3 * u + 2] += w * (p[2] * a + add);
                    }
                    continue;
                }
                for (long u = 0; u < RW; u++) {
                    const float *p = PAL(src[u]);
                    colbuf[3 * u] += w * p[0];
                    colbuf[3 * u + 1] += w * p[1];
                    colbuf[3 * u + 2] += w * p[2];
                }
            }
            if (im) { /* ImageMagick stores the vertically filtered intermediate
                         image as 16-bit Quantum: round + clamp (removes Lanczos overshoot) */
                for (long u = 0; u < 3 * RW; u++) {
                    float v = floorf(colbuf[u] * 257.0f + 0.5f);
                    colbuf[u] = (v < 0 ? 0 : v > 65535 ? 65535 : v) / 257.0f;
                }
            }
            uint8_t *o = img + 3 * cw * j;
            for (long i = 0; i < cw; i++) {
                float s[3] = {0, 0, 0};
                const float *cb = colbuf + 3 * (wx[i].start - ux0);
                for (int k = 0; k < wx[i].count; k++) {
                    float w = wx[i].w[k];
                    s[0] += w * cb[3 * k]; s[1] += w * cb[3 * k + 1]; s[2] += w * cb[3 * k + 2];
                }
                if (im) { /* Q16 result, then truncating Q16 -> 8 bit */
                    for (int c = 0; c < 3; c++) {
                        float q = floorf(s[c] * 257.0f + 0.5f);
                        q = q < 0 ? 0 : q > 65535 ? 65535 : q;
                        o[3 * i + c] = (uint8_t)((long)q / 257);
                    }
                    continue;
                }
                for (int c = 0; c < 3; c++) {
                    float x = floorf(s[c] + 0.5f);
                    o[3 * i + c] = (uint8_t)(x < 0 ? 0 : x > 255 ? 255 : x);
                }
            }
        }
        free(colbuf);
    }
    free(it); free(dew);

    /* write */
    FILE *fp = fopen(outname, "wb");
    if (!fp) { perror(outname); return 1; }
    size_t L = strlen(outname);
    if (L > 4 && !strcmp(outname + L - 4, ".ppm")) {
        fprintf(fp, "P6\n%ld %ld\n255\n", cw, ch);
        fwrite(img, 3, cw * ch, fp);
    } else {
        png_structp png = png_create_write_struct(PNG_LIBPNG_VER_STRING, NULL, NULL, NULL);
        png_infop info = png ? png_create_info_struct(png) : NULL;
        if (!info) { fprintf(stderr, "libpng init failed\n"); return 1; }
        if (setjmp(png_jmpbuf(png))) { fprintf(stderr, "png error\n"); return 1; }
        png_init_io(png, fp);
        png_set_compression_level(png, 6);
        png_set_IHDR(png, info, (png_uint_32)cw, (png_uint_32)ch, 8, PNG_COLOR_TYPE_RGB, PNG_INTERLACE_NONE,
                     PNG_COMPRESSION_TYPE_DEFAULT, PNG_FILTER_TYPE_DEFAULT);
        png_write_info(png, info);
        for (long j = 0; j < ch; j++) png_write_row(png, img + 3 * cw * j);
        png_write_end(png, NULL);
        png_destroy_write_struct(&png, &info);
    }
    fclose(fp);
    fprintf(stderr, "wrote %s (%ldx%ld) total %.2fs\n", outname, cw, ch, now() - t0);
    return 0;
}
