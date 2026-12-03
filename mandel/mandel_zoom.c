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
 * mandel_zoom.c - render a video zooming smoothly from the overview (the home
 * view of mandel_sdl) into the point --x/--y, down to --depth percent (default
 * 90) of the deepest zoom double precision resolves, or to --width.
 *
 * It takes the view parameters of mandel and mandel_sdl, so the line their
 * `p`/`s` print gives a zoom into that view.  Every frame is rendered in full
 * (no interpolation between keyframes), optionally supersampled (--ss), and
 * piped as raw RGB into ffmpeg, encoded with a royalty-free codec by default
 * (AV1, or VP9 / animated WebP; H.264 on request); "-o -" writes a PPM stream
 * to stdout instead.
 *
 * Zoom: the level s = log2(d0/d) (d: complex units per pixel, d0 that of the
 * overview) rises at constant speed, easing in and out over --ease seconds at
 * both ends, so every second zooms by the same factor.  The centre moves
 * from the overview's to the target so that the target's offset from the
 * screen centre, in pixels, halves with every level: it drifts to the middle
 * during the first few levels and stays there.
 *
 * The iteration count follows the zoom as in mandel_sdl: --iter at the
 * overview, doubling every --iter-double levels, capped at 65534.
 */
#define _GNU_SOURCE
#include <errno.h>
#include <math.h>
#include <signal.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <strings.h>
#include <sys/wait.h>
#include <time.h>
#include <unistd.h>
#ifdef _OPENMP
#include <omp.h>
#endif

#include "mandel_core.h"

enum { SHADE_OFF, SHADE_DARK, SHADE_LIGHT };

static double now(void)
{
    struct timespec t;
    clock_gettime(CLOCK_MONOTONIC, &t);
    return t.tv_sec + 1e-9 * t.tv_nsec;
}

static void usage(void)
{
    fprintf(stderr,
        "usage: mandel_zoom --x X --y Y [options] -o out.webm\n"
        "  --x X --y Y         the point to zoom into (ends at the screen centre)\n"
        "  --depth PCT         final zoom in percent of the deepest that double\n"
        "                      precision resolves, in zoom levels (default 90)\n"
        "  --width S           final complex width instead of --depth\n"
        "  --size WxH          frame size (default 1920x1080)\n"
        "  --fps F             frames per second (default 30)\n"
        "  --duration T        seconds (default 30)\n"
        "  --ease T            seconds to speed up and slow down at both ends\n"
        "                      (default 1, 0 = constant speed)\n"
        "  --ss K              supersampling, K x K samples per pixel (default 1;\n"
        "                      2 reduces the shimmer of fine detail, 4x the time)\n"
        "  --iter N            max iterations at the overview (default 1000)\n"
        "  --iter-double L     ... doubling every L zoom levels (default 7, 0 =\n"
        "                      fixed); capped at 65534\n"
        "  --shade M           dark|light|off: fade pixels closer to the set than\n"
        "                      --de-px pixels to black/white (default light)\n"
        "  --de-px F           distance threshold in pixels (default 1)\n"
        "  --hue0 H --hstep S --bright B --dark D   palette (default 1000 70 255 255)\n"
        "  --codec C           av1 (SVT-AV1, default) | vp9 | webp (animated, the\n"
        "                      default for a .webp file) | h264; the container\n"
        "                      follows the file name: .webm .mkv .mp4 .webp\n"
        "  --q N               quality: crf for av1/vp9 (0..63, default 30/31) and\n"
        "                      h264 (0..51, default 18), lower is better; for webp\n"
        "                      0..100, higher is better (default 80)\n"
        "  -o FILE             video file, encoded by ffmpeg; - for a PPM stream on\n"
        "                      stdout\n"
        "--double and --zoom are accepted and ignored, so the parameters mandel_sdl\n"
        "prints work here (their --width sets the final view).\n");
    exit(1);
}

enum { C_AV1, C_VP9, C_WEBP, C_H264 };

static int ends_with(const char *s, const char *suf)
{
    size_t n = strlen(s), m = strlen(suf);
    return n >= m && !strcasecmp(s + n - m, suf);
}

/* ffmpeg reading raw RGB frames from a pipe; returns the write end */
static FILE *open_ffmpeg(const char *out, int W, int H, double fps, int codec, int q, pid_t *pid)
{
    int fd[2];
    if (pipe(fd)) { perror("pipe"); exit(1); }
    char size[32], rate[32], qs[16];
    snprintf(size, sizeof size, "%dx%d", W, H);
    snprintf(rate, sizeof rate, "%.17g", fps);
    const char *av[48];
    int n = 0;
    const char *head[] = { "ffmpeg", "-hide_banner", "-loglevel", "error", "-y", "-f", "rawvideo",
                           "-pix_fmt", "rgb24", "-s", size, "-r", rate, "-i", "-" };
    for (size_t i = 0; i < sizeof head / sizeof *head; i++) av[n++] = head[i];
    switch (codec) {
    case C_AV1:
        snprintf(qs, sizeof qs, "%d", q >= 0 ? q : 30);
        av[n++] = "-c:v"; av[n++] = "libsvtav1"; av[n++] = "-preset"; av[n++] = "6";
        av[n++] = "-crf"; av[n++] = qs; av[n++] = "-pix_fmt"; av[n++] = "yuv420p";
        break;
    case C_VP9:
        snprintf(qs, sizeof qs, "%d", q >= 0 ? q : 31);
        av[n++] = "-c:v"; av[n++] = "libvpx-vp9"; av[n++] = "-b:v"; av[n++] = "0";
        av[n++] = "-crf"; av[n++] = qs; av[n++] = "-row-mt"; av[n++] = "1";
        av[n++] = "-deadline"; av[n++] = "good"; av[n++] = "-cpu-used"; av[n++] = "2";
        av[n++] = "-pix_fmt"; av[n++] = "yuv420p";
        break;
    case C_WEBP:
        snprintf(qs, sizeof qs, "%d", q >= 0 ? q : 80);
        av[n++] = "-c:v"; av[n++] = "libwebp_anim"; av[n++] = "-quality"; av[n++] = qs;
        av[n++] = "-loop"; av[n++] = "0";
        break;
    default:
        snprintf(qs, sizeof qs, "%d", q >= 0 ? q : 18);
        av[n++] = "-c:v"; av[n++] = "libx264"; av[n++] = "-preset"; av[n++] = "slow";
        av[n++] = "-crf"; av[n++] = qs; av[n++] = "-pix_fmt"; av[n++] = "yuv420p";
        break;
    }
    if (ends_with(out, ".mp4") || ends_with(out, ".mov")) { av[n++] = "-movflags"; av[n++] = "+faststart"; }
    av[n++] = out;
    av[n] = NULL;
    *pid = fork();
    if (*pid < 0) { perror("fork"); exit(1); }
    if (*pid == 0) {
        dup2(fd[0], 0);
        close(fd[0]); close(fd[1]);
        setenv("SVT_LOG", "1", 0); /* SVT-AV1 logs on its own: errors only */
        execvp("ffmpeg", (char *const *)av);
        perror("ffmpeg");
        _exit(127);
    }
    close(fd[0]);
    FILE *f = fdopen(fd[1], "wb");
    if (!f) { perror("fdopen"); exit(1); }
    return f;
}

int main(int argc, char **argv)
{
    double tx = NAN, ty = NAN, end_width = 0, depth = 90, fps = 30, duration = 30, ease = 1;
    double iter_lv = 7, de_px = 1;
    int W = 1920, H = 1080, ss = 1, maxit0 = 1000, shade = SHADE_LIGHT, codec = -1, q = -1;
    int hue0 = 1000, hstep = 70, bright = 255, dark = 255;
    const char *outname = NULL;

    for (int i = 1; i < argc; i++) {
        const char *a = argv[i];
#define ARG (i + 1 < argc ? argv[++i] : (usage(), ""))
        char tail;
        if (!strcmp(a, "--x")) tx = arg_double(a, ARG);
        else if (!strcmp(a, "--y")) ty = arg_double(a, ARG);
        else if (!strcmp(a, "--width")) end_width = arg_double(a, ARG);
        else if (!strcmp(a, "--depth")) depth = arg_double(a, ARG);
        else if (!strcmp(a, "--size")) {
            if (sscanf(ARG, "%dx%d%c", &W, &H, &tail) != 2 || W < 2 || H < 2 || W > 16384 || H > 16384) {
                fprintf(stderr, "--size: expected WxH, 2..16384\n"); return 1;
            }
        }
        else if (!strcmp(a, "--fps")) fps = arg_double(a, ARG);
        else if (!strcmp(a, "--duration")) duration = arg_double(a, ARG);
        else if (!strcmp(a, "--ease")) ease = arg_double(a, ARG);
        else if (!strcmp(a, "--ss")) ss = (int)arg_long(a, ARG, 1, 16);
        else if (!strcmp(a, "--iter")) maxit0 = (int)arg_long(a, ARG, 1, INSIDE - 1);
        else if (!strcmp(a, "--iter-double")) iter_lv = arg_double(a, ARG);
        else if (!strcmp(a, "--shade")) {
            const char *p = ARG;
            shade = !strcmp(p, "off") ? SHADE_OFF : !strcmp(p, "dark") ? SHADE_DARK
                  : !strcmp(p, "light") ? SHADE_LIGHT : (usage(), 0);
        }
        else if (!strcmp(a, "--de-px")) de_px = arg_double(a, ARG);
        else if (!strcmp(a, "--hue0")) hue0 = (int)arg_long(a, ARG, -1000000000, 1000000000);
        else if (!strcmp(a, "--hstep")) hstep = (int)arg_long(a, ARG, -1000000, 1000000);
        else if (!strcmp(a, "--bright")) bright = (int)arg_long(a, ARG, 0, 255);
        else if (!strcmp(a, "--dark")) dark = (int)arg_long(a, ARG, 0, 255);
        else if (!strcmp(a, "--q")) q = (int)arg_long(a, ARG, 0, 100);
        else if (!strcmp(a, "--codec")) {
            const char *p = ARG;
            codec = !strcmp(p, "av1") ? C_AV1 : !strcmp(p, "vp9") ? C_VP9 : !strcmp(p, "webp") ? C_WEBP
                  : !strcmp(p, "h264") ? C_H264 : (usage(), 0);
        }
        else if (!strcmp(a, "--double")) ;
        else if (!strcmp(a, "--zoom")) (void)ARG;
        else if (!strcmp(a, "--x87") || !strcmp(a, "--float")) {
            fprintf(stderr, "%s: mandel_zoom renders with double precision only\n", a); return 1;
        }
        else if (!strcmp(a, "-o")) outname = ARG;
        else usage();
    }
    if (isnan(tx) || isnan(ty) || !outname) usage();
    if (!(fps > 0 && fps <= 1000)) { fprintf(stderr, "--fps must be in (0, 1000]\n"); return 1; }
    if (!(duration > 0)) { fprintf(stderr, "--duration must be > 0\n"); return 1; }
    if (!(depth > 0 && depth <= 100)) { fprintf(stderr, "--depth must be in (0, 100]\n"); return 1; }
    if (!(ease >= 0)) { fprintf(stderr, "--ease must be >= 0\n"); return 1; }
    if (!(de_px > 0)) { fprintf(stderr, "--de-px must be > 0\n"); return 1; }
    if (!(iter_lv >= 0 && iter_lv < 1e6)) { fprintf(stderr, "--iter-double must be >= 0\n"); return 1; }
    if (end_width < 0) { fprintf(stderr, "--width must be > 0\n"); return 1; }
    if (codec < 0) codec = ends_with(outname, ".webp") ? C_WEBP : C_AV1;
    if (q > (codec == C_WEBP ? 100 : codec == C_H264 ? 51 : 63)) { fprintf(stderr, "--q out of range for this codec\n"); return 1; }

    /* the overview: mandel_sdl's home view */
    const double hx = -0.5, hy = 0, d0 = fmax(3.5 / W, 3.0 / H);
    /* deepest zoom: as in mandel_sdl, a pixel of mag * 2.2e-16 (near the
       origin there is nothing to resolve, hence the floor of 1) */
    const double mag = fmax(1.0, fmax(fabs(tx), fabs(ty)));
    const double lmax = log2(d0 / (mag * 2.2e-16));
    const double lend = end_width > 0 ? log2(d0 * W / end_width) : lmax * depth / 100;
    if (!(lend > 0)) { fprintf(stderr, "the final view is not deeper than the overview\n"); return 1; }
    if (lend > lmax + 1e-9) fprintf(stderr, "warning: zooming past the precision of double (%.1f > %.1f levels)\n", lend, lmax);

    const long nframes = lround(duration * fps);
    if (nframes < 2) { fprintf(stderr, "need at least 2 frames\n"); return 1; }
    const double T = (nframes - 1) / fps;  /* time of the last frame */
    if (2 * ease > T) ease = T / 2;
    const double v = lend / (T - ease);   /* levels per second at full speed */

    simd_level();
    const rowfn_t rowfn = pick_rowfn(PREC_DOUBLE);
    const rowdefn_t rowde = shade ? pick_rowdefn(PREC_DOUBLE) : NULL;
    fprintf(stderr, "%ldx%d -> %dx%d @ %g fps, %ld frames (%g s), zoom to level %.2f of %.2f "
            "(width %.3g), ss=%d, double %s\n", (long)W * ss, H * ss, W, H, fps, nframes, nframes / fps,
            lend, lmax, d0 * W * exp2(-lend), ss, simd_name());

    uint32_t *palette = xcalloc(INSIDE + 1, sizeof(uint32_t));
    uint8_t *frame = xmalloc((size_t)W * H * 3);

    FILE *out;
    pid_t pid = 0;
    signal(SIGPIPE, SIG_IGN); /* a dying ffmpeg shows up as a write error */
    if (!strcmp(outname, "-")) out = stdout;
    else out = open_ffmpeg(outname, W, H, fps, codec, q, &pid);

    const int SW = W * ss;
    const double c = (ss - 1) / 2.0;
    const double t_start = now();
    for (long f = 0; f < nframes; f++) {
        /* zoom level at this frame: constant speed, ramps of `ease` seconds */
        double t = f / fps, s;
        if (f == nframes - 1) s = lend;
        else if (ease <= 0) s = v * t;
        else if (t < ease) s = v * t * t / (2 * ease);
        else if (t > T - ease) { double r = T - t; s = lend - v * r * r / (2 * ease); }
        else s = v * (t - ease / 2);
        double d = d0 * exp2(-s), k = exp2(-s);
        /* the target's offset from the centre halves with every level */
        double cx = tx + (hx - tx) * k, cy = ty + (hy - ty) * k;
        double xl = cx - d * W / 2, yt = cy + d * H / 2;
        int maxit = iter_lv > 0 ? (int)fmin(lround(maxit0 * exp2(s / iter_lv)), INSIDE - 1) : maxit0;

        for (int n = 0; n <= (int)INSIDE; n++)
            palette[n] = n >= maxit ? 0 : ucolor((long)hue0 + (long)n * hstep, dark, bright);

        const double ds = d / ss, x1 = xl - c * ds, inv_thr = 1.0 / (de_px * d);
#pragma omp parallel
        {
            itype *it = xmalloc(sizeof(itype) * SW);
            uint8_t *wt = xmalloc(SW);
            uint32_t *acc = xmalloc(sizeof(uint32_t) * 3 * W);
#pragma omp for schedule(dynamic, 1)
            for (int j = 0; j < H; j++) {
                memset(acc, 0, sizeof(uint32_t) * 3 * W);
                for (int b = 0; b < ss; b++) {
                    double y = yt - ((double)j * ss + b - c) * ds;
                    if (rowde) rowde(x1, ds, 0, SW, y, maxit, it, wt, inv_thr);
                    else rowfn(x1, ds, 0, SW, y, maxit, it);
                    for (int u = 0; u < SW; u++) {
                        uint32_t col = palette[it[u]];
                        unsigned r = col >> 16 & 255, g = col >> 8 & 255, bl = col & 255;
                        if (rowde && it[u] < maxit && wt[u] < 255) {
                            unsigned w = wt[u];
                            if (shade == SHADE_DARK) { r = r * w / 255; g = g * w / 255; bl = bl * w / 255; }
                            else { unsigned kk = 255 * (255 - w); r = (r * w + kk) / 255; g = (g * w + kk) / 255; bl = (bl * w + kk) / 255; }
                        }
                        uint32_t *o = acc + 3 * (u / ss);
                        o[0] += r; o[1] += g; o[2] += bl;
                    }
                }
                const unsigned nn = (unsigned)(ss * ss);
                uint8_t *row = frame + (size_t)j * W * 3;
                for (int i = 0; i < 3 * W; i++) row[i] = (uint8_t)((acc[i] + nn / 2) / nn);
            }
            free(it); free(wt); free(acc);
        }

        if (out == stdout) fprintf(out, "P6\n%d %d\n255\n", W, H);
        if (fwrite(frame, 3, (size_t)W * H, out) != (size_t)W * H) {
            fprintf(stderr, "\nwriting frame %ld failed%s\n", f, pid ? " (did ffmpeg exit?)" : "");
            return 1;
        }
        double el = now() - t_start;
        fprintf(stderr, "\rframe %ld/%ld  level %.2f  iter %d  %.1f s elapsed, ~%.0f s left   ",
                f + 1, nframes, s, maxit, el, el / (f + 1) * (nframes - f - 1));
    }
    fprintf(stderr, "\n");
    if (fclose(out)) { perror("closing output"); return 1; }
    if (pid) {
        int st;
        if (waitpid(pid, &st, 0) < 0 || !WIFEXITED(st) || WEXITSTATUS(st)) {
            fprintf(stderr, "ffmpeg failed\n"); return 1;
        }
        fprintf(stderr, "wrote %s\n", outname);
    }
    free(palette); free(frame);
    return 0;
}
