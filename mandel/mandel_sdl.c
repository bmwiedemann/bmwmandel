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
 * mandel_sdl.c - interactive full-screen Mandelbrot viewer (SDL3), using the
 * same kernels and palette as the batch renderer (mandel_core.h).
 *
 *   mouse wheel up   zoom in by --zoom percent, keeping the point under the
 *                    pointer fixed (animated)
 *   mouse wheel down zoom out back along the zoom history (pointer ignored);
 *                    past its start, around the pointer
 *   left drag        pan; moves by whole pixels, so only the strip uncovered
 *                    at the edge is computed.  The coarser zoom history stays
 *                    (shifted as little as needed) and fills the new strip
 *                    with scaled-up pixels at once
 *   + / -            double / halve max iterations
 *   1 / 2 / 3        precision: double / float (both SIMD) / x87 80-bit;
 *                    double goes on beyond its precision with perturbation
 *                    and 2048-bit coordinates (mandel_deep.h), to ~1e-590
 *   c                shading near the set: dark / light / off (original colours)
 *   [ / ]            shading distance threshold smaller / larger
 *   r                reset view
 *   p                print the equivalent `mandel` command for a hi-res render
 *   s                save the current image to a PNG (coordinates in the name)
 *   Esc / q          quit
 *
 * Orientation is mathematical (imaginary axis up).
 *
 * Display model:
 *   target view   where the user wants to be; the render thread computes it
 *   display view  what is on screen; glides exponentially toward the target
 *   layers        the last few finished images, each valid for its own view;
 *                 drawn scaled/shifted into the display view (linear
 *                 filtering), oldest first, newest on top; transparent
 *                 where they have no data
 *   cur texture   full-resolution bands of the render in progress (rendered
 *                 from the mouse row outward), drawn on top of the layers
 * When a render finishes, or is cancelled by a new target, its finished bands
 * are baked into a new layer (render-to-texture), so no work is thrown away
 * and there is never a coarser-than-before preview.  The render thread also
 * keeps the bands of the last few screen renders: when the target returns to
 * one of those views (zooming in and back out), the render resumes or is done
 * at once instead of starting over.
 *
 * Zoom history ("path"): zooming in records the views passed through as a
 * chain of nested views, with a keyframe at every factor 2 of zoom (integer
 * level s = log2(home scale / scale)) and at the path start.  The render
 * thread fills the keyframe images in the background when idle; they are kept
 * as RGB in system RAM (W*H*3 bytes each, up to --history-mb; beyond that the
 * images farthest from the current level are dropped, as deep zoom goes on
 * for about 2000 levels).  Zooming out walks back along the path (independent of the
 * pointer), so it needs no new computation and never stretches a pixel by more
 * than 2x.  Zooming in at the pointer continues the path from the current
 * position; the deeper keyframes already rendered are shifted by whole pixels
 * just enough to lie on the new path (none if the pointer is where it was).
 * Panning drops the finer levels and shifts each coarser keyframe likewise,
 * just enough to contain the next finer view.  Either way only the strip
 * uncovered at a keyframe's edge is computed again.  'r' and resizing start a
 * new path.  The screen shows, everywhere, the finest pixels there are for
 * that spot: keyframes and earlier renders, scaled.
 */
#define _GNU_SOURCE
#include <SDL3/SDL.h>
#include <SDL3/SDL_main.h>
#include <math.h>
#include <png.h>
#include <stdatomic.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <unistd.h>
#ifdef _OPENMP
#include <omp.h>
#endif

#include "mandel_deep.h"

#define BAND 16          /* rows per band */
#define MAXBANDS 1024
#define ANIM_TAU 0.09    /* seconds, time constant of the zoom/pan animation */

/* a view (view_t, mandel_deep.h): pixel (px,py) <-> c = (xl + px*d) + i*(yt - py*d),
   with xl, yt 2048-bit fixed point and d scaled by 2^DSH.  Offsets between
   views are scaled doubles too: */
static inline double vdx(hp_t a, hp_t b) { return hp_diff(a, b); }             /* a - b */
static inline void vmove(hp_t *a, double off) { *a = hp_addd(*a, off, DSH); }  /* a += off */

typedef struct {
    view_t v;
    int maxit;           /* iterations at the home view; see iter_at() */
    int prec;
    int focus_row;       /* render bands starting from this row */
    int shade;           /* SHADE_*: colour pixels by distance estimate */
    double de_px;        /* distance (in pixels) below which pixels fade */
    int bg_node;         /* 0: foreground (screen); else id of a path keyframe */
} job_t;

/* shading of sub-pixel structure near the set (distance estimate, see
   mandel_core.h): off = original colours (random-looking near the set),
   dark = fade to black, light = fade to white */
enum { SHADE_OFF, SHADE_DARK, SHADE_LIGHT };
static const char *shadename[] = {"off", "dark", "light"};

static inline uint32_t shade_px(uint32_t c, unsigned w, int mode)
{
    if (w >= 255) return c;
    unsigned r = (c >> 16) & 255, g = (c >> 8) & 255, b = c & 255;
    if (mode == SHADE_DARK) { r = r * w / 255; g = g * w / 255; b = b * w / 255; }
    else { unsigned k = 255 * (255 - w); r = (r * w + k) / 255; g = (g * w + k) / 255; b = (b * w + k) / 255; }
    return 0xFF000000u | (r << 16) | (g << 8) | b;
}

/* ---- shared state between UI thread and render thread ---- */
static double dref;               /* scale of level 0 (the home view) */
/* (as a difference: the ratio exceeds the range of a double beyond 2^1024) */
static double s_of(view_t v) { return log2(dref) - log2(v.d); }

/* iteration depth follows the zoom: the base count (--iter, '+'/'-') applies
   at the home view and doubles every iter_lv levels deeper, continuously, so
   zooming in raises it smoothly and zooming out lowers it again.  Images are
   compared by their base count: each one has the depth that belongs to its
   own view.  iter_lv = 0 keeps the count fixed.  It grows up to iter_max
   (a base count above that stays as it is). */
static double iter_lv = 7.0;
static int iter_max = 1000000;
static int iter_at(int base, view_t v)
{
    if (iter_lv <= 0) return base;
    double it = base * exp2(fmax(0.0, s_of(v)) / iter_lv);
    int cap = base > iter_max ? base : iter_max;
    return it < cap ? (int)lround(it) : cap;
}

static int W, H, NB;              /* render size in pixels, number of bands */
static uint32_t *pix;             /* ARGB band results, protected by mtx */
static SDL_Mutex *mtx;
static SDL_Condition *cond;
static job_t req;                 /* latest request (mtx) */
static int req_gen;               /* bumped on each request (mtx) */
static atomic_int cur_gen;        /* render thread polls this to abort */
static int quit_flag;             /* mtx */
/* published state (mtx): */
static int pub_gen = -1;          /* generation the bands in pix belong to */
static view_t pub_view;
static int pub_maxit, pub_prec, pub_shade;
static double pub_de_px;
static unsigned char pub_done[MAXBANDS]; /* bands complete (shown on screen) */
static int pub_ndone;
static uint16_t *pub_rx;          /* per row y: valid columns [rx[2y], rx[2y+1]) of
                                     pix; a band is done once all its rows are full */
static double pub_spent;          /* seconds computed so far for these bands */
static double pub_time;           /* seconds for the finished render, else 0 */

/* earlier screen renders, finished or cancelled part way, kept by the render
   thread (only it uses them).  When the target comes back to one of them --
   zooming in and out again -- its bands are taken over: no work is lost, and
   a finished one is done at once instead of being computed again.  When the
   target is panned by whole pixels, the valid pixels of the best one are
   shifted into the new render, so a drag of many small steps computes each
   new pixel only once, even though it cancels most renders part way. */
#define NSHOT 4
typedef struct {
    uint32_t *pix;       /* W*H, NULL until first used */
    uint16_t *rx;        /* 2*H: valid columns per row, as pub_rx */
    int valid; unsigned age; long nvalid; /* number of valid pixels */
    view_t v; int maxit, prec, shade; double de_px;
    unsigned char done[MAXBANDS]; int ndone; double spent;
} shot_t;
static shot_t shots[NSHOT];
static unsigned shot_age;
static int pan_oy;                /* screen job panned from a shot: new y = shot y - pan_oy */
static int pan_job;

/* path nodes (zoom history).  The list and the image fields are modified
   under mtx; the render thread looks nodes up by id under mtx only. */
typedef struct {
    int id;
    double s;            /* zoom level, log2(dref / v.d) */
    view_t v;
    int need;            /* keyframe: an image is wanted (else just a path vertex) */
    uint8_t *img;        /* W*H*3 RGB, NULL until a render starts */
    unsigned char *done; /* NB band flags: every pixel of the band is valid */
    uint16_t *rx;        /* per row y: valid columns [rx[2y], rx[2y+1]) (a pan
                            shifts the image and leaves a strip invalid) */
    int ndone, complete;
    unsigned rev;        /* bumped when img or rx change (GPU copy is stale) */
    int maxit, prec, shade; double de_px; /* parameters img is rendered with */
} node_t;
#define MAXNODES 4096
static node_t *nodes[MAXNODES];
static int nnodes, node_next_id = 1;
static size_t hist_bytes;        /* RAM used by keyframe images */
static size_t hist_max = (size_t)2048 << 20; /* --history-mb */
static int thread_idle;          /* mtx: render thread waits for work */
static int taken_gen = -1;       /* mtx: generation the thread last picked up */

static node_t *find_node(int id) /* mtx held */
{
    for (int i = 0; i < nnodes; i++) if (nodes[i]->id == id) return nodes[i];
    return NULL;
}

/* do two parameter sets give the same image?  Shading does not apply in float
   mode, and the threshold only matters while shading is on. */
static int same_look(int maxit1, int prec1, int shade1, double de1,
                     int maxit2, int prec2, int shade2, double de2)
{
    int s1 = prec1 == PREC_FLOAT ? 0 : shade1, s2 = prec2 == PREC_FLOAT ? 0 : shade2;
    return maxit1 == maxit2 && prec1 == prec2 && s1 == s2 && (!s1 || de1 == de2);
}

static int node_params_match(const node_t *n, const job_t *j)
{
    return same_look(n->maxit, n->prec, n->shade, n->de_px, j->maxit, j->prec, j->shade, j->de_px);
}

/* is keyframe job j still for node n as it is (not freed, moved or changed)? */
static int keyframe_ok(const node_t *n, const job_t *j)
{
    return n && n->img && n->rx && node_params_match(n, j) && !memcmp(&n->v, &j->v, sizeof n->v);
}

static palette_t palette;         /* colour per escape count; only the render thread */
static int pal_maxit = -1;
static int hue0 = 1000, hstep = 70, bright = 255, dark = 255;

static void build_palette(int maxit)
{
    if (maxit == pal_maxit) return;
    palette_init(&palette, hue0, hstep, dark, bright, maxit);
    pal_maxit = maxit;
}

static inline uint32_t pal_argb(itype n) { return 0xFF000000u | palette_get(&palette, n); }

/* do two views differ by less than 1/20 pixel anywhere on screen? */
static int views_close(view_t s, view_t t)
{
    double eps = 0.05 * t.d;
    return fabs(s.d - t.d) * (W + H) < eps && fabs(vdx(s.xl, t.xl)) < eps && fabs(vdx(s.yt, t.yt)) < eps;
}

static long rx_count(const uint16_t *rx)
{
    long n = 0;
    for (int y = 0; y < H; y++) n += rx[2 * y + 1] - rx[2 * y];
    return n;
}

static void swap_pub(shot_t *o)
{
    uint32_t *t = o->pix; o->pix = pix; pix = t;
    uint16_t *r = o->rx; o->rx = pub_rx; pub_rx = r;
}

/* render thread, mtx held: a new screen job replaces the published render.
   That one goes to a shot (if it has any valid pixels); the new job starts
   from a shot or complete keyframe of (practically) the same view, if there is
   one, else from the valid pixels of a shot on the same pixel grid, shifted. */
static void start_screen_job(const job_t *j, int gen)
{
    long nv = pub_gen >= 0 ? rx_count(pub_rx) : 0;
    if (nv > 0) {
        /* replace a free slot, else the one with the fewest valid pixels (then
           the oldest): those of a render a drag cancelled early are mostly in
           the one it was shifted from */
        int k = 0;
        for (int i = 1; i < NSHOT; i++)
            if (shots[k].valid && (!shots[i].valid || shots[i].nvalid < shots[k].nvalid ||
                                   (shots[i].nvalid == shots[k].nvalid && shots[i].age < shots[k].age))) k = i;
        shot_t *o = &shots[k];
        if (!o->pix) o->pix = xmalloc(sizeof(uint32_t) * W * H);
        if (!o->rx) o->rx = xmalloc(2 * sizeof(uint16_t) * H);
        swap_pub(o);
        o->valid = 1; o->age = ++shot_age; o->nvalid = nv;
        o->v = pub_view; o->maxit = pub_maxit; o->prec = pub_prec; o->shade = pub_shade; o->de_px = pub_de_px;
        memcpy(o->done, pub_done, sizeof pub_done); o->ndone = pub_ndone; o->spent = pub_spent;
    }
    pub_gen = gen; pub_view = j->v; pub_time = 0; pub_spent = 0; pub_ndone = 0;
    pub_maxit = j->maxit; pub_prec = j->prec; pub_shade = j->shade; pub_de_px = j->de_px;
    memset(pub_done, 0, sizeof pub_done);
    memset(pub_rx, 0, 2 * sizeof(uint16_t) * H);
    pan_job = 0;
    for (int i = 0; i < NSHOT; i++) {
        shot_t *o = &shots[i];
        if (!o->valid || !views_close(o->v, j->v) ||
            !same_look(o->maxit, o->prec, o->shade, o->de_px, j->maxit, j->prec, j->shade, j->de_px)) continue;
        swap_pub(o);
        o->valid = 0;
        pub_view = o->v; /* the bands belong to exactly this view */
        memcpy(pub_done, o->done, sizeof pub_done); pub_ndone = o->ndone; pub_spent = o->spent;
        break;
    }
    if (pub_ndone < NB) {
        for (int i = 0; i < nnodes; i++) {
            node_t *n = nodes[i];
            if (!n->complete || !node_params_match(n, j) || !views_close(n->v, j->v)) continue;
            for (long p = 0; p < (long)W * H; p++)
                pix[p] = 0xFF000000u | (uint32_t)n->img[3 * p] << 16 | (uint32_t)n->img[3 * p + 1] << 8 | n->img[3 * p + 2];
            for (int y = 0; y < H; y++) { pub_rx[2 * y] = 0; pub_rx[2 * y + 1] = W; }
            pub_view = n->v;
            memset(pub_done, 1, NB); pub_ndone = NB; pub_spent = 0;
            break;
        }
    }
    /* panned: the shot on the same pixel grid (the pan snaps to it) with the
       most valid pixels on the new screen supplies them, shifted by whole
       pixels: new (x,y) = shot (x+ox, y+oy) */
    if (pub_ndone == 0 && rx_count(pub_rx) == 0) {
        long best = 0;
        int src = -1, sox = 0, soy = 0;
        for (int i = 0; i < NSHOT; i++) {
            shot_t *o = &shots[i];
            if (!o->valid || fabs(o->v.d - j->v.d) > 1e-9 * j->v.d ||
                !same_look(o->maxit, o->prec, o->shade, o->de_px, j->maxit, j->prec, j->shade, j->de_px)) continue;
            double fx = vdx(j->v.xl, o->v.xl) / j->v.d, fy = vdx(o->v.yt, j->v.yt) / j->v.d;
            long ox = lround(fx), oy = lround(fy);
            if (fabs(fx - ox) > 1e-3 || fabs(fy - oy) > 1e-3 || labs(ox) >= W || labs(oy) >= H) continue;
            long n = 0;
            for (int y = 0; y < H; y++) {
                int ys = y + (int)oy;
                if (ys < 0 || ys >= H) continue;
                int x0 = o->rx[2 * ys] - (int)ox, x1 = o->rx[2 * ys + 1] - (int)ox;
                if (x0 < 0) x0 = 0;
                if (x1 > W) x1 = W;
                if (x1 > x0) n += x1 - x0;
            }
            if (n > best) { best = n; src = i; sox = (int)ox; soy = (int)oy; }
        }
        if (src >= 0) {
            const shot_t *o = &shots[src];
            for (int y = 0; y < H; y++) {
                int ys = y + soy, x0 = 0, x1 = 0;
                if (ys >= 0 && ys < H) {
                    x0 = o->rx[2 * ys] - sox; x1 = o->rx[2 * ys + 1] - sox;
                    if (x0 < 0) x0 = 0;
                    if (x1 > W) x1 = W;
                    if (x1 <= x0) x0 = x1 = 0;
                    else memcpy(pix + (long)y * W + x0, o->pix + (long)ys * W + x0 + sox, sizeof(uint32_t) * (x1 - x0));
                }
                pub_rx[2 * y] = x0; pub_rx[2 * y + 1] = x1;
            }
            for (int b = 0; b < NB; b++) {
                int full = 1;
                for (int y = b * BAND; y < (b + 1) * BAND && y < H && full; y++)
                    full = pub_rx[2 * y] == 0 && pub_rx[2 * y + 1] == W;
                pub_done[b] = full; pub_ndone += full;
            }
            pan_job = 1; pan_oy = soy;
        }
    }
    if (pub_ndone == NB) pub_time = fmax(pub_spent, 1e-6);
}

static long slow_us;              /* MANDEL_SLOW_US: delay per band, to test slow renders */

/* the render thread gives up a job (also while computing a reference orbit)
   as soon as a newer one is requested */
static int gen_cancelled(void *arg) { return atomic_load(&cur_gen) != *(const int *)arg; }

static int render_thread(void *arg)
{
    (void)arg;
    itype *it = xmalloc(sizeof(itype) * W * BAND);
    uint8_t *wt = xmalloc((size_t)W * BAND);
    uint32_t *band = xmalloc(sizeof(uint32_t) * W * BAND);
    int last = -1;
    /* reference orbits for deep views: one cache for the screen, one for the
       keyframes in the background (other levels: they would replace each
       other's reference all the time) */
    refcache_t *rc = xcalloc(2, sizeof *rc);

    for (;;) {
        SDL_LockMutex(mtx);
        thread_idle = 1;
        while (!quit_flag && req_gen == last) SDL_WaitCondition(cond, mtx);
        thread_idle = 0;
        if (quit_flag) { SDL_UnlockMutex(mtx); break; }
        job_t job = req;
        int gen = last = taken_gen = req_gen;
        const int bg = job.bg_node;
        if (!bg) start_screen_job(&job, gen);
        SDL_UnlockMutex(mtx);

        Uint64 t0 = SDL_GetPerformanceCounter();
        const view_t v = job.v;
        const int maxit = iter_at(job.maxit, v);
        build_palette(maxit);
        frame_t fr;
        if (!frame_init(&fr, &v, W, H, 1, maxit, job.prec, job.shade != SHADE_OFF, job.de_px, rc + (bg != 0), NULL,
                        gen_cancelled, &gen))
            continue; /* a newer job came while computing the reference orbit */

        /* band order: start at the focus band, then alternate outward */
        int fb = job.focus_row / BAND;
        const double spent0 = pub_spent; /* screen job: time of the bands taken over */
        if (!bg && pan_job) {
            /* panned: the work starts at the old edge and goes into the new area */
            if (pan_oy > 0) fb = (H - pan_oy) / BAND;
            else if (pan_oy < 0) fb = (-pan_oy - 1) / BAND;
        }
        if (fb < 0) fb = 0;
        if (fb >= NB) fb = NB - 1;
        for (int k = 0, done = 0; done < NB; k++) {
            int b = (k & 1) ? fb + (k + 1) / 2 : fb - k / 2;
            if (b < 0 || b >= NB) { if (k > 2 * NB) break; continue; }
            done++;
            int y0 = b * BAND, nb = H - y0 < BAND ? H - y0 : BAND;
            if (!bg && pub_done[b]) continue; /* taken over from an earlier render */
            /* the part of the band that is known is copied, only the rest is
               computed (outside the columns [kx0[j],kx1[j])): screen job
               shifted from an earlier render by a pan, keyframe shifted by a
               pan or resumed */
            int kx0[BAND], kx1[BAND];
            if (bg) {
                SDL_LockMutex(mtx);
                node_t *nd = find_node(bg);
                int skip = keyframe_ok(nd, &job) ? nd->done[b] : -1;
                if (skip == 0)
                    for (int j = 0; j < nb; j++) {
                        int y = y0 + j;
                        kx0[j] = nd->rx[2 * y]; kx1[j] = nd->rx[2 * y + 1];
                        const uint8_t *q = nd->img + (size_t)y * W * 3;
                        uint32_t *o = band + (long)j * W;
                        for (int x = kx0[j]; x < kx1[j]; x++)
                            o[x] = 0xFF000000u | (uint32_t)q[3 * x] << 16 | (uint32_t)q[3 * x + 1] << 8 | q[3 * x + 2];
                    }
                SDL_UnlockMutex(mtx);
                if (skip < 0) break;   /* node gone, moved, or parameters changed */
                if (skip) continue;
            } else /* only this thread writes pix and pub_rx: no lock needed */
                for (int j = 0; j < nb; j++) {
                    int y = y0 + j;
                    kx0[j] = pub_rx[2 * y]; kx1[j] = pub_rx[2 * y + 1];
                    memcpy(band + (long)j * W + kx0[j], pix + (long)y * W + kx0[j], sizeof(uint32_t) * (kx1[j] - kx0[j]));
                }
            /* rows are split into chunks so all threads stay busy (load balance) */
            const int CH = 256, nch = (W + CH - 1) / CH;
#pragma omp parallel for schedule(dynamic, 1)
            for (int t = 0; t < 2 * nb * nch; t++) {
                if (atomic_load_explicit(&cur_gen, memory_order_relaxed) != gen) continue;
                /* each chunk in two parts: left and right of the copied columns */
                int j = t / (2 * nch), c = t % (2 * nch), ca = (c >> 1) * CH, cb = W - ca < CH ? W : ca + CH;
                int k0 = kx0[j], k1 = kx1[j], x0, xe;
                if (k1 <= k0) { if (c & 1) continue; x0 = ca; xe = cb; } /* nothing copied */
                else if (c & 1) { x0 = ca > k1 ? ca : k1; xe = cb; }
                else { x0 = ca; xe = cb < k0 ? cb : k0; }
                int len = xe - x0;
                if (len <= 0) continue;
                itype *r = it + (long)j * W + x0;
                uint32_t *o = band + (long)j * W + x0;
                uint8_t *wr = wt + (long)j * W + x0;
                frame_row(&fr, y0 + j, x0, len, r, wr);
                if (fr.de)
                    for (int i = 0; i < len; i++)
                        o[i] = r[i] >= (itype)maxit ? pal_argb(r[i]) : shade_px(pal_argb(r[i]), wr[i], job.shade);
                else
                    for (int i = 0; i < len; i++) o[i] = pal_argb(r[i]);
            }
            if (slow_us) SDL_DelayNS((Uint64)slow_us * 1000); /* testing aid */
            if (atomic_load(&cur_gen) != gen) break;
            SDL_LockMutex(mtx);
            if (bg) {
                node_t *nd = find_node(bg);
                /* still the same: the pixels copied above may have moved */
                int same = keyframe_ok(nd, &job) && !nd->done[b];
                for (int j = 0; j < nb && same; j++)
                    same = nd->rx[2 * (y0 + j)] == kx0[j] && nd->rx[2 * (y0 + j) + 1] == kx1[j];
                if (same) {
                    uint8_t *q = nd->img + (size_t)y0 * W * 3;
                    for (long i = 0; i < (long)W * nb; i++) {
                        uint32_t c = band[i];
                        q[3 * i] = c >> 16; q[3 * i + 1] = c >> 8; q[3 * i + 2] = c;
                    }
                    for (int j = 0; j < nb; j++) { nd->rx[2 * (y0 + j)] = 0; nd->rx[2 * (y0 + j) + 1] = W; }
                    nd->done[b] = 1; nd->rev++;
                    if (++nd->ndone == NB) nd->complete = 1;
                }
                SDL_UnlockMutex(mtx);
                continue;
            }
            memcpy(pix + (long)y0 * W, band, sizeof(uint32_t) * W * nb);
            for (int j = 0; j < nb; j++) { pub_rx[2 * (y0 + j)] = 0; pub_rx[2 * (y0 + j) + 1] = W; }
            pub_done[b] = 1;
            pub_spent = spent0 + (double)(SDL_GetPerformanceCounter() - t0) / SDL_GetPerformanceFrequency();
            if (++pub_ndone == NB) pub_time = fmax(pub_spent, 1e-6);
            SDL_UnlockMutex(mtx);
        }
    }
    for (int c = 0; c < 2; c++)
        for (int i = 0; i < 3; i++) { free(rc[c].r[i].zx); free(rc[c].r[i].zy); }
    free(rc); free(it); free(wt); free(band);
    return 0;
}

static int submit(const job_t *j)
{
    SDL_LockMutex(mtx);
    req = *j;
    int g = ++req_gen;
    atomic_store(&cur_gen, req_gen);
    SDL_SignalCondition(cond);
    SDL_UnlockMutex(mtx);
    return g;
}

/* ---- textures and size-dependent buffers ---- */
static SDL_Thread *th;
/* finished images ("layers"), each valid for its own view.  Several are kept
   so that zooming in fast (display lagging behind the finished target) still
   has the wider old image for the screen border. */
#define NL 6
typedef struct {
    SDL_Texture *t; view_t v; int maxit, prec, shade, valid; unsigned age; double de_px;
    int full;            /* every band present (else transparent gaps) */
} layer_t;
static layer_t layers[NL];
static unsigned layer_age;
static SDL_Texture *cur;
static int cur_gen_tex = -1;      /* generation whose bands are in cur */
static view_t cur_view;
static int cur_maxit, cur_prec, cur_shade;
static double cur_de_px;
/* GPU texture cache for keyframe images (only the few around the current
   zoom level are needed on screen) */
#define NTC 8
/* each copy keeps the view and valid columns (rx) it was uploaded with: while
   a pan moves a keyframe every frame, a copy waiting for its re-upload is
   still drawn, at its old place, which is right for the pixels it has */
static struct { SDL_Texture *t; int id, complete; unsigned rev, lru; view_t v; uint16_t *rx; } tcache[NTC];
static unsigned tc_clock;
static unsigned char cur_up[MAXBANDS]; /* bands uploaded into cur */
static int cur_nup;               /* number of uploaded bands */
static int cur_baked;             /* cur already baked into a layer */

static void stop_thread(void)
{
    if (!th) return;
    SDL_LockMutex(mtx);
    quit_flag = 1;
    atomic_store(&cur_gen, -2);
    SDL_SignalCondition(cond);
    SDL_UnlockMutex(mtx);
    SDL_WaitThread(th, NULL);
    th = NULL;
    quit_flag = 0;
    atomic_store(&cur_gen, req_gen);
}

static SDL_Texture *mktex(SDL_Renderer *ren, int access, SDL_BlendMode blend)
{
    SDL_Texture *t = SDL_CreateTexture(ren, SDL_PIXELFORMAT_ARGB8888, access, W, H);
    if (!t) { fprintf(stderr, "SDL_CreateTexture: %s\n", SDL_GetError()); exit(1); }
    SDL_SetTextureScaleMode(t, SDL_SCALEMODE_LINEAR);
    SDL_SetTextureBlendMode(t, blend);
    return t;
}

static void set_size(SDL_Renderer *ren, int nw, int nh)
{
    stop_thread();
    W = nw; H = nh;
    NB = (H + BAND - 1) / BAND;
    if (NB > MAXBANDS) { fprintf(stderr, "window too tall\n"); exit(1); }
    for (int i = 0; i < NL; i++) {
        if (layers[i].t) SDL_DestroyTexture(layers[i].t);
        /* layers are transparent where nothing was rendered; all pixels are either
           opaque or (0,0,0,0), i.e. premultiplied, which also keeps linear
           filtering at coverage edges correct */
        layers[i].t = mktex(ren, SDL_TEXTUREACCESS_TARGET, SDL_BLENDMODE_BLEND_PREMULTIPLIED);
        layers[i].valid = 0;
    }
    if (cur) SDL_DestroyTexture(cur);
    cur = mktex(ren, SDL_TEXTUREACCESS_STREAMING, SDL_BLENDMODE_NONE); /* bands are opaque */
    for (int i = 0; i < NTC; i++) {
        if (tcache[i].t) SDL_DestroyTexture(tcache[i].t);
        tcache[i].t = SDL_CreateTexture(ren, SDL_PIXELFORMAT_RGB24, SDL_TEXTUREACCESS_STREAMING, W, H);
        if (!tcache[i].t) { fprintf(stderr, "SDL_CreateTexture: %s\n", SDL_GetError()); exit(1); }
        SDL_SetTextureScaleMode(tcache[i].t, SDL_SCALEMODE_LINEAR);
        SDL_SetTextureBlendMode(tcache[i].t, SDL_BLENDMODE_NONE);
        tcache[i].id = 0;
        free(tcache[i].rx);
        tcache[i].rx = xcalloc(2 * (size_t)H, sizeof(uint16_t));
    }
    free(pix);
    pix = xcalloc((size_t)W * H, sizeof(uint32_t));
    free(pub_rx);
    pub_rx = xcalloc(2 * (size_t)H, sizeof(uint16_t));
    for (int i = 0; i < NSHOT; i++) {
        free(shots[i].pix); shots[i].pix = NULL;
        free(shots[i].rx); shots[i].rx = NULL;
        shots[i].valid = 0;
    }
    pub_gen = -1; pub_ndone = 0;
    cur_gen_tex = -1; cur_nup = 0; cur_baked = 1;
    memset(cur_up, 0, sizeof cur_up);
    th = SDL_CreateThread(render_thread, "render", NULL);
}

/* draw texels [sx0,sx1) x [sy0,sy1) of a W x H image of view s into view v,
   clipped to the W x H target.  Without the clipping, a coarse image under a
   deep zoom (magnified 2^20 times and more) would be a quad about 10^9 pixels
   wide, which renderers do not draw reliably: it went missing in some frames,
   leaving black holes on the screen. */
/* where view v lies in the texels of view s: screen pixel (x,y) is texel
   (a + x q, b + y q).  Computed this way round, a coarse image under a zoom
   far beyond the range of a double (q underflows) stays finite. */
static int view_in(view_t s, view_t v, double *a, double *b, double *q)
{
    *a = vdx(v.xl, s.xl) / s.d; *b = vdx(s.yt, v.yt) / s.d;
    *q = fmax(v.d / s.d, 1e-300);
    /* an image over 2^1000 times finer than the view: a, b, q overflow
       (and it would be invisibly small anyway) */
    return isfinite(*a) && isfinite(*b) && isfinite(*q);
}

static void blit(SDL_Renderer *ren, SDL_Texture *t, view_t s, view_t v,
                 double sx0, double sy0, double sx1, double sy1)
{
    double a, b, q;
    if (!view_in(s, v, &a, &b, &q)) return;
    double x0 = fmax((sx0 - a) / q, 0), x1 = fmin((sx1 - a) / q, W);
    double y0 = fmax((sy0 - b) / q, 0), y1 = fmin((sy1 - b) / q, H);
    if (!(x0 < x1 && y0 < y1)) return;
    double u0 = fmax(a + x0 * q, sx0), u1 = fmin(a + x1 * q, sx1);
    double w0 = fmax(b + y0 * q, sy0), w1 = fmin(b + y1 * q, sy1);
    /* keep the source rectangle representable as floats: a sliver of one
       texel is all that is visible at such magnifications anyway */
    const double MINS = 1.0 / 256;
    if (u1 - u0 < MINS) { double c = fmin(fmax((u0 + u1) / 2, sx0 + MINS / 2), sx1 - MINS / 2); u0 = c - MINS / 2; u1 = c + MINS / 2; }
    if (w1 - w0 < MINS) { double c = fmin(fmax((w0 + w1) / 2, sy0 + MINS / 2), sy1 - MINS / 2); w0 = c - MINS / 2; w1 = c + MINS / 2; }
    SDL_FRect src = { (float)u0, (float)w0, (float)(u1 - u0), (float)(w1 - w0) };
    SDL_FRect dst = { (float)x0, (float)y0, (float)(x1 - x0), (float)(y1 - y0) };
    SDL_RenderTexture(ren, t, &src, &dst);
}

static void draw_bands(SDL_Renderer *ren, view_t v)
{
    for (int b = 0; b < NB; b++) {
        if (!cur_up[b]) continue;
        /* merge runs of consecutive bands into one draw */
        int e = b;
        while (e + 1 < NB && cur_up[e + 1]) e++;
        int y0 = b * BAND, y1 = (e + 1) * BAND < H ? (e + 1) * BAND : H;
        /* linear filtering would blend in the (stale) row next to a run of
           bands: inset such edges by half a texel */
        double t0 = y0 > 0 ? y0 + 0.5 : 0, t1 = y1 < H ? y1 - 0.5 : H;
        blit(ren, cur, cur_view, v, 0, t0, W, t1);
        b = e;
    }
}

/* draw a selection of the layers into view v, oldest first, so the newest --
   closest to the target view -- is on top; magnified layers instead coarse to
   fine, so a finer layer is never hidden under one magnified more (zooming
   out and in again quickly leaves the coarser layer newer: at deep zoom its
   pixels are blocks of flat colour, white near the set with light shading).
   Uncovered parts of a layer are transparent and let the ones below show.
     LS_STALE      layers computed with other parameters (only better than nothing)
     LS_STRETCHED  matching layers that would be magnified more than 2x
     LS_SHARP      matching layers magnified at most 2x
     LS_MATCHING   all matching layers */
enum { LS_STALE, LS_STRETCHED, LS_SHARP, LS_MATCHING };
static void draw_layers(SDL_Renderer *ren, view_t v, const job_t *j, int sel)
{
    int idx[NL], n = 0;
    for (int i = 0; i < NL; i++) {
        if (!layers[i].valid) continue;
        int match = same_look(layers[i].maxit, layers[i].prec, layers[i].shade, layers[i].de_px,
                              j->maxit, j->prec, j->shade, j->de_px);
        int stretched = layers[i].v.d > 2.0001 * v.d;
        if (sel == LS_STALE ? !match : !match ? 0 : sel == LS_MATCHING ? 1 : sel == LS_STRETCHED ? stretched : !stretched)
            idx[n++] = i;
    }
    for (int a = 0; a < n; a++) /* sort by age, oldest first (or coarse to fine) */
        for (int b = a + 1; b < n; b++) {
            const layer_t *A = &layers[idx[a]], *B = &layers[idx[b]];
            int before = sel == LS_STRETCHED && A->v.d != B->v.d ? B->v.d > A->v.d : B->age < A->age;
            if (before) { int t = idx[a]; idx[a] = idx[b]; idx[b] = t; }
        }
    for (int k = 0; k < n; k++)
        blit(ren, layers[idx[k]].t, layers[idx[k]].v, v, 0, 0, W, H);
}

/* turn the uploaded bands of cur into a new layer for cur_view; missing bands
   stay transparent, so the layer only ever holds pixels rendered for exactly
   its view and parameters.  The slot reused is a free one, else the oldest
   partial layer (renders cancelled while zooming fast), else the oldest one:
   complete layers survive a burst of cancelled renders. */
static void bake(SDL_Renderer *ren)
{
    if (cur_nup == 0 || cur_baked) return;
    int slot = -1;
    for (int i = 0; i < NL && slot < 0; i++) if (!layers[i].valid) slot = i;
    for (int pass = 0; pass < 2 && slot < 0; pass++)
        for (int i = 0; i < NL; i++)
            if ((pass || !layers[i].full) && (slot < 0 || layers[i].age < layers[slot].age)) slot = i;
    SDL_SetRenderTarget(ren, layers[slot].t);
    SDL_SetRenderDrawColor(ren, 0, 0, 0, 0); /* transparent, never black */
    SDL_RenderClear(ren);
    draw_bands(ren, cur_view);
    SDL_SetRenderTarget(ren, NULL);
    layers[slot] = (layer_t){ layers[slot].t, cur_view, cur_maxit, cur_prec, cur_shade, 1, ++layer_age, cur_de_px,
                              cur_nup == NB };
    cur_baked = 1;
}

/* move display view s toward target t by fraction a (0..1), as a zoom about
   the common fixed point of the two views (pure lerp if scales are equal) */
static view_t glide(view_t s, view_t t, double a)
{
    view_t r;
    double dd = s.d - t.d;
    double ox = vdx(t.xl, s.xl), oy = vdx(s.yt, t.yt);
    r.xl = s.xl; r.yt = s.yt;
    if (fabs(dd) < 1e-9 * s.d) {
        r.d = t.d;
        vmove(&r.xl, ox * a);
        vmove(&r.yt, -oy * a);
        return r;
    }
    double px = ox / dd, py = oy / dd; /* fixed screen point */
    r.d = exp(log(s.d) + (log(t.d) - log(s.d)) * a);
    vmove(&r.xl, px * (s.d - r.d));
    vmove(&r.yt, -py * (s.d - r.d));
    return r;
}

/* ---- zoom history (path) ---- */

static node_t *node_new(double sl, view_t v, int need)
{
    node_t *n = xcalloc(1, sizeof *n);
    n->id = node_next_id++; n->s = sl; n->v = v; n->need = need;
    return n;
}

static void node_free(node_t *n)
{
    if (n->img) hist_bytes -= (size_t)W * H * 3;
    free(n->img); free(n->done); free(n->rx); free(n);
}

/* allocate a keyframe's image (contents invalid); 0 if out of memory */
static int node_alloc(node_t *n)
{
    if (!n->img) { if (!(n->img = malloc((size_t)W * H * 3))) return 0; hist_bytes += (size_t)W * H * 3; }
    if (!n->done && !(n->done = calloc(NB, 1))) return 0;
    if (!n->rx && !(n->rx = calloc(2 * (size_t)H, sizeof(uint16_t)))) return 0;
    return 1;
}

/* mark all of a keyframe's pixels valid or invalid (mtx held) */
static void node_set_valid(node_t *n, int all)
{
    for (int y = 0; y < H; y++) { n->rx[2 * y] = 0; n->rx[2 * y + 1] = all ? W : 0; }
    memset(n->done, all, NB); n->ndone = all ? NB : 0; n->complete = all;
    n->rev++;
}

/* a pan moved the path: shift keyframe n by whole pixels of its own, new
   pixel (x,y) = old (x+sx, y+sy).  The pixels still inside stay valid; only
   the strip uncovered at the edge has to be computed again (mtx held). */
static void node_shift(node_t *n, int sx, int sy)
{
    vmove(&n->v.xl, sx * n->v.d); vmove(&n->v.yt, -sy * n->v.d);
    if (!n->img || !n->rx) return;
    int ax = abs(sx), w = W - ax;
    for (int k = 0; k < H; k++) {
        int y = sy >= 0 ? k : H - 1 - k, ys = y + sy; /* in place: read rows not yet written */
        int x0 = 0, x1 = 0;
        if (ys >= 0 && ys < H && w > 0) {
            memmove(n->img + ((size_t)y * W + (sx < 0 ? ax : 0)) * 3,
                    n->img + ((size_t)ys * W + (sx > 0 ? ax : 0)) * 3, (size_t)w * 3);
            x0 = n->rx[2 * ys] - sx; x1 = n->rx[2 * ys + 1] - sx;
            if (x0 < 0) x0 = 0;
            if (x1 > W) x1 = W;
            if (x1 <= x0) x0 = x1 = 0;
        }
        n->rx[2 * y] = x0; n->rx[2 * y + 1] = x1;
    }
    n->ndone = 0;
    for (int b = 0; b < NB; b++) {
        int full = 1;
        for (int y = b * BAND; y < (b + 1) * BAND && y < H && full; y++) full = n->rx[2 * y] == 0 && n->rx[2 * y + 1] == W;
        n->done[b] = full; n->ndone += full;
    }
    n->complete = n->ndone == NB;
    n->rev++;
}

/* the whole-pixel shift (sx,sy) of keyframe view p (new xl = xl + sx*d, new
   yt = yt - sy*d) that is smallest in each direction and puts xl in
   [xlo,xhi] and yt in [ylo,yhi], all given relative to p's own xl and yt;
   0 if no whole-pixel position fits */
static int fit_shift(view_t p, double xlo, double xhi, double ylo, double yhi, int *sx, int *sy)
{
    double lox = xlo / p.d, hix = xhi / p.d;
    double loy = -yhi / p.d, hiy = -ylo / p.d;
    const double tol = 1e-6;
    double fx = lox > tol ? ceil(lox - tol) : hix < -tol ? floor(hix + tol) : 0;
    double fy = loy > tol ? ceil(loy - tol) : hiy < -tol ? floor(hiy + tol) : 0;
    if (fx > hix + tol || fy > hiy + tol || fx < lox - tol || fy < loy - tol) return 0;
    if (fabs(fx) > 65535 || fabs(fy) > 65535) return 0; /* nothing left to keep anyway */
    *sx = (int)fx; *sy = (int)fy;
    return 1;
}

static void path_insert(node_t *n) /* keeps the list sorted by s */
{
    SDL_LockMutex(mtx);
    if (nnodes == MAXNODES) { SDL_UnlockMutex(mtx); node_free(n); return; }
    int i = nnodes;
    while (i > 0 && nodes[i - 1]->s > n->s) { nodes[i] = nodes[i - 1]; i--; }
    nodes[i] = n; nnodes++;
    SDL_UnlockMutex(mtx);
}

static void path_remove_from(int k) /* drop nodes[k..] */
{
    SDL_LockMutex(mtx);
    for (int i = k; i < nnodes; i++) node_free(nodes[i]);
    if (k < nnodes) nnodes = k;
    SDL_UnlockMutex(mtx);
}

static void path_reset(view_t v)   /* new path starting (and ending) at v */
{
    path_remove_from(0);
    path_insert(node_new(s_of(v), v, 1));
}

/* a pan to nv: the keyframes coarser than nv stay, each moved by the fewest
   whole pixels (of its own) that keep the next finer view inside it, so at
   coarse levels a pan moves little or nothing and zooming out again needs
   only the strips uncovered at the edges.  Finer nodes and vertices go. */
static void path_pan(view_t nv)
{
    double sn = s_of(nv);
    SDL_LockMutex(mtx);
    int m = 0;
    for (int i = 0; i < nnodes; i++) {
        if (nodes[i]->need && nodes[i]->s < sn - 1e-9) nodes[m++] = nodes[i];
        else node_free(nodes[i]);
    }
    nnodes = m;
    view_t c = nv;   /* the next finer view, which node i must contain */
    for (int i = m - 1; i >= 0; i--) {
        node_t *n = nodes[i];
        view_t p = n->v;
        /* where p may be so that it contains c: xl in [xa, xb], yt in [ya, yb]
           (relative to p) */
        double cx = vdx(c.xl, p.xl), cy = vdx(c.yt, p.yt);
        double xa = cx + W * c.d - W * p.d, xb = cx, ya = cy, yb = cy - H * c.d + H * p.d;
        int sx, sy;
        if (!fit_shift(p, xa, xb, ya, yb, &sx, &sy)) {
            /* less than a pixel of room (a start node just above c): no
               whole-pixel position fits, place it exactly and recompute it */
            vmove(&n->v.xl, fmin(fmax(0, xa), xb));
            vmove(&n->v.yt, fmin(fmax(0, ya), yb));
            if (n->rx) node_set_valid(n, 0);
        } else if (sx != 0 || sy != 0)
            node_shift(n, sx, sy);
        c = n->v;
    }
    SDL_UnlockMutex(mtx);
    path_insert(node_new(sn, nv, 1));
}

/* view on the path at level sl: nested zoom between neighbouring nodes */
static view_t path_view(double sl)
{
    if (sl <= nodes[0]->s) return nodes[0]->v;
    for (int i = 0; i + 1 < nnodes; i++)
        if (sl <= nodes[i + 1]->s)
            return glide(nodes[i]->v, nodes[i + 1]->v, (sl - nodes[i]->s) / (nodes[i + 1]->s - nodes[i]->s));
    return nodes[nnodes - 1]->v;
}

/* zooming in from path position (va, sa) to the nested view vb */
static void path_extend_fwd(view_t va, double sa, view_t vb)
{
    double sb = s_of(vb);
    /* drop everything beyond the current position (zooming in elsewhere).  A
       vertex we are standing on stays: zooming back out then passes through
       exactly that view again, whose render is kept (see start_screen_job).
       Only with very small zoom steps would that fill the node list. */
    int k = nnodes;
    while (k > 0 && nodes[k - 1]->s > sa + 1e-12) k--;
    if (k > 1 && !nodes[k - 1]->need && fabs(nodes[k - 1]->s - sa) <= 1e-12 && nnodes > MAXNODES / 2) k--;
    /* the keyframes beyond are not thrown away, though: zooming out and in
       again, the pointer is hardly ever exactly where it was, and their
       images are what was rendered there.  Each is moved by the fewest whole
       pixels that put it on the new path, keeping all but the strip that
       uncovers (none if the pointer is where it was) */
    node_t *old[MAXNODES];
    int nold = 0;
    SDL_LockMutex(mtx);
    for (int i = k; i < nnodes; i++) {
        if (nodes[i]->need && nodes[i]->rx) old[nold++] = nodes[i];
        else node_free(nodes[i]);
    }
    if (k < nnodes) nnodes = k;
    SDL_UnlockMutex(mtx);
    /* keyframes at every integer level crossed, then the new tip.  Start above
       the last remaining node: the position may sit a hair below a level that
       already has its keyframe (a step of exactly n levels) */
    double from = fmax(sa, nodes[nnodes - 1]->s);
    view_t P = va; /* each keyframe lies inside the one before and contains vb */
    for (double l = floor(from + 1e-9) + 1; l <= sb + 1e-12; l++) {
        view_t g = glide(va, vb, (l - sa) / (sb - sa));
        node_t *n = NULL;
        SDL_LockMutex(mtx);
        for (int i = 0; i < nold && !n; i++) {
            node_t *o = old[i];
            if (!o || fabs(o->s - l) > 1e-9) continue;
            old[i] = NULL;
            double d = o->v.d;   /* bounds relative to o */
            double Px = vdx(P.xl, o->v.xl), Py = vdx(P.yt, o->v.yt);
            double Vx = vdx(vb.xl, o->v.xl), Vy = vdx(vb.yt, o->v.yt);
            double xlo = fmax(Px, Vx - W * (d - vb.d)), xhi = fmin(Vx, Px + W * (P.d - d));
            double ylo = fmax(Vy, Py - H * (P.d - d)), yhi = fmin(Py, Vy + H * (d - vb.d));
            int sx, sy;
            if (!fit_shift(o->v, xlo, xhi, ylo, yhi, &sx, &sy) || abs(sx) >= W || abs(sy) >= H) {
                node_free(o); continue; /* nothing to keep */
            }
            if (sx != 0 || sy != 0) node_shift(o, sx, sy);
            n = o;
        }
        SDL_UnlockMutex(mtx);
        if (!n) n = node_new(l, g, 1);
        P = n->v;
        path_insert(n);
    }
    if (sb > nodes[nnodes - 1]->s + 1e-9) path_insert(node_new(sb, vb, 0));
    /* deeper ones stay too, as after zooming out: the next steps in fit them */
    for (int i = 0; i < nold; i++) {
        if (!old[i]) continue;
        if (old[i]->s > sb + 1e-9) path_insert(old[i]);
        else { SDL_LockMutex(mtx); node_free(old[i]); SDL_UnlockMutex(mtx); }
    }
}

/* zooming out beyond the start of the path to vn (which contains the start) */
static void path_extend_back(view_t vn)
{
    double sn = s_of(vn), s0 = nodes[0]->s;
    view_t v0 = nodes[0]->v;
    /* the old start is superseded unless it is an integer level (or the only
       node); the path stays nested without it */
    if (nnodes > 1 && fabs(s0 - round(s0)) > 1e-9) {
        SDL_LockMutex(mtx);
        node_free(nodes[0]);
        memmove(nodes, nodes + 1, sizeof(nodes[0]) * --nnodes);
        SDL_UnlockMutex(mtx);
    }
    for (double l = ceil(sn + 1e-12); l < s0 - 1e-12; l++)
        path_insert(node_new(l, glide(vn, v0, (l - sn) / (s0 - sn)), 1));
    path_insert(node_new(sn, vn, 1));
}

/* keep the keyframe images within --history-mb: drop those farthest from
   the current level s.  Their nodes stay on the path as plain vertices, so
   zooming back there renders the screen afresh instead of showing them. */
static void hist_trim_locked(double s)  /* mtx held */
{
    while (hist_bytes > hist_max) {
        node_t *far = NULL;
        for (int i = 0; i < nnodes; i++)
            if (nodes[i]->img && (!far || fabs(nodes[i]->s - s) > fabs(far->s - s))) far = nodes[i];
        if (!far || fabs(far->s - s) < 3) break; /* keep the ones around s anyway */
        free(far->img); far->img = NULL; hist_bytes -= (size_t)W * H * 3;
        free(far->done); far->done = NULL;
        free(far->rx); far->rx = NULL;
        far->need = 0; far->ndone = 0; far->complete = 0; far->rev++;
    }
}

static void hist_trim(double s)
{
    SDL_LockMutex(mtx);
    hist_trim_locked(s);
    SDL_UnlockMutex(mtx);
}

/* restrict v to lie inside outer (keeps the path nested) */
static view_t clamp_inside(view_t v, view_t o)
{
    double rx = vdx(v.xl, o.xl), ry = vdx(v.yt, o.yt), mx = W * (o.d - v.d), my = H * (o.d - v.d);
    if (rx < 0 || rx > mx) { v.xl = o.xl; vmove(&v.xl, fmin(fmax(rx, 0), mx)); }
    if (ry > 0 || ry < -my) { v.yt = o.yt; vmove(&v.yt, fmin(fmax(ry, -my), 0)); }
    return v;
}

/* next keyframe to render in the background: the nearest one at or above the
   current position (coarser, needed first when zooming out), then deeper ones */
static node_t *next_keyframe(double s_tgt, const job_t *j)
{
    node_t *best = NULL;
    for (int i = 0; i < nnodes; i++) {
        node_t *n = nodes[i];
        if (!n->need || (n->complete && node_params_match(n, j))) continue;
        if (n->s <= s_tgt + 1e-9) best = n;               /* last one <= s_tgt */
        else if (!best) return n;
    }
    return best;
}

/* draw the keyframes relevant for view v.  They are picked fine to coarse,
   from two levels finer than the view on, each one only if it fills part of
   the screen the finer ones leave open, until the screen is covered; then
   drawn coarse to fine.  So every part of the screen shows the finest pixels
   there are for it: after a pan the uncovered strip shows the coarser
   keyframes' scaled-up pixels (they moved less than the screen: a pan of N
   pixels is N/2^k at k levels up), and parts a keyframe has not rendered yet
   (fast zooming leaves partial ones) come from further up the stack. */
#define CGX 48
#define CGY 27
static void draw_keyframes(SDL_Renderer *ren, view_t v, const job_t *j)
{
    double sd = s_of(v);
    int uploads = 2; /* per frame, to keep frames short */
    unsigned char cov[CGY][CGX] = { { 0 } }; /* screen cells wholly covered */
    int left = CGX * CGY, pick[NTC], np = 0;
    unsigned char picked[NTC] = { 0 }; /* copies to be drawn: not to be replaced */
    const double cw = (double)W / CGX, ch = (double)H / CGY;
    SDL_LockMutex(mtx);
    for (int i = nnodes - 1; i >= 0 && left > 0; i--) {
        node_t *n = nodes[i];
        if (n->s > sd + 2 || !n->rx || !node_params_match(n, j)) continue;
        int t = -1, lru = 0;
        for (int k = 0; k < NTC; k++) {
            if (tcache[k].id == n->id) { t = k; break; }
            if (picked[k]) continue;
            if (picked[lru] || tcache[k].lru < tcache[lru].lru) lru = k;
        }
        if ((t < 0 || tcache[t].rev != n->rev) && uploads > 0) {
            int any = n->ndone > 0;
            for (int y = 0; y < H && !any; y++) any = n->rx[2 * y + 1] > n->rx[2 * y];
            if (any) {
                uploads--;
                if (t < 0) t = lru;
                SDL_UpdateTexture(tcache[t].t, NULL, n->img, W * 3);
                tcache[t].id = n->id; tcache[t].rev = n->rev; tcache[t].v = n->v;
                tcache[t].complete = n->complete;
                memcpy(tcache[t].rx, n->rx, 2 * (size_t)H * sizeof(uint16_t));
            }
        }
        if (t < 0) continue; /* no copy yet (next frame): coarser ones cover meanwhile */
        tcache[t].lru = ++tc_clock;
        /* which open cells does the copy touch, which does it fill? */
        const view_t tv = tcache[t].v;
        const uint16_t *rx = tcache[t].rx;
        double a, b, q;
        if (!view_in(tv, v, &a, &b, &q)) continue;
        int adds = 0;
        for (int y = 0; y < H;) {
            int x0 = rx[2 * y], x1 = rx[2 * y + 1], e = y + 1;
            while (e < H && rx[2 * e] == x0 && rx[2 * e + 1] == x1) e++;
            double X0 = fmax((x0 - a) / q, 0), X1 = fmin((x1 - a) / q, W);
            double Y0 = fmax((y - b) / q, 0), Y1 = fmin((e - b) / q, H);
            y = e;
            if (!(x1 > x0 && X0 < X1 && Y0 < Y1)) continue;
            int ca = (int)(X0 / cw), cb = (int)ceil(X1 / cw), ra = (int)(Y0 / ch), rb = (int)ceil(Y1 / ch);
            for (int r = ra; r < rb && r < CGY; r++)
                for (int c = ca; c < cb && c < CGX; c++) {
                    if (cov[r][c]) continue;
                    adds = 1;
                    if (c * cw >= X0 && (c + 1) * cw <= X1 && r * ch >= Y0 && (r + 1) * ch <= Y1) {
                        cov[r][c] = 1; left--;
                    }
                }
        }
        if (adds) { pick[np++] = t; picked[t] = 1; }
        if (np == NTC) break; /* every copy in use: a further upload would replace one */
    }
    while (np > 0) {
        int t = pick[--np];
        const view_t tv = tcache[t].v;
        if (tcache[t].complete) { blit(ren, tcache[t].t, tv, v, 0, 0, W, H); continue; }
        /* runs of rows with the same valid columns; inset by half a texel where
           invalid texels are next to them (linear filtering) */
        const uint16_t *rx = tcache[t].rx;
        for (int y = 0; y < H;) {
            int x0 = rx[2 * y], x1 = rx[2 * y + 1], e = y + 1;
            while (e < H && rx[2 * e] == x0 && rx[2 * e + 1] == x1) e++;
            if (x1 > x0)
                blit(ren, tcache[t].t, tv, v, x0 > 0 ? x0 + 0.5 : 0, y > 0 ? y + 0.5 : 0,
                     x1 < W ? x1 - 0.5 : W, e < H ? e - 0.5 : H);
            y = e;
        }
    }
    SDL_UnlockMutex(mtx);
}

static void save_png(const char *name, const uint32_t *p, int w, int h)
{
    FILE *fp = fopen(name, "wb");
    if (!fp) { perror(name); return; }
    png_structp png = png_create_write_struct(PNG_LIBPNG_VER_STRING, NULL, NULL, NULL);
    png_infop info = png ? png_create_info_struct(png) : NULL;
    if (!info) { fclose(fp); fprintf(stderr, "libpng init failed\n"); return; }
    if (setjmp(png_jmpbuf(png))) { fclose(fp); fprintf(stderr, "png error\n"); return; }
    png_init_io(png, fp);
    png_set_IHDR(png, info, w, h, 8, PNG_COLOR_TYPE_RGB, PNG_INTERLACE_NONE,
                 PNG_COMPRESSION_TYPE_DEFAULT, PNG_FILTER_TYPE_DEFAULT);
    png_write_info(png, info);
    uint8_t *row = xmalloc(3 * (size_t)w);
    for (int y = 0; y < h; y++) {
        for (int x = 0; x < w; x++) {
            uint32_t c = p[(long)y * w + x];
            row[3 * x] = c >> 16; row[3 * x + 1] = c >> 8; row[3 * x + 2] = c;
        }
        png_write_row(png, row);
    }
    free(row);
    png_write_end(png, NULL);
    png_destroy_write_struct(&png, &info);
    fclose(fp);
    printf("saved %s\n", name);
}

static double zoom_pct = 20;       /* zoom step per wheel notch, percent */

/* print the parameters of view j, the same for mandel_sdl and mandel: this
   screen size, centre, width and the iteration count of that view, so
   mandel_sdl starts exactly there and mandel renders the same picture */
static void print_cmd(const job_t *j)
{
    char sh[64], extra[256] = "";
    if (j->shade && j->prec != PREC_FLOAT) snprintf(sh, sizeof sh, " --shade %s --de-px %g", shadename[j->shade], j->de_px);
    else snprintf(sh, sizeof sh, " --shade off");
    int n = 0;
    if (hue0 != 1000 || hstep != 70 || bright != 255 || dark != 255)
        n += snprintf(extra + n, sizeof extra - n, " --hue0 %d --hstep %d --bright %d --dark %d", hue0, hstep, bright, dark);
    if (iter_lv != 7.0) n += snprintf(extra + n, sizeof extra - n, " --iter-double %g", iter_lv);
    if (iter_max != 1000000) n += snprintf(extra + n, sizeof extra - n, " --iter-max %d", iter_max);
    if (zoom_pct != 20) snprintf(extra + n, sizeof extra - n, " --zoom %g", zoom_pct);
    char xs[800], ys[800], ws[64], prm[2048];
    fmt_coord(xs, sizeof xs, hp_addd(j->v.xl, j->v.d * W / 2, DSH), j->v.d);
    fmt_coord(ys, sizeof ys, hp_addd(j->v.yt, -j->v.d * H / 2, DSH), j->v.d);
    fmt_scaled(ws, sizeof ws, j->v.d * W, 17);
    snprintf(prm, sizeof prm, "--x %s --y %s --width %s --size %dx%d --iter %d%s%s%s",
             xs, ys, ws, W, H, iter_at(j->maxit, j->v),
             j->prec == PREC_X87 ? " --x87" : j->prec == PREC_FLOAT ? " --float" : "", sh, extra);
    printf("./mandel_sdl %s\n./mandel %s --ss 2 -o out.png\n", prm, prm);
    fflush(stdout);
}

static void usage(void)
{
    fprintf(stderr,
        "usage: mandel_sdl [options]\n"
        "  --x X --y Y         centre (default -0.5 0), any number of digits\n"
        "  --width S           visible complex width (default 3.5, or fits height 3)\n"
        "                      With --double, zooming goes on to about 1e-590 wide,\n"
        "                      using perturbation beyond the precision of double\n"
        "  --iter N            max iterations at the home view (default 1000)\n"
        "  --iter-double L     ... doubling every L zoom levels (factor 2 each;\n"
        "                      default 7, 0 = fixed), up to\n"
        "  --iter-max N        ... at most N (default 1000000; up to 2147483645)\n"
        "  --zoom PCT          zoom step per wheel notch in percent (default 20)\n"
        "  --double | --float | --x87   iteration precision (default --double)\n"
        "  --shade M           dark|light|off: fade pixels closer to the set than\n"
        "                      --de-px pixels to black/white (default light;\n"
        "                      not with --float)\n"
        "  --de-px F           distance threshold in pixels (default 1)\n"
        "  --hue0 H --hstep S --bright B --dark D   palette (default 1000 70 255 255)\n"
        "  --size WxH          windowed with W x H pixels instead of full screen\n"
        "  --history-mb N      RAM for the zoom history's keyframes (default 2048)\n"
        "`p` and `s` print these parameters for a view; mandel takes them too.\n");
    exit(1);
}

int main(int argc, char **argv)
{
    hp_t cx = hp_from_d(-0.5, 0), cy = hp_from_d(0, 0);
    double width = 0, de_px = 1.0;   /* width: scaled */
    int maxit = 1000, prec = PREC_DOUBLE, win_w = 0, win_h = 0, shade = SHADE_LIGHT;
    for (int i = 1; i < argc; i++) {
        const char *a = argv[i];
#define ARG (i + 1 < argc ? argv[++i] : (usage(), ""))
        if (!strcmp(a, "--x")) cx = arg_hp(a, ARG);
        else if (!strcmp(a, "--y")) cy = arg_hp(a, ARG);
        else if (!strcmp(a, "--width")) width = arg_width(a, ARG);
        else if (!strcmp(a, "--history-mb")) hist_max = (size_t)arg_long(a, ARG, 64, 1 << 24) << 20;
        else if (!strcmp(a, "--iter")) maxit = (int)arg_long(a, ARG, 1, MAXIT_MAX);
        else if (!strcmp(a, "--iter-max")) iter_max = (int)arg_long(a, ARG, 1, MAXIT_MAX);
        else if (!strcmp(a, "--iter-double")) iter_lv = arg_double(a, ARG);
        else if (!strcmp(a, "--zoom")) zoom_pct = arg_double(a, ARG);
        else if (!strcmp(a, "--double")) prec = PREC_DOUBLE;
        else if (!strcmp(a, "--float")) prec = PREC_FLOAT;
        else if (!strcmp(a, "--x87")) prec = PREC_X87;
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
        else if (!strcmp(a, "--size")) {
            char tail;
            if (sscanf(ARG, "%dx%d%c", &win_w, &win_h, &tail) != 2 || win_w < 1 || win_h < 1) {
                fprintf(stderr, "--size: expected WxH with W,H >= 1\n"); return 1;
            }
        }
        else usage();
    }
    if (!(zoom_pct > 0 && zoom_pct < 100)) { fprintf(stderr, "--zoom must be between 0 and 100\n"); return 1; }
    if (!(de_px > 0)) { fprintf(stderr, "--de-px must be > 0\n"); return 1; }
    if (!(iter_lv >= 0 && iter_lv < 1e6)) { fprintf(stderr, "--iter-double must be >= 0\n"); return 1; }
    if (width < 0) { fprintf(stderr, "--width must be > 0\n"); return 1; }
    if (width > 0 && log2(width) - DSH - log2(16384) < -DEEP_MAX_E) { fprintf(stderr, "--width: too deep\n"); return 1; }
    {
        /* started from the Finder (Mandel.app) the working directory is "/",
           where `s` cannot save: use the Pictures folder there */
        char cwd[2];
        const char *pic;
        if (getcwd(cwd, sizeof cwd) && (pic = SDL_GetUserFolder(SDL_FOLDER_PICTURES)) && chdir(pic) == 0)
            fprintf(stderr, "saving PNGs to %s\n", pic);
    }

    simd_level(); /* detect the CPU once, before the render thread starts */
    if (!SDL_Init(SDL_INIT_VIDEO)) { fprintf(stderr, "SDL_Init: %s\n", SDL_GetError()); return 1; }
    SDL_Window *win;
    if (win_w > 0)
        win = SDL_CreateWindow("mandel", win_w, win_h, SDL_WINDOW_HIGH_PIXEL_DENSITY | SDL_WINDOW_RESIZABLE);
    else {
        /* borderless full screen at the desktop resolution */
        const SDL_DisplayMode *dm = SDL_GetDesktopDisplayMode(SDL_GetPrimaryDisplay());
        int dw = dm ? dm->w : 1280, dh = dm ? dm->h : 800;
        win = SDL_CreateWindow("mandel", dw, dh, SDL_WINDOW_FULLSCREEN | SDL_WINDOW_HIGH_PIXEL_DENSITY);
    }
    if (!win) { fprintf(stderr, "SDL_CreateWindow: %s\n", SDL_GetError()); return 1; }
    SDL_Renderer *ren = SDL_CreateRenderer(win, NULL);
    if (!ren) { fprintf(stderr, "SDL_CreateRenderer: %s\n", SDL_GetError()); return 1; }
    SDL_SetRenderVSync(ren, 1);

    if (getenv("MANDEL_SLOW_US")) slow_us = atol(getenv("MANDEL_SLOW_US"));
    mtx = SDL_CreateMutex();
    cond = SDL_CreateCondition();
    SDL_SyncWindow(win);
    int nw, nh, ww, wh;
    SDL_GetRenderOutputSize(ren, &nw, &nh);
    SDL_GetWindowSize(win, &ww, &wh);
    if (win_w > 0 && (nw != win_w || nh != win_h) && nw > 0 && nh > 0) {
        /* --size is in pixels, the window in window units (high density
           displays have more pixels per unit) */
        SDL_SetWindowSize(win, (int)lround((double)win_w * ww / nw), (int)lround((double)win_h * wh / nh));
        SDL_SyncWindow(win);
        SDL_GetRenderOutputSize(ren, &nw, &nh);
        SDL_GetWindowSize(win, &ww, &wh);
    }
    double pxscale = ww > 0 ? (double)nw / ww : 1.0; /* window coords -> pixels */
    set_size(ren, nw, nh);
    fprintf(stderr, "render size %dx%d (%.2f px per window unit), %s kernels\n", W, H, pxscale, simd_name());

    /* the home view: the start view given, else the whole set */
    view_t home;
    home.d = width > 0 ? width / W : ldexp(fmax(3.5 / W, 3.0 / H), DSH);
    home.xl = hp_addd(cx, -home.d * W / 2, DSH);
    home.yt = hp_addd(cy, home.d * H / 2, DSH);
    job_t job = { home, maxit, prec, H / 2, shade, de_px, 0 };
    view_t disp = home;  /* display view, animates toward job.v */
    dref = home.d;
    path_reset(home);
    double s_tgt = s_of(home);       /* position of the target on the path */
    int fg_gen = submit(&job);       /* generation of the latest screen render */
    int copied_gen = -1;             /* finished screen render already offered to the path */

    double last_time = 0;
    int dragging = 0, running = 1, title_dirty = 1;
    double pan_dx = 0, pan_dy = 0;   /* pan of this batch of events, complex units */
    view_t pan_raw = home, pan_last = home; /* unsnapped pan target; job.v it gave */
    int pan_valid = 0;
    float mouse_y = H / 2.0f;
    const char *precname[] = {"double", "float", "x87"};
    Uint64 tprev = SDL_GetPerformanceCounter();

    while (running) {
        SDL_Event e;
        int changed = 0, panned = 0, animating = !views_close(disp, job.v);
        if (SDL_WaitEventTimeout(&e, animating ? 1 : 15)) do {
            switch (e.type) {
            case SDL_EVENT_QUIT: running = 0; break;
            case SDL_EVENT_WINDOW_PIXEL_SIZE_CHANGED:
                SDL_GetRenderOutputSize(ren, &nw, &nh);
                SDL_GetWindowSize(win, &ww, &wh);
                pxscale = ww > 0 ? (double)nw / ww : 1.0;
                if (nw > 0 && nh > 0 && (nw != W || nh != H)) {
                    /* keep center and scale; re-fit the home view */
                    hp_t xc = hp_addd(job.v.xl, job.v.d * W / 2, DSH), yc = hp_addd(job.v.yt, -job.v.d * H / 2, DSH);
                    hp_t hx = hp_addd(home.xl, home.d * W / 2, DSH), hy = hp_addd(home.yt, -home.d * H / 2, DSH);
                    stop_thread();
                    path_remove_from(0);   /* keyframe images have the old size */
                    set_size(ren, nw, nh);
                    job.v.xl = hp_addd(xc, -job.v.d * W / 2, DSH); job.v.yt = hp_addd(yc, job.v.d * H / 2, DSH);
                    disp = job.v;
                    if (width <= 0) home.d = ldexp(fmax(3.5 / W, 3.0 / H), DSH);
                    home.xl = hp_addd(hx, -home.d * W / 2, DSH); home.yt = hp_addd(hy, home.d * H / 2, DSH);
                    dref = home.d; /* keyframes stay at whole levels relative to home */
                    path_reset(job.v); s_tgt = s_of(job.v);
                    changed = 1;
                }
                break;
            case SDL_EVENT_KEY_DOWN:
                switch (e.key.key) {
                case SDLK_ESCAPE: case SDLK_Q: running = 0; break;
                case SDLK_PLUS: case SDLK_EQUALS: case SDLK_KP_PLUS:
                    if (job.maxit <= MAXIT_MAX / 2) { job.maxit *= 2; changed = 1; } break;
                case SDLK_MINUS: case SDLK_KP_MINUS:
                    if (job.maxit > 1) { job.maxit /= 2; changed = 1; } break;
                case SDLK_1: job.prec = PREC_DOUBLE; changed = 1; break;
                case SDLK_2: case SDLK_3: {
                    /* float and x87 can't go as deep as double (perturbation) */
                    int p = e.key.key == SDLK_2 ? PREC_FLOAT : PREC_X87;
                    hp_t tcx, tcy;
                    double mag;
                    view_centre(&job.v, W, H, 1, &tcx, &tcy, &mag);
                    if (job.v.d < ldexp(mag * (p == PREC_FLOAT ? 1.2e-7 : 2.2e-16), DSH)) {
                        printf("%s: too deep for this view, zoom out first\n", p == PREC_FLOAT ? "float" : "x87");
                        fflush(stdout); break;
                    }
                    job.prec = p; changed = 1; break;
                }
                case SDLK_R: job.v = home; path_reset(home); s_tgt = s_of(home); changed = 1; break;
                case SDLK_C: job.shade = (job.shade + 1) % 3; changed = 1; break;
                case SDLK_LEFTBRACKET: job.de_px /= 1.5; changed = 1; break;
                case SDLK_RIGHTBRACKET: job.de_px *= 1.5; changed = 1; break;
                case SDLK_P: print_cmd(&job); break;
                case SDLK_S: {
                    /* save the finished screen render, and describe exactly that
                       render (the target may already have moved on in this batch
                       of events).  Background keyframe jobs never write pix. */
                    SDL_LockMutex(mtx);
                    if (!(pub_gen == fg_gen && pub_time > 0)) {
                        SDL_UnlockMutex(mtx);
                        printf("still rendering - try again when done\n"); fflush(stdout); break;
                    }
                    job_t pj = { .v = pub_view, .maxit = pub_maxit, .prec = pub_prec,
                                 .shade = pub_shade, .de_px = pub_de_px };
                    /* the file name has the centre rounded to double (the
                       exact one, maybe hundreds of digits, is printed) */
                    char name[256], ws[48], hs[16] = "";
                    hp_t scx = hp_addd(pj.v.xl, pj.v.d * W / 2, DSH), scy = hp_addd(pj.v.yt, -pj.v.d * H / 2, DSH);
                    fmt_scaled(ws, sizeof ws, pj.v.d * W, 6);
                    if (view_deep(PREC_DOUBLE, pj.v.d, 1.0)) {
                        /* there %.17g does not tell nearby views apart: add a
                           hash of the exact centre */
                        uint64_t hsh = 1469598103934665603ull;
                        for (int k = 0; k < HP_N; k++) hsh = (hsh ^ scx.l[k] ^ scy.l[k] * 31) * 1099511628211ull;
                        snprintf(hs, sizeof hs, "_%08x", (unsigned)(hsh ^ hsh >> 32));
                    }
                    snprintf(name, sizeof name, "mandel%+.17g%+.17g_w%s%s_i%d.png",
                             hp_to_d(scx, 0), hp_to_d(scy, 0), ws, hs, iter_at(pj.maxit, pj.v));
                    save_png(name, pix, W, H);
                    SDL_UnlockMutex(mtx);
                    print_cmd(&pj);
                    break;
                }
                }
                break;
            case SDL_EVENT_MOUSE_WHEEL: {
                float wy = e.wheel.y;
                if (e.wheel.direction == SDL_MOUSEWHEEL_FLIPPED) wy = -wy;
                if (wy == 0) break;
                double mx = e.wheel.mouse_x * pxscale, my = e.wheel.mouse_y * pxscale;
                mouse_y = (float)my;
                double step = wy * log2(1.0 / (1.0 - zoom_pct / 100.0)); /* in levels; > 0: in */
                /* the history has at most MAXNODES nodes; with the zoom limits below
                   it stays far smaller, but never let an insert fail silently */
                if (nnodes + (int)fabs(step) + 3 > MAXNODES) break;
                if (step < 0) {
                    if (s_tgt + step >= nodes[0]->s - 1e-12) {
                        /* walk back along the zoom history: no pointer, no new pixels */
                        s_tgt = fmax(s_tgt + step, nodes[0]->s);
                        job.v = path_view(s_tgt);
                    } else {
                        /* beyond the start of the history: zoom out at the pointer
                           (the new view contains the start) and extend the path */
                        view_t b = nodes[0]->v;
                        double f = exp2(nodes[0]->s - (s_tgt + step));
                        /* no further out than 4x the home view: nothing to see, and
                           every level would cost another keyframe */
                        double dmax = ldexp(4 * fmax(3.5 / W, 3.0 / H), DSH);
                        if (b.d * f > dmax) f = dmax / b.d;
                        if (f <= 1 + 1e-9) break;
                        view_t nv = b;
                        nv.d = b.d * f;
                        vmove(&nv.xl, mx * (b.d - nv.d));
                        vmove(&nv.yt, -my * (b.d - nv.d));
                        path_extend_back(nv);
                        s_tgt = nodes[0]->s;
                        job.v = nv;
                    }
                } else {
                    view_t tv = path_view(s_tgt);
                    double nd = tv.d * exp2(-step);
                    /* don't zoom past the precision of the arithmetic: for double
                       (perturbation) that of the 2048-bit coordinates, for float and
                       x87 that of c as a double.  The set's boundary has |c| >= 0.25,
                       so near the origin there is nothing to resolve: a floor of 1
                       bounds the depth (x87: about 44 levels) */
                    hp_t tcx, tcy;
                    double mag;
                    view_centre(&tv, W, H, 1, &tcx, &tcy, &mag);
                    double lim = job.prec == PREC_DOUBLE ? ldexp(1, DSH - DEEP_MAX_E)
                               : ldexp(mag * (job.prec == PREC_FLOAT ? 1.2e-7 : 2.2e-16), DSH);
                    if (nd < lim) nd = lim;
                    if (nd >= tv.d * (1 - 1e-9)) break;
                    /* the point under the pointer *as currently displayed* stays put,
                       but the new view must lie inside the current one (nested path) */
                    view_t nv = disp;
                    nv.d = nd;
                    vmove(&nv.xl, mx * (disp.d - nd));
                    vmove(&nv.yt, -my * (disp.d - nd));
                    nv = clamp_inside(nv, tv);
                    path_extend_fwd(tv, s_tgt, nv);
                    s_tgt = s_of(nv);
                    job.v = nv;
                }
                changed = 1;
                break;
            }
            case SDL_EVENT_MOUSE_BUTTON_DOWN:
                if (e.button.button == SDL_BUTTON_LEFT) dragging = 1;
                break;
            case SDL_EVENT_MOUSE_BUTTON_UP:
                if (e.button.button == SDL_BUTTON_LEFT) dragging = 0;
                break;
            case SDL_EVENT_MOUSE_MOTION:
                mouse_y = e.motion.y * (float)pxscale;
                if (dragging && (e.motion.xrel != 0 || e.motion.yrel != 0)) {
                    /* panning follows the pointer directly: shift both views */
                    double dx = e.motion.xrel * pxscale, dy = e.motion.yrel * pxscale;
                    pan_dx += dx * disp.d; pan_dy += dy * disp.d;
                    vmove(&disp.xl, -dx * disp.d); vmove(&disp.yt, dy * disp.d);
                    changed = panned = 1;
                }
                break;
            }
        } while (running && SDL_PollEvent(&e));
        if (!running) break;
        if (panned) {
            /* the target moves by whole pixels of the last render, so the new
               render can take over the overlap and compute only the strip
               uncovered at the edge; pan_raw keeps the exact position, so slow
               drags still move */
            if (!pan_valid || memcmp(&job.v, &pan_last, sizeof job.v)) pan_raw = job.v;
            vmove(&pan_raw.xl, -pan_dx); vmove(&pan_raw.yt, pan_dy);
            pan_dx = pan_dy = 0;
            job.v = pan_raw;
            if (cur_gen_tex >= 0 && fabs(cur_view.d - job.v.d) <= 1e-9 * job.v.d) {
                job.v.d = cur_view.d;
                double ox = round(vdx(job.v.xl, cur_view.xl) / job.v.d), oy = round(vdx(job.v.yt, cur_view.yt) / job.v.d);
                job.v.xl = cur_view.xl; vmove(&job.v.xl, ox * job.v.d);
                job.v.yt = cur_view.yt; vmove(&job.v.yt, oy * job.v.d);
            }
            pan_last = job.v; pan_valid = 1;
            path_pan(job.v); s_tgt = s_of(job.v); /* keeps the coarser keyframes */
        }
        if (changed) {
            hist_trim(s_tgt);
            job.focus_row = (int)mouse_y;
            job.bg_node = 0;
            fg_gen = submit(&job);
            title_dirty = 1;
        }

        /* animate the display view */
        Uint64 tnow = SDL_GetPerformanceCounter();
        double dt = (double)(tnow - tprev) / SDL_GetPerformanceFrequency();
        tprev = tnow;
        if (dt > 0.1) dt = 0.1;
        if (views_close(disp, job.v)) disp = job.v;
        else disp = glide(disp, job.v, 1.0 - exp(-dt / ANIM_TAU));

        /* pull finished bands from the render thread */
        SDL_LockMutex(mtx);
        if (pub_gen >= 0 && pub_gen != cur_gen_tex) {
            bake(ren); /* keep what the cancelled/finished render produced */
            cur_gen_tex = pub_gen; cur_view = pub_view;
            cur_maxit = pub_maxit; cur_prec = pub_prec; cur_shade = pub_shade; cur_de_px = pub_de_px;
            memset(cur_up, 0, sizeof cur_up);
            cur_nup = 0; cur_baked = 0;
        }
        if (pub_gen == cur_gen_tex && !cur_baked) {
            for (int b = 0; b < NB; b++) {
                if (pub_done[b] && !cur_up[b]) {
                    int y0 = b * BAND, nb = H - y0 < BAND ? H - y0 : BAND;
                    SDL_Rect r = { 0, y0, W, nb };
                    SDL_UpdateTexture(cur, &r, pix + (long)y0 * W, W * 4);
                    cur_up[b] = 1; cur_nup++;
                }
            }
            if (pub_time > 0 && pub_time != last_time) { last_time = pub_time; title_dirty = 1; }
        }
        /* a finished screen render whose view is a keyframe completes that keyframe */
        if (pub_gen == fg_gen && pub_time > 0 && copied_gen != pub_gen) {
            copied_gen = pub_gen;
            for (int i = 0; i < nnodes; i++) {
                node_t *n = nodes[i];
                if (!n->need || (n->complete && node_params_match(n, &job))) continue;
                if (memcmp(&n->v, &pub_view, sizeof(view_t)) != 0) continue;
                if (!node_alloc(n)) break;
                for (long p = 0; p < (long)W * H; p++) {
                    uint32_t c = pix[p];
                    n->img[3 * p] = c >> 16; n->img[3 * p + 1] = c >> 8; n->img[3 * p + 2] = c;
                }
                node_set_valid(n, 1);
                n->maxit = pub_maxit; n->prec = pub_prec; n->shade = pub_shade; n->de_px = pub_de_px;
            }
            hist_trim_locked(s_tgt);
        }
        /* render thread idle: fill the next missing keyframe in the background */
        node_t *bgn = (thread_idle && taken_gen == req_gen) ? next_keyframe(s_tgt, &job) : NULL;
        if (bgn) {
            int fresh = !bgn->rx;
            if (!node_alloc(bgn)) { bgn->need = 0; bgn = NULL; }
            else if (fresh || !node_params_match(bgn, &job)) {
                node_set_valid(bgn, 0);
                bgn->maxit = job.maxit; bgn->prec = job.prec; bgn->shade = job.shade; bgn->de_px = job.de_px;
            }
            /* within --history-mb: this one goes again if it is the farthest */
            hist_trim_locked(s_tgt);
            if (bgn && !bgn->img) bgn = NULL;
        }
        SDL_UnlockMutex(mtx);
        if (bgn) {
            job_t bj = job;
            bj.v = bgn->v; bj.bg_node = bgn->id; bj.focus_row = 0;
            submit(&bj);
            title_dirty = 1;
        }
        if (cur_nup == NB && !cur_baked) bake(ren); /* complete: becomes a layer */

        /* draw: layers scaled into the display view, bands in progress on top */
        SDL_SetRenderDrawColor(ren, 0, 0, 0, 255);
        SDL_RenderClear(ren);
        /* back to front: stale layers, layers that would be magnified > 2x,
           keyframes (the zoom history), sharp layers, the render in progress */
        int cur_stretched = cur_view.d > 2.0001 * disp.d;
        draw_layers(ren, disp, &job, LS_STALE);
        draw_layers(ren, disp, &job, LS_STRETCHED);
        if (!cur_baked && cur_stretched) draw_bands(ren, disp);
        draw_keyframes(ren, disp, &job);
        draw_layers(ren, disp, &job, LS_SHARP);
        if (!cur_baked && !cur_stretched) draw_bands(ren, disp);
        SDL_RenderPresent(ren);

        if (title_dirty) {
            char t[320];
            int busy = !(cur_gen_tex == fg_gen && cur_baked);
            int nk = 0, nk_done = 0;
            SDL_LockMutex(mtx);
            for (int i = 0; i < nnodes; i++)
                if (nodes[i]->need) { nk++; nk_done += nodes[i]->complete && node_params_match(nodes[i], &job); }
            int bg_busy = !thread_idle || taken_gen != req_gen;
            SDL_UnlockMutex(mtx);
            hp_t tcx, tcy;
            double mag;
            char ws[48], zs[48];
            view_centre(&job.v, W, H, 1, &tcx, &tcy, &mag);
            tcx = hp_addd(job.v.xl, job.v.d * W / 2, DSH); /* the centre as `p` prints it */
            tcy = hp_addd(job.v.yt, -job.v.d * H / 2, DSH);
            fmt_scaled(ws, sizeof ws, job.v.d * W, 3);
            fmt_pow2(zs, sizeof zs, log2(home.d) - log2(job.v.d));
            snprintf(t, sizeof t, "mandel  x=%.15g y=%.15g  width=%s  zoom=%sx  iter=%d  %s%s%s%s  shade=%s  "
                     "history %d/%d levels %.0f MB  %s",
                     hp_to_d(tcx, 0), hp_to_d(tcy, 0), ws, zs, iter_at(job.maxit, job.v), precname[job.prec],
                     job.prec == PREC_X87 ? "" : "/", job.prec == PREC_X87 ? "" : simd_name(),
                     view_deep(job.prec, job.v.d, mag) ? " perturbation" : "",
                     job.prec == PREC_FLOAT ? "n/a" : shadename[job.shade],
                     nk_done, nk, hist_bytes / 1048576.0, busy ? "rendering..." : "");
            if (!busy) snprintf(t + strlen(t), sizeof t - strlen(t), "%.2fs", last_time);
            SDL_SetWindowTitle(win, t);
            title_dirty = busy || bg_busy || nk_done < nk; /* keep refreshing until done */
        }
    }

    stop_thread();
    path_remove_from(0);
    for (int i = 0; i < NTC; i++) { SDL_DestroyTexture(tcache[i].t); free(tcache[i].rx); }
    SDL_DestroyTexture(cur);
    for (int i = 0; i < NL; i++) SDL_DestroyTexture(layers[i].t);
    SDL_DestroyRenderer(ren);
    SDL_DestroyWindow(win);
    SDL_Quit();
    return 0;
}
