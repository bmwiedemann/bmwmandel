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
 *   left drag        pan (starts a new zoom history); moves by whole pixels,
 *                    so only the strip uncovered at the edge is computed
 *   + / -            double / halve max iterations
 *   1 / 2 / 3        precision: double / float (both SIMD) / x87 80-bit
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
 * as RGB in system RAM (W*H*3 bytes each, about 44 levels at most with double
 * precision).  Zooming out walks back along the path (independent of the
 * pointer), so it needs no new computation and never stretches a pixel by more
 * than 2x.  Zooming in at the pointer truncates the path beyond the current
 * position; panning, 'r' and resizing start a new path.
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

#include "mandel_core.h"

#define BAND 16          /* rows per band */
#define MAXBANDS 1024
#define ANIM_TAU 0.09    /* seconds, time constant of the zoom/pan animation */

/* a view: pixel (px,py) <-> c = (xl + px*d) + i*(yt - py*d) */
typedef struct { double xl, yt, d; } view_t;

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
static double s_of(view_t v) { return log2(dref / v.d); }

/* iteration depth follows the zoom: the base count (--iter, '+'/'-') applies
   at the home view and doubles every iter_lv levels deeper, continuously, so
   zooming in raises it smoothly and zooming out lowers it again.  Images are
   compared by their base count: each one has the depth that belongs to its
   own view.  iter_lv = 0 keeps the count fixed. */
static double iter_lv = 7.0;
static int iter_at(int base, view_t v)
{
    if (iter_lv <= 0) return base;
    double it = base * exp2(fmax(0.0, s_of(v)) / iter_lv);
    return it < INSIDE - 1 ? (int)lround(it) : (int)INSIDE - 1;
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
static unsigned char pub_done[MAXBANDS];
static int pub_ndone;
static double pub_spent;          /* seconds computed so far for these bands */
static double pub_time;           /* seconds for the finished render, else 0 */

/* earlier screen renders, finished or cancelled part way, kept by the render
   thread (only it uses them).  When the target comes back to one of them --
   zooming in and out again -- its bands are taken over: no work is lost, and
   a finished one is done at once instead of being computed again. */
#define NSHOT 4
typedef struct {
    uint32_t *pix;       /* W*H, NULL until first used */
    int valid; unsigned age;
    view_t v; int maxit, prec, shade; double de_px;
    unsigned char done[MAXBANDS]; int ndone; double spent;
} shot_t;
static shot_t shots[NSHOT];
static unsigned shot_age;
static int src_shot = -1;         /* shot the current screen job copies from, shifted */
static int src_ox, src_oy;        /* by this many pixels: new (x,y) = shot (x+ox, y+oy) */

/* path nodes (zoom history).  The list and the image fields are modified
   under mtx; the render thread looks nodes up by id under mtx only. */
typedef struct {
    int id;
    double s;            /* zoom level, log2(dref / v.d) */
    view_t v;
    int need;            /* keyframe: an image is wanted (else just a path vertex) */
    uint8_t *img;        /* W*H*3 RGB, NULL until a render starts */
    unsigned char *done; /* NB band flags */
    int ndone, complete;
    int maxit, prec, shade; double de_px; /* parameters img is rendered with */
} node_t;
#define MAXNODES 512
static node_t *nodes[MAXNODES];
static int nnodes, node_next_id = 1;
static size_t hist_bytes;        /* RAM used by keyframe images */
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

static uint32_t *palette;         /* ARGB per iteration count; only the render thread */
static int pal_maxit = -1;
static int hue0 = 1000, hstep = 70, bright = 255, dark = 255;

static void build_palette(int maxit)
{
    if (maxit == pal_maxit) return;
    if (!palette) palette = xmalloc(sizeof(uint32_t) * (INSIDE + 1));
    for (int n = 0; n <= (int)INSIDE; n++)
        palette[n] = 0xFF000000u | ((n >= maxit) ? 0 : ucolor((long)hue0 + (long)n * hstep, dark, bright));
    pal_maxit = maxit;
}

/* do two views differ by less than 1/20 pixel anywhere on screen? */
static int views_close(view_t s, view_t t)
{
    double eps = 0.05 * t.d;
    return fabs(s.xl - t.xl) < eps && fabs(s.yt - t.yt) < eps && fabs(s.d - t.d) * (W + H) < eps;
}

/* render thread, mtx held: a new screen job replaces the published render.
   That one goes to a shot (if it has any bands); the new job starts from a
   shot or complete keyframe of (practically) the same view, if there is one. */
static void start_screen_job(const job_t *j, int gen)
{
    if (pub_gen >= 0 && pub_ndone > 0) {
        /* replace a free slot, else the least complete (then oldest) one: a
           drag cancels many renders after a few bands, and those must not
           push out the finished render they are shifted copies of */
        int k = 0;
        for (int i = 1; i < NSHOT; i++)
            if (shots[k].valid && (!shots[i].valid || shots[i].ndone < shots[k].ndone ||
                                   (shots[i].ndone == shots[k].ndone && shots[i].age < shots[k].age))) k = i;
        shot_t *o = &shots[k];
        if (!o->pix) o->pix = xmalloc(sizeof(uint32_t) * W * H);
        uint32_t *t = o->pix; o->pix = pix; pix = t;
        o->valid = 1; o->age = ++shot_age;
        o->v = pub_view; o->maxit = pub_maxit; o->prec = pub_prec; o->shade = pub_shade; o->de_px = pub_de_px;
        memcpy(o->done, pub_done, sizeof pub_done); o->ndone = pub_ndone; o->spent = pub_spent;
    }
    pub_gen = gen; pub_view = j->v; pub_time = 0; pub_spent = 0; pub_ndone = 0;
    pub_maxit = j->maxit; pub_prec = j->prec; pub_shade = j->shade; pub_de_px = j->de_px;
    memset(pub_done, 0, sizeof pub_done);
    for (int i = 0; i < NSHOT; i++) {
        shot_t *o = &shots[i];
        if (!o->valid || !views_close(o->v, j->v) ||
            !same_look(o->maxit, o->prec, o->shade, o->de_px, j->maxit, j->prec, j->shade, j->de_px)) continue;
        uint32_t *t = o->pix; o->pix = pix; pix = t;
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
            pub_view = n->v;
            memset(pub_done, 1, NB); pub_ndone = NB; pub_spent = 0;
            break;
        }
    }
    /* panned: an earlier render on the same pixel grid, shifted by whole
       pixels, supplies the overlapping part (the pan snaps to that grid) */
    src_shot = -1;
    if (pub_ndone == 0) {
        double best = 0;
        for (int i = 0; i < NSHOT; i++) {
            shot_t *o = &shots[i];
            if (!o->valid || fabs(o->v.d - j->v.d) > 1e-9 * j->v.d ||
                !same_look(o->maxit, o->prec, o->shade, o->de_px, j->maxit, j->prec, j->shade, j->de_px)) continue;
            double fx = (j->v.xl - o->v.xl) / j->v.d, fy = (o->v.yt - j->v.yt) / j->v.d;
            long ox = lround(fx), oy = lround(fy);
            if (fabs(fx - ox) > 1e-3 || fabs(fy - oy) > 1e-3 || labs(ox) >= W || labs(oy) >= H) continue;
            double score = (double)o->ndone * (W - labs(ox)) * (H - labs(oy));
            if (score > best) { best = score; src_shot = i; src_ox = (int)ox; src_oy = (int)oy; }
        }
    }
    if (pub_ndone == NB) pub_time = fmax(pub_spent, 1e-6);
}

/* shifted reuse (render thread): is row y of the new render in the source,
   and which columns [*x0,*x1) of it? */
static int src_row(int y, int *x0, int *x1)
{
    int ys = y + src_oy;
    if (src_shot < 0 || ys < 0 || ys >= H || !shots[src_shot].done[ys / BAND]) return 0;
    *x0 = src_ox < 0 ? -src_ox : 0;
    *x1 = src_ox > 0 ? W - src_ox : W;
    return 1;
}

static void src_copy_row(uint32_t *dst, int y, int x0, int x1)
{
    memcpy(dst + x0, shots[src_shot].pix + (long)(y + src_oy) * W + x0 + src_ox, sizeof(uint32_t) * (x1 - x0));
}

static long slow_us;              /* MANDEL_SLOW_US: delay per band, to test slow renders */

static int render_thread(void *arg)
{
    (void)arg;
    itype *it = xmalloc(sizeof(itype) * W * BAND);
    uint8_t *wt = xmalloc((size_t)W * BAND);
    uint32_t *band = xmalloc(sizeof(uint32_t) * W * BAND);
    int last = -1;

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
        rowfn_t rowfn = pick_rowfn(job.prec);
        rowdefn_t rowde = job.shade ? pick_rowdefn(job.prec) : NULL;
        const double inv_thr = 1.0 / (job.de_px * job.v.d);
        const view_t v = job.v;
        const int maxit = iter_at(job.maxit, v);
        build_palette(maxit);

        /* band order: start at the focus band, then alternate outward */
        int fb = job.focus_row / BAND;
        const double spent0 = pub_spent; /* screen job: time of the bands taken over */
        if (!bg && src_shot >= 0) {
            /* panned: bands wholly inside the old image are copied first; then
               the work starts at the old edge and goes into the new area */
            for (int b = 0; b < NB; b++) {
                int y0 = b * BAND, nb = H - y0 < BAND ? H - y0 : BAND, all = !src_ox, x0, x1;
                for (int j = 0; j < nb && all; j++) all = src_row(y0 + j, &x0, &x1);
                if (!all) continue;
                SDL_LockMutex(mtx);
                for (int j = 0; j < nb; j++) src_copy_row(pix + (long)(y0 + j) * W, y0 + j, 0, W);
                pub_done[b] = 1;
                if (++pub_ndone == NB) pub_time = fmax(pub_spent, 1e-6);
                SDL_UnlockMutex(mtx);
            }
            if (src_oy > 0) fb = (H - src_oy) / BAND;
            else if (src_oy < 0) fb = (-src_oy - 1) / BAND;
        }
        if (fb < 0) fb = 0;
        if (fb >= NB) fb = NB - 1;
        for (int k = 0, done = 0; done < NB; k++) {
            int b = (k & 1) ? fb + (k + 1) / 2 : fb - k / 2;
            if (b < 0 || b >= NB) { if (k > 2 * NB) break; continue; }
            done++;
            int y0 = b * BAND, nb = H - y0 < BAND ? H - y0 : BAND;
            if (!bg && pub_done[b]) continue; /* taken over from an earlier render */
            if (bg) { /* keyframe: skip bands rendered earlier (resumed job) */
                SDL_LockMutex(mtx);
                node_t *nd = find_node(bg);
                int skip = nd && node_params_match(nd, &job) ? nd->done[b] : -1;
                SDL_UnlockMutex(mtx);
                if (skip < 0) break;   /* node gone or parameters changed */
                if (skip) continue;
            }
            /* panned: the part of the band inside the old image is copied,
               only the rest is computed (the columns [kx0[j],kx1[j])) */
            int kx0[BAND], kx1[BAND];
            for (int j = 0; j < nb; j++) {
                kx0[j] = kx1[j] = 0;
                if (!bg && src_row(y0 + j, &kx0[j], &kx1[j]))
                    src_copy_row(band + (long)j * W, y0 + j, kx0[j], kx1[j]);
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
                double y = v.yt - (double)(y0 + j) * v.d;
                if (rowde) {
                    uint8_t *wr = wt + (long)j * W + x0;
                    rowde(v.xl, v.d, x0, len, y, maxit, r, wr, inv_thr);
                    for (int i = 0; i < len; i++)
                        o[i] = r[i] >= maxit ? palette[r[i]] : shade_px(palette[r[i]], wr[i], job.shade);
                } else {
                    rowfn(v.xl, v.d, x0, len, y, maxit, r);
                    for (int i = 0; i < len; i++) o[i] = palette[r[i]];
                }
            }
            if (slow_us) SDL_DelayNS((Uint64)slow_us * 1000); /* testing aid */
            if (atomic_load(&cur_gen) != gen) break;
            SDL_LockMutex(mtx);
            if (bg) {
                node_t *nd = find_node(bg);
                if (nd && node_params_match(nd, &job) && !nd->done[b]) {
                    uint8_t *q = nd->img + (size_t)y0 * W * 3;
                    for (long i = 0; i < (long)W * nb; i++) {
                        uint32_t c = band[i];
                        q[3 * i] = c >> 16; q[3 * i + 1] = c >> 8; q[3 * i + 2] = c;
                    }
                    nd->done[b] = 1;
                    if (++nd->ndone == NB) nd->complete = 1;
                }
                SDL_UnlockMutex(mtx);
                continue;
            }
            memcpy(pix + (long)y0 * W, band, sizeof(uint32_t) * W * nb);
            pub_done[b] = 1;
            pub_spent = spent0 + (double)(SDL_GetPerformanceCounter() - t0) / SDL_GetPerformanceFrequency();
            if (++pub_ndone == NB) pub_time = fmax(pub_spent, 1e-6);
            SDL_UnlockMutex(mtx);
        }
    }
    free(it); free(wt); free(band);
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
#define NTC 6
static struct { SDL_Texture *t; int id; unsigned lru; } tcache[NTC];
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
    }
    free(pix);
    pix = xcalloc((size_t)W * H, sizeof(uint32_t));
    for (int i = 0; i < NSHOT; i++) { free(shots[i].pix); shots[i].pix = NULL; shots[i].valid = 0; }
    pub_gen = -1; pub_ndone = 0;
    cur_gen_tex = -1; cur_nup = 0; cur_baked = 1;
    memset(cur_up, 0, sizeof cur_up);
    th = SDL_CreateThread(render_thread, "render", NULL);
}

/* where a W x H image of view s lands in view v */
static SDL_FRect place(view_t s, view_t v)
{
    double k = s.d / v.d;
    SDL_FRect r = { (float)((s.xl - v.xl) / v.d), (float)((v.yt - s.yt) / v.d), (float)(W * k), (float)(H * k) };
    return r;
}

/* draw texels [sx0,sx1) x [sy0,sy1) of a W x H image of view s into view v,
   clipped to the W x H target.  Without the clipping, a coarse image under a
   deep zoom (magnified 2^20 times and more) would be a quad about 10^9 pixels
   wide, which renderers do not draw reliably: it went missing in some frames,
   leaving black holes on the screen. */
static void blit(SDL_Renderer *ren, SDL_Texture *t, view_t s, view_t v,
                 double sx0, double sy0, double sx1, double sy1)
{
    double k = s.d / v.d, ox = (s.xl - v.xl) / v.d, oy = (v.yt - s.yt) / v.d;
    double x0 = fmax(ox + sx0 * k, 0), x1 = fmin(ox + sx1 * k, W);
    double y0 = fmax(oy + sy0 * k, 0), y1 = fmin(oy + sy1 * k, H);
    if (!(x0 < x1 && y0 < y1)) return;
    double u0 = (x0 - ox) / k, u1 = (x1 - ox) / k, w0 = (y0 - oy) / k, w1 = (y1 - oy) / k;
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
   closest to the target view -- is on top.  Uncovered parts of a layer are
   transparent and let older layers show.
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
    for (int a = 0; a < n; a++) /* sort by age, oldest first */
        for (int b = a + 1; b < n; b++)
            if (layers[idx[b]].age < layers[idx[a]].age) { int t = idx[a]; idx[a] = idx[b]; idx[b] = t; }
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
    if (fabs(dd) < 1e-9 * s.d) {
        r.d = t.d;
        r.xl = s.xl + (t.xl - s.xl) * a;
        r.yt = s.yt + (t.yt - s.yt) * a;
        return r;
    }
    double px = (t.xl - s.xl) / dd, py = (s.yt - t.yt) / dd; /* fixed screen point */
    r.d = exp(log(s.d) + (log(t.d) - log(s.d)) * a);
    r.xl = s.xl + px * (s.d - r.d);
    r.yt = s.yt - py * (s.d - r.d);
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
    free(n->img); free(n->done); free(n);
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
    path_remove_from(k);
    /* keyframes at every integer level crossed, then the new tip.  Start above
       the last remaining node: the position may sit a hair below a level that
       already has its keyframe (a step of exactly n levels) */
    double from = fmax(sa, nodes[nnodes - 1]->s);
    for (double l = floor(from + 1e-9) + 1; l <= sb + 1e-12; l++)
        path_insert(node_new(l, glide(va, vb, (l - sa) / (sb - sa)), 1));
    if (sb > nodes[nnodes - 1]->s + 1e-9) path_insert(node_new(sb, vb, 0));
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

/* a keyframe image is about to be replaced: drop its GPU copy */
static void tc_forget(int id)
{
    for (int i = 0; i < NTC; i++) if (tcache[i].id == id) tcache[i].id = 0;
}

/* restrict v to lie inside outer (keeps the path nested) */
static view_t clamp_inside(view_t v, view_t o)
{
    double maxx = o.xl + W * (o.d - v.d), miny = o.yt - H * (o.d - v.d);
    if (v.xl < o.xl) v.xl = o.xl;
    if (v.xl > maxx) v.xl = maxx;
    if (v.yt > o.yt) v.yt = o.yt;
    if (v.yt < miny) v.yt = miny;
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

/* draw the keyframes relevant for view v: the finest complete one that still
   covers it (magnified <= 2x) and up to two finer levels on top */
static void draw_keyframes(SDL_Renderer *ren, view_t v, const job_t *j)
{
    double sd = s_of(v);
    int uploads = 2; /* per frame, to keep frames short */
    SDL_LockMutex(mtx);
    int i0 = 0;
    for (int i = 0; i < nnodes; i++)
        if (nodes[i]->s <= sd + 1e-9 && nodes[i]->complete && node_params_match(nodes[i], j)) i0 = i;
    for (int i = i0; i < nnodes && nodes[i]->s <= sd + 2; i++) {
        node_t *n = nodes[i];
        if (!n->complete || !node_params_match(n, j)) continue;
        SDL_FRect r = place(n->v, v);
        if (r.x > W || r.y > H || r.x + r.w < 0 || r.y + r.h < 0 || r.w < 2) continue;
        int t = -1, lru = 0;
        for (int k = 0; k < NTC; k++) {
            if (tcache[k].id == n->id) { t = k; break; }
            if (tcache[k].lru < tcache[lru].lru) lru = k;
        }
        if (t < 0) {
            if (!uploads--) continue;
            t = lru;
            SDL_UpdateTexture(tcache[t].t, NULL, n->img, W * 3);
            tcache[t].id = n->id;
        }
        tcache[t].lru = ++tc_clock;
        blit(ren, tcache[t].t, n->v, v, 0, 0, W, H);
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

static void print_cmd(const job_t *j)
{
    /* batch renderer with --flip: sample row v is at y1 + (SH-1-v)*ds, ds = d/ss,
       and output pixel j is centred on sample j*ss + (ss-1)/2; align those
       centres with the screen pixels */
    const int ss = 2;
    double ds = j->v.d / ss, c = (ss - 1) / 2.0;
    double x1 = j->v.xl - c * ds;
    double y1 = j->v.yt - ((double)H * ss - 1 - c) * ds;
    char sh[64] = "", pal[96] = "";
    if (j->shade && j->prec != PREC_FLOAT) snprintf(sh, sizeof sh, " --shade %s --de-px %g", shadename[j->shade], j->de_px);
    if (hue0 != 1000 || hstep != 70 || bright != 255 || dark != 255)
        snprintf(pal, sizeof pal, " --hue0 %d --hstep %d --bright %d --dark %d", hue0, hstep, bright, dark);
    printf("./mandel --x1 %.17g --y1 %.17g --span %.17g --canvas %dx%d --ss %d --iter %d --flip%s%s%s -o out.png\n",
           x1, y1, j->v.d * W, W, H, ss, iter_at(j->maxit, j->v),
           j->prec == PREC_X87 ? " --x87" : j->prec == PREC_FLOAT ? " --float" : "", sh, pal);
    fflush(stdout);
}

static void usage(void)
{
    fprintf(stderr,
        "usage: mandel_sdl [options]\n"
        "  --x X --y Y         center (default -0.5 0)\n"
        "  --width S           visible complex width (default 3.5, or fits height 3)\n"
        "  --iter N            max iterations at the home view (default 1000)\n"
        "  --iter-double L     ... doubling every L zoom levels (factor 2 each;\n"
        "                      default 7, 0 = fixed); capped at 65534\n"
        "  --zoom PCT          zoom step per wheel notch in percent (default 20)\n"
        "  --double | --float | --x87   iteration precision (default --double)\n"
        "  --shade M           dark|light|off: fade pixels closer to the set than\n"
        "                      --de-px pixels to black/white (default light;\n"
        "                      not with --float)\n"
        "  --de-px F           distance threshold in pixels (default 1)\n"
        "  --hue0 H --hstep S --bright B --dark D   palette (default 1000 70 255 255)\n"
        "  --window WxH        windowed instead of full screen\n");
    exit(1);
}

int main(int argc, char **argv)
{
    double cx = -0.5, cy = 0, width = 0, zoom_pct = 20, de_px = 1.0;
    int maxit = 1000, prec = PREC_DOUBLE, win_w = 0, win_h = 0, shade = SHADE_LIGHT;
    for (int i = 1; i < argc; i++) {
        const char *a = argv[i];
#define ARG (i + 1 < argc ? argv[++i] : (usage(), ""))
        if (!strcmp(a, "--x")) cx = arg_double(a, ARG);
        else if (!strcmp(a, "--y")) cy = arg_double(a, ARG);
        else if (!strcmp(a, "--width")) width = arg_double(a, ARG);
        else if (!strcmp(a, "--iter")) maxit = (int)arg_long(a, ARG, 1, INSIDE - 1);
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
        else if (!strcmp(a, "--window")) {
            char tail;
            if (sscanf(ARG, "%dx%d%c", &win_w, &win_h, &tail) != 2 || win_w < 1 || win_h < 1) {
                fprintf(stderr, "--window: expected WxH with W,H >= 1\n"); return 1;
            }
        }
        else usage();
    }
    if (!(zoom_pct > 0 && zoom_pct < 100)) { fprintf(stderr, "--zoom must be between 0 and 100\n"); return 1; }
    if (!(de_px > 0)) { fprintf(stderr, "--de-px must be > 0\n"); return 1; }
    if (!(iter_lv >= 0 && iter_lv < 1e6)) { fprintf(stderr, "--iter-double must be >= 0\n"); return 1; }
    if (width < 0) { fprintf(stderr, "--width must be > 0\n"); return 1; }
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
    double pxscale = ww > 0 ? (double)nw / ww : 1.0; /* window coords -> pixels */
    set_size(ren, nw, nh);
    fprintf(stderr, "render size %dx%d (%.2f px per window unit), %s kernels\n", W, H, pxscale, simd_name());

    view_t home;
    {
        double d = width > 0 ? width / W : fmax(3.5 / W, 3.0 / H);
        home.d = d; home.xl = cx - d * W / 2; home.yt = cy + d * H / 2;
    }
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
                    double xc = job.v.xl + job.v.d * W / 2, yc = job.v.yt - job.v.d * H / 2;
                    double hx = home.xl + home.d * W / 2, hy = home.yt - home.d * H / 2;
                    stop_thread();
                    path_remove_from(0);   /* keyframe images have the old size */
                    set_size(ren, nw, nh);
                    job.v.xl = xc - job.v.d * W / 2; job.v.yt = yc + job.v.d * H / 2;
                    disp = job.v;
                    if (width <= 0) home.d = fmax(3.5 / W, 3.0 / H);
                    home.xl = hx - home.d * W / 2; home.yt = hy + home.d * H / 2;
                    dref = home.d; /* keyframes stay at whole levels relative to home */
                    path_reset(job.v); s_tgt = s_of(job.v);
                    changed = 1;
                }
                break;
            case SDL_EVENT_KEY_DOWN:
                switch (e.key.key) {
                case SDLK_ESCAPE: case SDLK_Q: running = 0; break;
                case SDLK_PLUS: case SDLK_EQUALS: case SDLK_KP_PLUS:
                    if (job.maxit * 2 < (int)INSIDE) { job.maxit *= 2; changed = 1; } break;
                case SDLK_MINUS: case SDLK_KP_MINUS:
                    if (job.maxit > 1) { job.maxit /= 2; changed = 1; } break;
                case SDLK_1: job.prec = PREC_DOUBLE; changed = 1; break;
                case SDLK_2: job.prec = PREC_FLOAT; changed = 1; break;
                case SDLK_3: job.prec = PREC_X87; changed = 1; break;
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
                    char name[256];
                    snprintf(name, sizeof name, "mandel%+.17g%+.17g_w%.6g_i%d.png",
                             pj.v.xl + pj.v.d * W / 2, pj.v.yt - pj.v.d * H / 2, pj.v.d * W, iter_at(pj.maxit, pj.v));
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
                        double dmax = 4 * fmax(3.5 / W, 3.0 / H);
                        if (b.d * f > dmax) f = dmax / b.d;
                        if (f <= 1 + 1e-9) break;
                        double x = b.xl + mx * b.d, y = b.yt - my * b.d;
                        view_t nv = { x - mx * b.d * f, y + my * b.d * f, b.d * f };
                        path_extend_back(nv);
                        s_tgt = nodes[0]->s;
                        job.v = nv;
                    }
                } else {
                    view_t tv = path_view(s_tgt);
                    double nd = tv.d * exp2(-step);
                    /* don't zoom past the precision of the arithmetic (x87 too: c is a
                       double).  The set's boundary has |c| >= 0.25, so near the origin
                       there is nothing to resolve: a floor of 1 bounds the depth (and
                       the history) to about 44 levels */
                    double mag = fmax(1.0, fmax(fabs(tv.xl + tv.d * W / 2), fabs(tv.yt - tv.d * H / 2)));
                    double lim = mag * (job.prec == PREC_FLOAT ? 1.2e-7 : 2.2e-16);
                    if (nd < lim) nd = lim;
                    if (nd >= tv.d * (1 - 1e-9)) break;
                    /* the point under the pointer *as currently displayed* stays put,
                       but the new view must lie inside the current one (nested path) */
                    double x = disp.xl + mx * disp.d, y = disp.yt - my * disp.d;
                    view_t nv = clamp_inside((view_t){ x - mx * nd, y + my * nd, nd }, tv);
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
                    disp.xl -= dx * disp.d; disp.yt += dy * disp.d;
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
            pan_raw.xl -= pan_dx; pan_raw.yt += pan_dy;
            pan_dx = pan_dy = 0;
            job.v = pan_raw;
            if (cur_gen_tex >= 0 && fabs(cur_view.d - job.v.d) <= 1e-9 * job.v.d) {
                job.v.d = cur_view.d;
                job.v.xl = cur_view.xl + round((job.v.xl - cur_view.xl) / job.v.d) * job.v.d;
                job.v.yt = cur_view.yt + round((job.v.yt - cur_view.yt) / job.v.d) * job.v.d;
            }
            pan_last = job.v; pan_valid = 1;
            path_reset(job.v); s_tgt = s_of(job.v); /* a pan starts a new path */
        }
        if (changed) {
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
                if (!n->img) { n->img = malloc((size_t)W * H * 3); if (!n->img) break; hist_bytes += (size_t)W * H * 3; }
                if (!n->done && !(n->done = calloc(NB, 1))) break;
                tc_forget(n->id);
                for (long p = 0; p < (long)W * H; p++) {
                    uint32_t c = pix[p];
                    n->img[3 * p] = c >> 16; n->img[3 * p + 1] = c >> 8; n->img[3 * p + 2] = c;
                }
                memset(n->done, 1, NB); n->ndone = NB; n->complete = 1;
                n->maxit = pub_maxit; n->prec = pub_prec; n->shade = pub_shade; n->de_px = pub_de_px;
            }
        }
        /* render thread idle: fill the next missing keyframe in the background */
        node_t *bgn = (thread_idle && taken_gen == req_gen) ? next_keyframe(s_tgt, &job) : NULL;
        if (bgn) {
            if (!bgn->img) {
                bgn->img = malloc((size_t)W * H * 3);
                if (bgn->img) hist_bytes += (size_t)W * H * 3;
            }
            if (!bgn->done) bgn->done = calloc(NB, 1);
            if (!bgn->img || !bgn->done) { bgn->need = 0; bgn = NULL; }
            else if (!node_params_match(bgn, &job)) {
                tc_forget(bgn->id);
                memset(bgn->done, 0, NB); bgn->ndone = 0; bgn->complete = 0;
                bgn->maxit = job.maxit; bgn->prec = job.prec; bgn->shade = job.shade; bgn->de_px = job.de_px;
            }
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
            snprintf(t, sizeof t, "mandel  x=%.15g y=%.15g  width=%.3g  zoom=%.3gx  iter=%d  %s%s%s  shade=%s  "
                     "history %d/%d levels %.0f MB  %s",
                     job.v.xl + job.v.d * W / 2, job.v.yt - job.v.d * H / 2, job.v.d * W,
                     home.d / job.v.d, iter_at(job.maxit, job.v), precname[job.prec],
                     job.prec == PREC_X87 ? "" : "/", job.prec == PREC_X87 ? "" : simd_name(),
                     job.prec == PREC_FLOAT ? "n/a" : shadename[job.shade],
                     nk_done, nk, hist_bytes / 1048576.0, busy ? "rendering..." : "");
            if (!busy) snprintf(t + strlen(t), sizeof t - strlen(t), "%.2fs", last_time);
            SDL_SetWindowTitle(win, t);
            title_dirty = busy || bg_busy || nk_done < nk; /* keep refreshing until done */
        }
    }

    stop_thread();
    path_remove_from(0);
    for (int i = 0; i < NTC; i++) SDL_DestroyTexture(tcache[i].t);
    SDL_DestroyTexture(cur);
    for (int i = 0; i < NL; i++) SDL_DestroyTexture(layers[i].t);
    SDL_DestroyRenderer(ren);
    SDL_DestroyWindow(win);
    SDL_Quit();
    return 0;
}
