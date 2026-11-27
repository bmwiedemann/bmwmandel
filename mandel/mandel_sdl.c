/*
 * mandel_sdl.c - interactive full-screen Mandelbrot viewer (SDL3), using the
 * same kernels and palette as the batch renderer (mandel_core.h).
 *
 *   mouse wheel      zoom in/out by --zoom percent, keeping the point under
 *                    the pointer fixed (animated)
 *   left drag        pan
 *   + / -            double / halve max iterations
 *   1 / 2 / 3        precision: double (AVX-512) / float (AVX-512) / x87 80-bit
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
 * and there is never a coarser-than-before preview.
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
    int maxit, prec;
    int focus_row;       /* render bands starting from this row */
} job_t;

/* ---- shared state between UI thread and render thread ---- */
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
static int pub_maxit, pub_prec;
static unsigned char pub_done[MAXBANDS];
static int pub_serial;            /* bumped whenever pix changes */
static double pub_time;           /* seconds for the finished render */

static uint32_t *palette;         /* ARGB per iteration count; only the render thread */
static int pal_maxit = -1;
static int hue0 = 1000, hstep = 70, bright = 255, dark = 255;

static void build_palette(int maxit)
{
    if (maxit == pal_maxit) return;
    if (!palette) palette = malloc(sizeof(uint32_t) * (INSIDE + 1));
    for (int n = 0; n <= (int)INSIDE; n++)
        palette[n] = 0xFF000000u | ((n >= maxit) ? 0 : ucolor(hue0 + n * hstep, dark, bright));
    pal_maxit = maxit;
}

static int render_thread(void *arg)
{
    (void)arg;
    itype *it = malloc(sizeof(itype) * W * BAND);
    uint32_t *band = malloc(sizeof(uint32_t) * W * BAND);
    int last = -1;

    for (;;) {
        SDL_LockMutex(mtx);
        while (!quit_flag && req_gen == last) SDL_WaitCondition(cond, mtx);
        if (quit_flag) { SDL_UnlockMutex(mtx); break; }
        job_t job = req;
        int gen = last = req_gen;
        pub_gen = gen; pub_view = job.v; pub_time = 0;
        pub_maxit = job.maxit; pub_prec = job.prec;
        memset(pub_done, 0, sizeof pub_done);
        pub_serial++;
        SDL_UnlockMutex(mtx);

        Uint64 t0 = SDL_GetPerformanceCounter();
        rowfn_t rowfn = pick_rowfn(job.prec);
        build_palette(job.maxit);
        const view_t v = job.v;

        /* band order: start at the focus band, then alternate outward */
        int fb = job.focus_row / BAND;
        if (fb < 0) fb = 0;
        if (fb >= NB) fb = NB - 1;
        for (int k = 0, done = 0; done < NB; k++) {
            int b = (k & 1) ? fb + (k + 1) / 2 : fb - k / 2;
            if (b < 0 || b >= NB) { if (k > 2 * NB) break; continue; }
            done++;
            int y0 = b * BAND, nb = H - y0 < BAND ? H - y0 : BAND;
            /* rows are split into chunks so all threads stay busy (load balance) */
            const int CH = 256, nch = (W + CH - 1) / CH;
#pragma omp parallel for schedule(dynamic, 1)
            for (int t = 0; t < nb * nch; t++) {
                if (atomic_load_explicit(&cur_gen, memory_order_relaxed) != gen) continue;
                int j = t / nch, x0 = (t % nch) * CH, len = W - x0 < CH ? W - x0 : CH;
                itype *r = it + (long)j * W + x0;
                rowfn(v.xl, v.d, x0, len, v.yt - (double)(y0 + j) * v.d, job.maxit, r);
                uint32_t *o = band + (long)j * W + x0;
                for (int i = 0; i < len; i++) o[i] = palette[r[i]];
            }
            if (atomic_load(&cur_gen) != gen) break;
            SDL_LockMutex(mtx);
            memcpy(pix + (long)y0 * W, band, sizeof(uint32_t) * W * nb);
            pub_done[b] = 1;
            if (done == NB)
                pub_time = (double)(SDL_GetPerformanceCounter() - t0) / SDL_GetPerformanceFrequency();
            pub_serial++;
            SDL_UnlockMutex(mtx);
        }
    }
    free(it); free(band);
    return 0;
}

static void submit(const job_t *j)
{
    SDL_LockMutex(mtx);
    req = *j;
    req_gen++;
    atomic_store(&cur_gen, req_gen);
    SDL_SignalCondition(cond);
    SDL_UnlockMutex(mtx);
}

/* ---- textures and size-dependent buffers ---- */
static SDL_Thread *th;
/* finished images ("layers"), each valid for its own view.  Several are kept
   so that zooming in fast (display lagging behind the finished target) still
   has the wider old image for the screen border. */
#define NL 6
typedef struct { SDL_Texture *t; view_t v; int maxit, prec, valid; unsigned age; } layer_t;
static layer_t layers[NL];
static unsigned layer_age;
static SDL_Texture *cur;
static int cur_gen_tex = -1;      /* generation whose bands are in cur */
static view_t cur_view;
static int cur_maxit, cur_prec;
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
    free(pix);
    pix = calloc((size_t)W * H, sizeof(uint32_t));
    pub_gen = -1; pub_serial++;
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

static void draw_bands(SDL_Renderer *ren, view_t v)
{
    SDL_FRect p = place(cur_view, v);
    float k = p.w / W;
    for (int b = 0; b < NB; b++) {
        if (!cur_up[b]) continue;
        /* merge runs of consecutive bands into one draw */
        int e = b;
        while (e + 1 < NB && cur_up[e + 1]) e++;
        int y0 = b * BAND, y1 = (e + 1) * BAND < H ? (e + 1) * BAND : H;
        SDL_FRect src = { 0, (float)y0, (float)W, (float)(y1 - y0) };
        SDL_FRect dst = { p.x, p.y + y0 * k, p.w, (y1 - y0) * k };
        SDL_RenderTexture(ren, cur, &src, &dst);
        b = e;
    }
}

/* draw all layers into view v: layers computed with other parameters first
   (stale, only better than nothing), then matching ones; within each group
   oldest first, so the newest -- closest to the target view -- is on top.
   Uncovered parts of a layer are transparent and let older layers show. */
static void draw_layers(SDL_Renderer *ren, view_t v, int maxit, int prec)
{
    int idx[NL], n = 0;
    for (int pass = 0; pass < 2; pass++) {
        int first = n;
        for (int i = 0; i < NL; i++) {
            if (!layers[i].valid) continue;
            int match = layers[i].maxit == maxit && layers[i].prec == prec;
            if (match == pass) idx[n++] = i;
        }
        for (int a = first; a < n; a++) /* sort by age, oldest first */
            for (int b = a + 1; b < n; b++)
                if (layers[idx[b]].age < layers[idx[a]].age) { int t = idx[a]; idx[a] = idx[b]; idx[b] = t; }
    }
    for (int k = 0; k < n; k++) {
        SDL_FRect r = place(layers[idx[k]].v, v);
        if (r.x > W || r.y > H || r.x + r.w < 0 || r.y + r.h < 0) continue;
        SDL_RenderTexture(ren, layers[idx[k]].t, NULL, &r);
    }
}

/* turn the uploaded bands of cur (plus, where bands are missing, what the
   other layers show) into a new layer for cur_view, replacing the oldest */
static void bake(SDL_Renderer *ren)
{
    if (cur_nup == 0 || cur_baked) return;
    int slot = 0;
    for (int i = 0; i < NL; i++) {
        if (!layers[i].valid) { slot = i; break; }
        if (layers[i].age < layers[slot].age) slot = i;
    }
    layers[slot].valid = 0;
    SDL_SetRenderTarget(ren, layers[slot].t);
    SDL_SetRenderDrawColor(ren, 0, 0, 0, 0); /* transparent, never black */
    SDL_RenderClear(ren);
    if (cur_nup < NB) draw_layers(ren, cur_view, cur_maxit, cur_prec);
    draw_bands(ren, cur_view);
    SDL_SetRenderTarget(ren, NULL);
    layers[slot] = (layer_t){ layers[slot].t, cur_view, cur_maxit, cur_prec, 1, ++layer_age };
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

static int views_close(view_t s, view_t t)
{
    /* less than 1/20 pixel anywhere on screen */
    double eps = 0.05 * t.d;
    return fabs(s.xl - t.xl) < eps && fabs(s.yt - t.yt) < eps && fabs(s.d - t.d) * (W + H) < eps;
}

static void save_png(const char *name, const uint32_t *p, int w, int h)
{
    FILE *fp = fopen(name, "wb");
    if (!fp) { perror(name); return; }
    png_structp png = png_create_write_struct(PNG_LIBPNG_VER_STRING, NULL, NULL, NULL);
    png_infop info = png_create_info_struct(png);
    if (setjmp(png_jmpbuf(png))) { fclose(fp); fprintf(stderr, "png error\n"); return; }
    png_init_io(png, fp);
    png_set_IHDR(png, info, w, h, 8, PNG_COLOR_TYPE_RGB, PNG_INTERLACE_NONE,
                 PNG_COMPRESSION_TYPE_DEFAULT, PNG_FILTER_TYPE_DEFAULT);
    png_write_info(png, info);
    uint8_t *row = malloc(3 * (size_t)w);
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
    printf("./mandel --x1 %.17g --y1 %.17g --span %.17g --canvas %dx%d --ss %d --iter %d --flip%s -o out.png\n",
           x1, y1, j->v.d * W, W, H, ss, j->maxit,
           j->prec == PREC_X87 ? " --x87" : j->prec == PREC_FLOAT ? " --float" : "");
    fflush(stdout);
}

static void usage(void)
{
    fprintf(stderr,
        "usage: mandel_sdl [options]\n"
        "  --x X --y Y         center (default -0.5 0)\n"
        "  --width S           visible complex width (default 3.5, or fits height 3)\n"
        "  --iter N            max iterations (default 1000, < 65535)\n"
        "  --zoom PCT          zoom step per wheel notch in percent (default 20)\n"
        "  --double | --float | --x87   iteration precision (default --double)\n"
        "  --hue0 H --hstep S --bright B --dark D   palette (default 1000 70 255 255)\n"
        "  --window WxH        windowed instead of full screen\n");
    exit(1);
}

int main(int argc, char **argv)
{
    double cx = -0.5, cy = 0, width = 0, zoom_pct = 20;
    int maxit = 1000, prec = PREC_DOUBLE, win_w = 0, win_h = 0;
    for (int i = 1; i < argc; i++) {
        const char *a = argv[i];
#define ARG (i + 1 < argc ? argv[++i] : (usage(), ""))
        if (!strcmp(a, "--x")) cx = atof(ARG);
        else if (!strcmp(a, "--y")) cy = atof(ARG);
        else if (!strcmp(a, "--width")) width = atof(ARG);
        else if (!strcmp(a, "--iter")) maxit = atoi(ARG);
        else if (!strcmp(a, "--zoom")) zoom_pct = atof(ARG);
        else if (!strcmp(a, "--double")) prec = PREC_DOUBLE;
        else if (!strcmp(a, "--float")) prec = PREC_FLOAT;
        else if (!strcmp(a, "--x87")) prec = PREC_X87;
        else if (!strcmp(a, "--hue0")) hue0 = atoi(ARG);
        else if (!strcmp(a, "--hstep")) hstep = atoi(ARG);
        else if (!strcmp(a, "--bright")) bright = atoi(ARG);
        else if (!strcmp(a, "--dark")) dark = atoi(ARG);
        else if (!strcmp(a, "--window")) { if (sscanf(ARG, "%dx%d", &win_w, &win_h) != 2) usage(); }
        else usage();
    }
    if (maxit < 1 || maxit >= (int)INSIDE || zoom_pct <= 0 || zoom_pct >= 100) usage();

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

    mtx = SDL_CreateMutex();
    cond = SDL_CreateCondition();
    SDL_SyncWindow(win);
    int nw, nh, ww, wh;
    SDL_GetRenderOutputSize(ren, &nw, &nh);
    SDL_GetWindowSize(win, &ww, &wh);
    double pxscale = ww > 0 ? (double)nw / ww : 1.0; /* window coords -> pixels */
    set_size(ren, nw, nh);
    fprintf(stderr, "render size %dx%d (%.2f px per window unit)\n", W, H, pxscale);

    view_t home;
    {
        double d = width > 0 ? width / W : fmax(3.5 / W, 3.0 / H);
        home.d = d; home.xl = cx - d * W / 2; home.yt = cy + d * H / 2;
    }
    job_t job = { home, maxit, prec, H / 2 };
    view_t disp = home;  /* display view, animates toward job.v */
    submit(&job);

    double last_time = 0;
    int dragging = 0, running = 1, title_dirty = 1;
    float mouse_y = H / 2.0f;
    const char *precname[] = {"double", "float", "x87"};
    Uint64 tprev = SDL_GetPerformanceCounter();

    while (running) {
        SDL_Event e;
        int changed = 0, animating = !views_close(disp, job.v);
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
                    set_size(ren, nw, nh);
                    job.v.xl = xc - job.v.d * W / 2; job.v.yt = yc + job.v.d * H / 2;
                    disp = job.v;
                    if (width <= 0) home.d = fmax(3.5 / W, 3.0 / H);
                    home.xl = hx - home.d * W / 2; home.yt = hy + home.d * H / 2;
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
                case SDLK_R: job.v = home; changed = 1; break;
                case SDLK_P: print_cmd(&job); break;
                case SDLK_S: {
                    SDL_LockMutex(mtx);
                    int complete = pub_gen == atomic_load(&cur_gen) && pub_time > 0;
                    view_t pv = pub_view;
                    SDL_UnlockMutex(mtx);
                    if (!complete) { printf("still rendering - try again when done\n"); fflush(stdout); break; }
                    char name[256];
                    snprintf(name, sizeof name, "mandel%+.12f%+.12f_w%.3g.png",
                             pv.xl + pv.d * W / 2, pv.yt - pv.d * H / 2, pv.d * W);
                    SDL_LockMutex(mtx); /* the thread is idle; pix holds the full image */
                    save_png(name, pix, W, H);
                    SDL_UnlockMutex(mtx);
                    print_cmd(&job);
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
                double nd = job.v.d * pow(1.0 - zoom_pct / 100.0, wy); /* wheel up = zoom in */
                /* don't zoom past the precision of the arithmetic (x87 too: c is a double) */
                double mag = fmax(fabs(job.v.xl), fabs(job.v.yt)) + 1e-300;
                double lim = mag * (job.prec == PREC_FLOAT ? 1.2e-7 : 2.2e-16);
                if (nd < lim) nd = lim;
                /* the point under the pointer *as currently displayed* stays put */
                double x = disp.xl + mx * disp.d, y = disp.yt - my * disp.d;
                job.v.d = nd; job.v.xl = x - mx * nd; job.v.yt = y + my * nd;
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
                    job.v.xl -= dx * disp.d; job.v.yt += dy * disp.d;
                    disp.xl -= dx * disp.d; disp.yt += dy * disp.d;
                    changed = 1;
                }
                break;
            }
        } while (running && SDL_PollEvent(&e));
        if (!running) break;
        if (changed) {
            job.focus_row = (int)mouse_y;
            submit(&job);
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
            cur_maxit = pub_maxit; cur_prec = pub_prec;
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
        SDL_UnlockMutex(mtx);
        if (cur_nup == NB && !cur_baked) bake(ren); /* complete: becomes a layer */

        /* draw: layers scaled into the display view, bands in progress on top */
        SDL_SetRenderDrawColor(ren, 0, 0, 0, 255);
        SDL_RenderClear(ren);
        draw_layers(ren, disp, job.maxit, job.prec);
        if (!cur_baked) draw_bands(ren, disp);
        SDL_RenderPresent(ren);

        if (title_dirty) {
            char t[256];
            int busy = !(cur_gen_tex == atomic_load(&cur_gen) && cur_baked);
            snprintf(t, sizeof t, "mandel  x=%.15g y=%.15g  width=%.3g  zoom=%.3gx  iter=%d  %s  %s",
                     job.v.xl + job.v.d * W / 2, job.v.yt - job.v.d * H / 2, job.v.d * W,
                     home.d / job.v.d, job.maxit, precname[job.prec],
                     busy ? "rendering..." : "");
            if (!busy) snprintf(t + strlen(t), sizeof t - strlen(t), "%.2fs", last_time);
            SDL_SetWindowTitle(win, t);
            title_dirty = busy; /* keep refreshing until done */
        }
    }

    stop_thread();
    SDL_DestroyTexture(cur);
    for (int i = 0; i < NL; i++) SDL_DestroyTexture(layers[i].t);
    SDL_DestroyRenderer(ren);
    SDL_DestroyWindow(win);
    SDL_Quit();
    return 0;
}
