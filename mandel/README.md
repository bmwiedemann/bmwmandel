# mandel – C/SIMD port of Fractal.java / fractal.c

    make
    ./mandel --preset full        -o full.png          # ≈ ../fractal.png
    ./mandel --preset 07518+01441 -o 07518+01441.png   # ≈ ../fractal-07518+01441.png
    ./mandel --help

Presets use the slow-but-faithful 80-bit `--x87` iteration (about 1–1.5 min on 16 cores).
Add `--double` anywhere on the command line for the SIMD path (about 4 s of iteration with AVX-512).
Other options also modify a preset wherever they appear.

### SIMD kernels

On x86-64 the double and float iteration has AVX-512 and AVX2+FMA kernels in addition to
plain scalar C. The fastest one the CPU supports is picked at run time, so a portable build
(e.g. `make CFLAGS=-O2`, as distributions do) runs at about the speed of a `-march=native`
one. The default `make` still uses `-O3 -march=native`. All kernels give bit-identical
iteration counts. `mandel` prints the kernel set it uses (`double avx512`). `mandel_sdl`
shows it in the window title. Set `MANDEL_SIMD=scalar|avx2|avx512|neon` to choose a lower one,
for example for benchmarking.

On 64-bit ARM (Apple M1 and later, Raspberry Pi 3/4/5 with a 64-bit OS) NEON kernels are
used for double, float and the shading distance estimate: 2 doubles or 4 floats per
vector. NEON is part of the AArch64 base architecture, so they need no detection. They
give the same iteration counts as the scalar and x86 kernels. A 32-bit Raspberry Pi OS
uses the scalar code, because ARMv7 NEON has no double vectors and flushes float denormals
to zero. On ARM, `--x87` (and so the presets) has no 80-bit type. On Linux it uses slow
128-bit software floating point, and on macOS it is plain double.

On macOS: `brew install libpng libomp pkg-config` (plus `sdl3` for the viewer), then
`make`. Without libomp the build works, but it runs on a single core.

Iteration times for a deep zoom (1920x1080, `--iter 32768`, Zen 5, 16 cores, generic `-O2`):

| kernels | `--double` | `--float` | `--double --shade light` |
|---|---|---|---|
| avx512 | 1.3 s | 0.7 s | 1.4 s |
| avx2 | 2.4 s | 1.2 s | 2.9 s |
| scalar | 14.2 s | 14.2 s | 17.5 s |

## Interactive viewer (SDL3)

    sudo zypper in SDL3-devel     # `make` builds mandel_sdl once SDL3 is found
    ./mandel_sdl                  # full screen at desktop resolution
    ./mandel_sdl --size 1280x800 --x -0.7435 --y 0.1314 --width 0.01 --zoom 15

| input | action |
|---|---|
| mouse wheel up | zoom in by `--zoom` % per notch (default 20) around the pointer |
| mouse wheel down | zoom out back along the zoom history (independent of the pointer); past its start, around the pointer |
| left drag | pan by whole pixels; the coarser zoom history is kept (shifted as little as needed), so zooming out after a pan computes only the uncovered strips |
| `+` / `-` | double / halve the base iteration count (default `--iter 1000`) |
| `1` `2` `3` | precision: double (SIMD, the default) / float (SIMD) / x87 |
| `c` | shading near the set: cycles light (default) → off (original colours) → dark |
| `[` / `]` | shading distance threshold ÷/× 1.5 (default `--de-px 1`) |
| `r` | reset view |
| `p` | print the parameters of this view, as `mandel_sdl` and `mandel` commands |
| `s` | save the screen as PNG (centre and width in the filename), also prints the parameters |
| `Esc` / `q` | quit |

The iteration depth follows the zoom. `--iter` applies at the home view, and the count
doubles every 7 zoom levels deeper (`--iter-double L`, 0 = fixed), changing continuously
and capped at `--iter-max` (default 1000000; a larger `--iter` stays as given). So 1000 at
home reaches the cap after about 70 levels, and zooming out lowers it the same way. Each
keyframe is rendered with the depth of its own level. The title, `p` and `s` show the actual count.

`mandel_sdl` and `mandel` take the same parameters for a view (`--x --y --width --size
--iter`, precision, shading, palette), so the line `p` and `s` print restarts `mandel_sdl`
exactly there, and `mandel` with it renders the same picture (bit for bit with `--ss 1`;
the printed `mandel` command adds `--ss 2` for a smoother hi-res render).

Zooming is animated. The visible view glides toward the target with exponential easing
(time constant about 90 ms), and further wheel notches extend the target, so continuous
scrolling becomes one smooth zoom. During the glide the last finished images are shown
scaled with linear filtering. A background thread renders the target at full resolution in
16-row bands, starting at the pointer's row and working outward, and the bands appear on
top as they finish. There is no coarse preview pass. When a render is cancelled by the next
notch, its finished bands are kept: they are baked into an image layer with render-to-texture.
The last six layers are kept, so the screen border stays covered by the wider old image
while the zoomed-in centre is already sharp. Layers are drawn oldest first and newest on
top, and they are transparent where they have no data, so a gap left by a cancelled render
never covers anything. Once the target is finished, the screen shows exactly that render.
With `--double` (the default) zooming goes on far beyond the precision of double, to a
view about 1e-590 wide (see [Deep zoom](#deep-zoom-perturbation-2048-bit-coordinates)).
With `--x87` it stops at around 1e-16 relative (c is a double), with `--float` at around
1e-7.

### Zoom history: zooming out without recomputing

While you zoom in, the viewer records the path of views. There's a keyframe at every
factor 2 of zoom, and one at the start of the path. When the render thread is idle, it
renders the missing keyframes in the background. Any screen render or wheel event cancels
that work, and it resumes band by band afterwards. Keyframes are stored as RGB in system
RAM (W×H×3 bytes). Zooming out walks back along the recorded path, whatever the pointer
position. The screen is then always covered by a stored keyframe, magnified at most 2×,
so no computation is needed to zoom out. A fresh screen render still runs and sharpens the
image when you stop.

* **Memory:** about 24 MB per level at 3840×2160 (6 MB at 1920×1080). A deep zoom has up
  to about 2000 levels, so the images are kept within `--history-mb` (default 2048). Beyond
  that, the keyframes farthest from the current level lose their images. Zooming back there
  renders the screen afresh. The window
  title shows the history state, e.g. `history 12/12 levels 290 MB`.
* **Zooming in after a partial unzoom:** this drops the deeper part of the history. The new
  zoom is kept inside the current view, so the path stays nested.
* **Past the start:** zooming out beyond the start zooms around the pointer and extends the
  history backward, up to 4× the home view.
* **New path:** panning, `r` and resizing the window start a new history.
* **Parameter changes:** changes that alter the image re-render the keyframes. That means
  iterations, precision, and shading where it applies (not in float mode; the threshold only
  while shading is on). Re-rendering happens in the background.
* **Drawing order:** layers that would be magnified more than 2× are drawn beneath the
  keyframes.

## Shading near the set (distance estimate)

Close to the set, the escape count jumps by dozens of iterations from one pixel to the
next. With 70 hue units per iteration, the colours there are effectively random. They
also change with every sub-pixel shift, which is the flicker you see while zooming, and
blending them for scaling or anti-aliasing turns them gray. Combining sub-samples per pixel
(mean, median, circular hue mean) does not help, because the value itself is chaotic.

The colour bands are spaced roughly by the distance to the set. So the pixels where bands
can't be resolved are exactly those closer to the set than about one pixel. The kernels
therefore also iterate the derivative dz/dc and estimate the distance at escape:
DE = |z| ln|z| / |dz|. Pixels with DE < `--de-px` pixels fade to black (`dark`) or white
(`light`), in proportion to DE. Everything else keeps its exact original colour, and the
escape counts are bit-identical to the plain kernels.

Measured on a seahorse-valley view (mean RGB change when the view shifts by 0.4 px):

| method | flicker | |
|---|---|---|
| original colours | 27.5 | saturated, random |
| 4×4 supersampled average | 9.3 | stable but gray |
| distance shading, 1 sample/pixel | 3.4 | stable, hue and saturation kept where bands are resolved |

It costs about 1.6× the iteration time. It isn't available with `--float`, because the
derivative overflows single precision. The batch renderer supports it too
(`mandel --shade dark|light --de-px F`, threshold in output pixels), and the command
printed by `p` includes it.

## How the 2007 PNGs were made (reverse-engineered)

| | fractal.png | fractal-07518+01441.png |
|---|---|---|
| region (sample 0,0 = x1,y1) | x1=-2, y1=-1.5, span 3 | x1=-0.7518, y1=0.1441, span 0.0154 (`fractal.c` main) |
| canvas → output crop | 9000² → 9000x7000+0+1000 | 9000² → 6750x9000+1350+0 (Makefile comment) |
| rendered at | 18000² (2× supersampling) | 18000² (2×) |
| maxiteration | 30000 | 30000 (Makefile `i=30000`) |
| palette | `UColor(1000+70n, 255, 205)` | `UColor(1000+70n, 255, 255)` |
| downscale | ImageMagick 6 Q16 `-resize`, Lanczos | same |
| orientation | row 0 = y1 (as `fractal.c` writes it) | same |

What the fit turned up:
* Integer factor 2 fits much better than 1, 3 or 4. Lanczos fits better than box or Mitchell.
* To match bit-for-bit you have to emulate ImageMagick's resize. Its vertical pass runs first
  and is stored as a clamped 16-bit image, which removes the Lanczos overshoot. The final
  16-bit to 8-bit conversion truncates. This is `--resize im`, the default.
* The deep zoom only reproduces well with x87 80-bit arithmetic, which the `-march=i686` build
  used, with c passed in as a double. IEEE double, quad precision and float all fit worse.

Match against the originals (fraction of identical pixels, fraction within ±2):

| | fractal.png | fractal-07518+01441.png |
|---|---|---|
| `--x87` (preset) | 99.4 % / 99.7 % | 94.2 % / 97.3 % |
| `--double` (SIMD) | 99.4 % / 99.7 % | 87.8 % / 92.9 % |
| `--float` (SIMD) | 97.6 % / 98.2 % | 73.7 % / 77.3 % |

The remaining differences are in chaotic pixel-noise areas near the set boundary. There the
iteration count depends on exactly how the old compiler spilled x87 registers.

## Zoom videos

    ./mandel_zoom --x -0.743643887037151 --y 0.131825904205330 -o zoom.webm

renders a video zooming smoothly from the overview (the home view of `mandel_sdl`) into
the point `--x/--y`, by default 1920x1080 at 30 fps for 30 seconds, down to 90 % of the
deepest zoom the digits of `--x/--y` resolve (`--depth`, counted in zoom levels: a pixel the
size of their last digit, but at least as deep as double precision reaches, about 43 levels
at 1080p) or to `--width`. Give `--x/--y` with more digits for a deeper zoom; the frames
then use perturbation (see below), with the target as reference point. The zoom runs at constant speed (every second zooms by the
same factor), easing in and out over the first and last second (`--ease`), and the target
drifts to the screen centre during the first few levels. The iteration count follows the
zoom as in `mandel_sdl` (`--iter` at the overview, `--iter-double`). Every frame is rendered
in full; `--ss 2` supersamples to calm the shimmer of fine detail, at 4x the time. The
parameters `p`/`s` print in `mandel_sdl` work too (their `--width` sets the final view).

Frames are piped into `ffmpeg`, which must be installed. The default codec is AV1
(SVT-AV1), royalty-free like VP9 (`--codec vp9`) and animated WebP (`--codec webp`, the
default for a `.webp` file); `--codec h264` is there for old players. The container follows
the file name (`.webm`, `.mkv`, `.mp4`, `.webp`); `--q` sets the quality, and `-o -` writes
a PPM stream to stdout instead. On 16 cores with AVX-512 a frame of the example above takes
0.03-0.2 s depending on depth, so the default video renders in about 3 minutes.

## Custom renders

    ./mandel --x -0.7441 --y 0.1518 --width 0.0154 --size 4000x4000 --ss 4 \
             --iter 30000 --crop 3000x4000+600+0 -o zoom.png

`--x/--y` is the centre and `--width` the complex width of the canvas; the imaginary axis
points up, as in `mandel_sdl`, unless `--y-down` (the orientation of the 2007 images, which
the presets use). `--hue0/--hstep/--bright/--dark`
set the palette. `--filter box|lanczos|mitchell|triangle` and `--resize exact` select a
plain float resampler. Iteration counts are 32-bit, so `--iter` goes up to 2147483645. The
sample buffer takes 4 bytes per sample (about 1 GB for the `full` preset), and the palette
repeats every 1530/gcd(hstep, 1530) counts, so any count has its colour.
`--x/--y` may have any number of digits, and `--width` goes down to about 1e-590.

## Deep zoom (perturbation, 2048-bit coordinates)

With double precision (the default in all three programs), views whose pixels are smaller
than about 2^-42 times the coordinates switch from the plain kernels to perturbation. That is
about 10 zoom levels before double runs out. From there the zoom goes on to pixels of
2^-1990, a view about 1e-590 wide.

* **Coordinates** are 2048-bit fixed-point numbers (`mandel_deep.h`, no library needed), and
  pixel sizes are doubles scaled by 2^1000. `p`, `s` and the command line take and print the
  centre with as many digits as the depth needs: about 600 at the deepest.
* **Reference orbit:** one point, normally the view centre, is iterated with the precision
  the view needs, at most 2048 bits. Its orbit is stored as doubles. If it escapes before
  `--iter`, a grid of probe pixels picks a point that lives longer. A reference is kept for
  the following views while it lies within about one view of them.
* **Pixels** iterate only their offset from the reference in double precision:
  dz' = (2Z + dz)·dz + dc. They rebase (dz = z, restart the reference at 0) whenever
  |z| < |dz| or the reference has escaped, so one reference suffices.
* **Below the double range:** pixel offsets smaller than 2^-1000 are stored scaled by 2^E
  until they grow past it. The distance estimate's derivative is rescaled as it grows.
* **Kernels:** AVX-512, AVX2 and NEON (4 doubles in GCC/clang vector extensions), and
  scalar. They do the same operations in the same order (no FMA), so they give
  bit-identical results.

The results aren't bit-identical to direct iteration. Measured against the exact escape
counts (each pixel's own orbit at full precision), perturbation was exact on 299 to 300 of
300 sample pixels at every depth tested, from 2^-43 to 2^-1950. Plain double managed 220 of
300 at 2^-43, and nearly none at 2^-52. So perturbation is also the more accurate of the
two in the levels before the old limit. The exception is badly conditioned spots, where
neighbouring pixels differ by 100000 iterations and more. There the counts are noise for
any method short of exact iteration, and a different reference gives different noise.
`mandel` reproduces a deep `mandel_sdl` view from the parameters `p`/`s` print, bit for
bit at `--ss 1`, when both choose the same reference. `mandel_sdl` keeps a reference from
an earlier view while it fits, so in such spots individual pixels can differ.

Iteration times at the switch point, 1920x1080, `--iter 30000`, mean 2086 iterations per
pixel, Zen 5, 16 cores, including choosing the reference (plain double would take 0.08 s,
but inaccurately):

| kernels | perturbation |
|---|---|
| avx512 | 0.32 s |
| avx2 | 0.54 s |
| scalar | 1.28 s |

Perturbation costs about 3.5× the plain kernel per iteration. The cost doesn't grow with
depth, except for the reference orbit: about 1.2 µs per iteration at 2048 bits and 0.3 µs
at 640. A new reference for 65534 iterations at the deepest level takes about 0.2 s, and
up to about 1 s if probing has to try several points. The orbit takes 16 bytes per
iteration (plus up to a million of headroom), so 10 million iterations need about 0.2 GB.
Deep views often need hundreds of thousands of iterations or more. Raise `--iter-max` in
`mandel_sdl`/`mandel_zoom`, or give `mandel` a larger `--iter`.

## License

GPL-2.0-or-later; see [COPYING](COPYING).
