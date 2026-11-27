# mandel – C/AVX-512 port of Fractal.java / fractal.c

    make
    ./mandel --preset full        -o full.png          # ≈ ../fractal.png
    ./mandel --preset 07518+01441 -o 07518+01441.png   # ≈ ../fractal-07518+01441.png
    ./mandel --help

Presets use the slow-but-faithful 80-bit `--x87` iteration (about 1–1.5 min on 16 cores).
Add `--double` to the command for the AVX-512 path (about 4 s of iteration).

## Interactive viewer (SDL3)

    sudo zypper in SDL3-devel     # `make` builds mandel_sdl once SDL3 is found
    ./mandel_sdl                  # full screen at desktop resolution
    ./mandel_sdl --window 1280x800 --x -0.7435 --y 0.1314 --width 0.01 --zoom 15

| input | action |
|---|---|
| mouse wheel | zoom in/out by `--zoom` % per notch (default 20) around the pointer |
| left drag | pan |
| `+` / `-` | double / halve max iterations (default `--iter 1000`) |
| `1` `2` `3` | precision: double (AVX-512, the default) / float / x87 |
| `r` | reset view |
| `p` | print the matching `mandel` command for a hi-res render of this view |
| `s` | save the screen as PNG (centre and width in the filename), also prints the command |
| `Esc` / `q` | quit |

The imaginary axis points up, so add `--flip` when rendering the same view with `mandel`;
the printed command already includes it.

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
Zooming stops at the precision limit of the
chosen arithmetic (around 1e-16 relative for double and x87, since c is a double; around
1e-7 for float).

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
| `--double` (AVX-512) | 99.4 % / 99.7 % | 87.8 % / 92.9 % |
| `--float` (AVX-512, 16 lanes) | 97.6 % / 98.2 % | 73.7 % / 77.3 % |

The remaining differences are in chaotic pixel-noise areas near the set boundary. There the
iteration count depends on exactly how the old compiler spilled x87 registers.

## Custom renders

    ./mandel --x1 -0.7518 --y1 0.1441 --span 0.0154 --canvas 4000x4000 --ss 4 \
             --iter 30000 --crop 3000x4000+600+0 -o zoom.png

`--flip` puts y1 at the bottom (math orientation). `--hue0/--hstep/--bright/--dark`
set the palette. `--filter box|lanczos|mitchell|triangle` and `--resize exact` select a
plain float resampler. Iteration counts are stored as uint16, so `--iter` must be < 65535.
