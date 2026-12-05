# SPDX-License-Identifier: GPL-2.0-or-later
CC      ?= gcc
UNAME_S := $(shell uname -s)
# CFLAGS may be overridden (e.g. by a distribution build with its own optflags);
# a portable build (without -march=native) still uses AVX2/AVX-512 when the
# CPU has them: the kernels are picked at run time.  On 64-bit ARM the NEON
# kernels are always used.
ifeq ($(UNAME_S),Darwin)
# Apple clang already targets the M1 by default
CFLAGS  ?= -O3
else
CFLAGS  ?= -O3 -march=native
endif
# Apple clang has no built-in OpenMP: use Homebrew's libomp if present
# (brew install libomp libpng sdl3 pkg-config), else build single-threaded
ifeq ($(UNAME_S),Darwin)
LIBOMP     := $(shell brew --prefix libomp 2>/dev/null)
OMP_CFLAGS  = $(if $(LIBOMP),-Xpreprocessor -fopenmp -I$(LIBOMP)/include)
OMP_LIBS    = $(if $(LIBOMP),-L$(LIBOMP)/lib -lomp)
else
OMP_CFLAGS  = -fopenmp
endif
PNG_CFLAGS = $(shell pkg-config --cflags libpng 2>/dev/null)
PNG_LIBS   = $(or $(shell pkg-config --libs libpng 2>/dev/null),-lpng)
# -ffp-contract=off: keep a*b+c as separate mul/add (no FMA) so results match
# the plain IEEE double arithmetic of the original Java/C code
MANDEL_CFLAGS = -ffp-contract=off $(OMP_CFLAGS) $(PNG_CFLAGS) -Wall -Wextra
LDLIBS  = $(PNG_LIBS) $(OMP_LIBS) -lm

PREFIX  ?= /usr/local
BINDIR  ?= $(PREFIX)/bin

SDL3_CFLAGS = $(shell pkg-config --cflags sdl3 2>/dev/null)
SDL3_LIBS   = $(shell pkg-config --libs sdl3 2>/dev/null)

all: mandel mandel_zoom $(if $(SDL3_LIBS),mandel_sdl)

mandel: mandel.c mandel_core.h mandel_deep.h
	$(CC) $(CFLAGS) $(MANDEL_CFLAGS) $(LDFLAGS) -o $@ $< $(LDLIBS)

mandel_zoom: mandel_zoom.c mandel_core.h mandel_deep.h
	$(CC) $(CFLAGS) $(MANDEL_CFLAGS) $(LDFLAGS) -o $@ $< $(OMP_LIBS) -lm

mandel_sdl: mandel_sdl.c mandel_core.h mandel_deep.h
	$(CC) $(CFLAGS) $(MANDEL_CFLAGS) $(SDL3_CFLAGS) $(LDFLAGS) -o $@ $< $(LDLIBS) $(SDL3_LIBS)

full.png: mandel
	./mandel --preset full -o $@

07518+01441.png: mandel
	./mandel --preset 07518+01441 -o $@

install: all
	install -d $(DESTDIR)$(BINDIR)
	install -m 755 mandel mandel_zoom $(DESTDIR)$(BINDIR)/
	if [ -e mandel_sdl ]; then install -m 755 mandel_sdl $(DESTDIR)$(BINDIR)/; fi

# only what the Makefile itself generates: saved renders (mandel*.png) are yours
clean:
	rm -f mandel mandel_zoom mandel_sdl full.png 07518+01441.png

.PHONY: all clean install
