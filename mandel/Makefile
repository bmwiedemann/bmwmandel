# SPDX-License-Identifier: GPL-2.0-or-later
CC      = gcc
# -ffp-contract=off: keep a*b+c as separate mul/add (no FMA) so results match
# the plain IEEE double arithmetic of the original Java/C code
CFLAGS  = -O3 -march=native -ffp-contract=off -fopenmp -Wall -Wextra
LDLIBS  = -lpng -lm

SDL3_CFLAGS = $(shell pkg-config --cflags sdl3 2>/dev/null)
SDL3_LIBS   = $(shell pkg-config --libs sdl3 2>/dev/null)

all: mandel $(if $(SDL3_LIBS),mandel_sdl)

mandel: mandel.c mandel_core.h
	$(CC) $(CFLAGS) -o $@ $< $(LDLIBS)

mandel_sdl: mandel_sdl.c mandel_core.h
	$(CC) $(CFLAGS) $(SDL3_CFLAGS) -o $@ $< $(LDLIBS) $(SDL3_LIBS)

full.png: mandel
	./mandel --preset full -o $@

07518+01441.png: mandel
	./mandel --preset 07518+01441 -o $@

# only what the Makefile itself generates: saved renders (mandel*.png) are yours
clean:
	rm -f mandel mandel_sdl full.png 07518+01441.png

.PHONY: all clean
