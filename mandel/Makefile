# SPDX-License-Identifier: GPL-2.0-or-later
CC      ?= gcc
# CFLAGS may be overridden (e.g. by a distribution build with its own optflags);
# a portable build (without -march=native) still uses AVX2/AVX-512 when the
# CPU has them: the kernels are picked at run time
CFLAGS  ?= -O3 -march=native
# -ffp-contract=off: keep a*b+c as separate mul/add (no FMA) so results match
# the plain IEEE double arithmetic of the original Java/C code
MANDEL_CFLAGS = -ffp-contract=off -fopenmp -Wall -Wextra
LDLIBS  = -lpng -lm

PREFIX  ?= /usr/local
BINDIR  ?= $(PREFIX)/bin

SDL3_CFLAGS = $(shell pkg-config --cflags sdl3 2>/dev/null)
SDL3_LIBS   = $(shell pkg-config --libs sdl3 2>/dev/null)

all: mandel $(if $(SDL3_LIBS),mandel_sdl)

mandel: mandel.c mandel_core.h
	$(CC) $(CFLAGS) $(MANDEL_CFLAGS) $(LDFLAGS) -o $@ $< $(LDLIBS)

mandel_sdl: mandel_sdl.c mandel_core.h
	$(CC) $(CFLAGS) $(MANDEL_CFLAGS) $(SDL3_CFLAGS) $(LDFLAGS) -o $@ $< $(LDLIBS) $(SDL3_LIBS)

full.png: mandel
	./mandel --preset full -o $@

07518+01441.png: mandel
	./mandel --preset 07518+01441 -o $@

install: all
	install -d $(DESTDIR)$(BINDIR)
	install -m 755 mandel $(DESTDIR)$(BINDIR)/
	if [ -e mandel_sdl ]; then install -m 755 mandel_sdl $(DESTDIR)$(BINDIR)/; fi

# only what the Makefile itself generates: saved renders (mandel*.png) are yours
clean:
	rm -f mandel mandel_sdl full.png 07518+01441.png

.PHONY: all clean install
