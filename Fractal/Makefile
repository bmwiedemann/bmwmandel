CFLAGS=-Wall -O3 -march=i686
i=30000
s=400
halfsize=$(shell expr $s / 2)
t=/mnt/data/tmp

all: run conv

compile: fractal

run: compile
	./fractal $i $s > $t/out.rgb

conv:
#	resize 9000x9000 -crop 6750x9000+1350+0 $t/out.rgb $t/fractal.png
	convert -size $sx$s -depth 8 -resize $(halfsize)x$(halfsize) $t/out.rgb $t/fractal.jpg
	rm -f /tmp/magick*

disp:
	display -size $sx$s -depth 8 $t/out.rgb


rsync:
	rm -f *.jpg *.png out.rgb fractal
	rsync --cvs-exclude --exclude=".*swp" -vzPa ../C wiedemann@192.168.0.244:~/stuff/code/java/Fractal/

