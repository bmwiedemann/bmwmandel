#include <stdio.h>
#include <strings.h>
#include <unistd.h>
#include <stdlib.h>

static int calcmandel(double zx, double zy, int maxiteration)
{
	int n;
	double cx=zx, cy=zy, sqrx, sqry;
	for(n=0; n<maxiteration; ++n) {
			sqrx=zx*zx;
			sqry=zy*zy;
			if(sqrx+sqry>4){
				return n;
			}
			zy=2*zx*zy+cy;
			zx=sqrx-sqry+cx;
		}
	return -1;
}

static void colormap(int hue, int dark, int bright, unsigned char *out)
{
	const int ff=0xff, maxhue=6*ff;
	unsigned char *rgb=out;
	int h1,h2,i;
	/// limit to 0..maxhue range
	hue=(hue%maxhue+maxhue)%maxhue;
	h1=hue/ff;
	h2=hue%ff;
	switch (h1) {
		case 0:rgb[0]=ff;rgb[1]=h2;break;
		case 1:rgb[0]=ff-h2;rgb[1]=ff;break;
		case 2:rgb[1]=ff;rgb[2]=h2;break;
		case 3:rgb[1]=ff-h2;rgb[2]=ff;break;
		case 4:rgb[0]=h2;rgb[2]=ff;break;
		case 5:rgb[0]=ff;rgb[2]=ff-h2;break;
	}
	
	for(i=0; i<3; i++ ) {
		rgb[i]=((255+((rgb[i]-255)*bright)/255)*dark)/255;
	}
}

/** calculate one line from x1 to x2
	@param buf :output will receive steps*3 RGB values
*/
static void drawmandelline(double x1, double x2, double y, int steps, unsigned char *buf, int maxiteration)
{
	int i;
	unsigned char *p=buf;
	double s=(x2-x1)/steps;
	bzero(buf, steps*3); // set black
	for(i=0; i<steps; ++i) {
		int res=calcmandel(x1+i*s, y, maxiteration);
		if(res>=0) {
			colormap(1000+res*70, 255, 205, p);
		}
		p+=3;
	}
}

void drawmandelrect(double x1, double y1, double x2, double y2, int steps, int maxiteration)
{
	int y;
	double s=(y2-y1)/steps;
	int bufsize=steps*3;
	void *buf=malloc(bufsize); // mem for one line

	for(y=0; y<steps; ++y) {
		double vy=y1+y*s;
		drawmandelline(x1,x2, vy, steps, buf, maxiteration);
		write(1,buf, bufsize);
		fprintf(stderr, "y=%i = %lf\n", y, vy);
	}
	free(buf);
}

int main(int argc, char **argv) {
	int steps=100;
	int maxiteration=1000;
	if(argc>1) {
		steps=atoi(argv[argc-1]);
		--argc;
		maxiteration=atoi(argv[argc-1]);
	}
	double s=0.0154, x1=-0.7518, y1=0.1441;
	drawmandelrect(x1,y1,x1+s,y1+s, steps, maxiteration);
	return 0;
}

