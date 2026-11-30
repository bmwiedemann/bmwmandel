
import java.applet.Applet;
import java.awt.*;
import java.awt.image.ColorModel;
import java.awt.image.MemoryImageSource;

public class Start2 extends Applet implements Runnable {
	ThreadGroup appletThreadGroup;
	Thread kicker;
	ColorCanvas canvas;
	
	public void init() {
		setLayout(new BorderLayout());
		add("Center", canvas = new ColorCanvas());
		appletThreadGroup = Thread.currentThread().getThreadGroup();
	}
	
	public synchronized void start() {
		if (canvas.getImage() == null) {
			kicker = new Thread(appletThreadGroup, this);
			kicker.start();
		}
	}
	
	public synchronized void stop() {
		try {
			if (kicker != null) {
				kicker.stop();
			}
		} catch (Exception e) {
		}
		kicker = null;
	}
	
	public void restart() {
		stop();
		canvas.setImage(null);
		start();
	}
	
/*	public static void main(String args[]) {
		Frame f = new Frame("Colormodel");
		Start2	ditherTest = new Start2();
		ditherTest.init();
		f.add("Center", ditherTest);
		f.pack();
		f.show();
		ditherTest.start();
	}*/
	
	public void run() {
		Thread me = Thread.currentThread();
		me.setPriority(3);
		Dimension csize=canvas.size();
		int height=csize.height;
		int width=csize.width;
		int pixels[] = new int[width * height];
		int index = 0;
		for (int y = 0; y < height; y++) {
			for (int x = 0; x < width; x++) {
				pixels[index++] =(255 << 24)|
				((x<=255)?UColor.getColorInt( y*3,255,x ):UColor.getColorInt( y*3,511-x,255 ));
				if (kicker != me) return;
			}
		}
		canvas.setImage(createImage(new MemoryImageSource( width, height,
		ColorModel.getRGBdefault(),pixels, 0, width)));
		kicker = null;
	}
}
