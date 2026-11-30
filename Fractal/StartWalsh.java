import java.awt.*;
import java.util.*;
import java.awt.event.*;
import java.applet.Applet;

public class StartWalsh extends Applet implements Runnable {
	Image backBuffer;
	Graphics backGC;
	Dimension backSize;
	Dimension fsize;
	boolean painted;
	private synchronized void newBackBuffer() {
		backBuffer = createImage(fsize.width, fsize.height);
		backGC = backBuffer.getGraphics();
		backSize = fsize;
	}
	public void init() {
		fsize=size();
		painted=false;
		GridBagLayout gridbag = new GridBagLayout();
		GridBagConstraints c = new GridBagConstraints();
		setLayout(gridbag);
		newBackBuffer();
	}
	public void run() {
	}
	public void start() {
		run();
	}
	public void stop() {
	}
	public void update(Graphics g) {
		if (backBuffer == null) g.clearRect(0, 0, fsize.width, fsize.height);
		paint(g);
	}
	public void paint( Graphics g ) {
		if (backBuffer != null) {
			if( !painted) {
//				backGC.setColor(getBackground());
//				backGC.fillRect(0,0,fsize.width,fsize.height);
				paint2(backGC);
			}
			g.drawImage(backBuffer, 0, 0, this);
		} else paint2( g );
	}
	public void paint2( Graphics g ) {
		int y0=0;
		for( int y=y0; y<256; y++ )
		for( int x=0; x<fsize.width; x++ ) {
			g.setColor( UColor.getColor( x*3, y, 255 ) );
			g.fillRect( x, y-y0, 1, 1 );
		}
		for( int y=255-y0/2; y>0; y-- )
		for( int x=0; x<fsize.height; x++ ) {
			g.setColor( UColor.getColor( x*3, 255, 255-y ) );
			g.fillRect( x, 255-y0+y, 1, 1 );
		}
		painted=true;
	}
	/*public static void main(String args[]) {
		Frame f = new Frame("Start");
		f.addWindowListener(
		new WindowAdapter() { public void windowClosing( WindowEvent we ) {
				Runtime.getRuntime().exit( 0 );
			}
		});
		Start2 app = new Start2();
		f.setSize(600, 480);
		app.init();
		f.add("Center", app);
		//f.pack();
		f.show();
	}*/
}
