import java.awt.*;
import java.util.*;
import java.awt.event.*;
import java.applet.Applet;

public class Start extends Applet implements Runnable {
	Fractal fr;
	int x1,y1;
	Dimension fsize;
	static boolean javar=false;
	public void init() {
		if( javar ) fsize=new Dimension( 200, 200 );
		else fsize=size();
		GridBagLayout gridbag = new GridBagLayout();
		GridBagConstraints c = new GridBagConstraints();
		setLayout(gridbag);
		//		setSize(300, 100);
		//		Button runbutton=new Button("Start");
		//		add(runbutton);
		//		runbutton.addActionListener( new ActionListener() { public void actionPerformed( ActionEvent ae ) {
		//			System.out.println("text");
		//		}});
		//String=getParameter("model");
		fr=new Fractal( fsize.width, fsize.height, -2, -1.75, 1.5, 1.75 );
	}
	public void run() {
		/*		InputStream is = null;
		try {
		Thread.currentThread().setPriority(Thread.MIN_PRIORITY);
		is = new URL(getDocumentBase(), mdname).openStream();
		}*/
	}
	public void start() {
		//if (md == null && message == null)
		//new Thread(this).start();
		run();
	}
	public void stop() {
	}
	public boolean mouseDown(Event e, int x, int y) {
		x1=x;
		y1=y;
		return true;
	}
	public boolean mouseUp(Event e, int x2, int y2) {
		if( (e.modifiers & Event.SHIFT_MASK) != 0 ) {
			fr.maxiteration*=2;//Right mousebutton
		}else {
			if( e.controlDown() ) fr.maxiteration/=2;//Middle mousebutton
			else fr.newInterval( x1, y1, x2, y2 );
		}
		repaint();
		return true;
	}
	public void update(Graphics g) {
		//g.clearRect(0, 0, fsize.width, fsize.height);
		paint(g);
	}
	public void paint( Graphics g ) {
		fr.paint(g);
		g.setColor( Color.black );
	}
/*	public static void main(String args[]) {
		Frame f = new Frame("Start");
		f.addWindowListener(
		new WindowAdapter() { public void windowClosing( WindowEvent we ) {
				Runtime.getRuntime().exit( 0 );
			}
		});
		Start app = new Start();
		javar=true;
		f.setSize(200, 200);
		app.init();
		f.add("Center", app);
		//f.pack();
		f.show();
	}*/
}
