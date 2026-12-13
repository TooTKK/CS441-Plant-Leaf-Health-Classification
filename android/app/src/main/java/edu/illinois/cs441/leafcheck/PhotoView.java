package edu.illinois.cs441.leafcheck;

import android.content.Context;
import android.graphics.*;
import android.view.View;

/** Full-frame photo, optional zoom around the most suspicious patch. */
final class PhotoView extends View {
    Bitmap image;
    LeafEngine.Scan scan;
    private final Paint paint=new Paint(Paint.ANTI_ALIAS_FLAG | Paint.FILTER_BITMAP_FLAG);
    private final float d;
    private boolean zoom;
    String caption="Grape    /    Example";
    PhotoView(Context c) {
        super(c);
        d=getResources().getDisplayMetrics().density;
        setContentDescription("Leaf preview");
        setOnClickListener(v -> {
            if (scan!=null && scan.marker) { zoom=!zoom; invalidate(); }
        });
    }
    void show(Bitmap b, LeafEngine.Scan s, String text) {
        image=b; scan=s; zoom=false; caption=text;
        setContentDescription(text+(s!=null && s.marker ? ". Tap to magnify the marked area." : ""));
        setClickable(s!=null && s.marker);
        invalidate();
    }
    private static float clamp(float x,float lo,float hi){ return Math.max(lo,Math.min(x,hi)); }
    @Override protected void onDraw(Canvas c) {
        float w=getWidth(), h=getHeight();
        Path frame=new Path();
        frame.addRoundRect(0,0,w,h,23*d,23*d,Path.Direction.CW);
        c.save(); c.clipPath(frame);
        c.drawColor(0xff152f25);
        if (image!=null) {
            float iw=image.getWidth(), ih=image.getHeight();
            boolean cover=scan==null || zoom;
            float factor=(cover ? Math.max(w/iw,h/ih) : Math.min(w/iw,h/ih))*(zoom?2.3f:1f);
            iw*=factor; ih*=factor;
            float left=(w-iw)/2, top=(h-ih)/2;
            if (zoom) {
                left=clamp(w/2-iw*scan.x,w-iw,0);
                top=clamp(h/2-ih*scan.y,h-ih,0);
            }
            paint.setStyle(Paint.Style.FILL); paint.setColor(Color.WHITE);
            c.drawBitmap(image,null,new RectF(left,top,left+iw,top+ih),paint);
            if (scan==null) {
                paint.setShader(new LinearGradient(0,h*.50f,0,h,0,0x99031a0c,Shader.TileMode.CLAMP));
                c.drawRect(0,0,w,h,paint);
                paint.setShader(null);
                paint.setColor(0xeeffffff); paint.setStrokeCap(Paint.Cap.ROUND); paint.setStrokeWidth(2*d);
                paint.setStyle(Paint.Style.STROKE);
                for(int i=0;i<4;i++){
                    c.save(); c.scale((i&1)==0?1:-1,(i&2)==0?1:-1,w/2,h/2);
                    Path tick=new Path(); tick.moveTo(43*d,21*d);tick.lineTo(30*d,21*d);
                    tick.quadTo(21*d,21*d,21*d,30*d);tick.lineTo(21*d,43*d);
                    c.drawPath(tick,paint);c.restore();
                }
                paint.setStyle(Paint.Style.FILL); paint.setTextSize(13*d); paint.setFakeBoldText(true);
                c.drawText(caption,38*d,h-32*d,paint);
                paint.setFakeBoldText(false);
            } else if (scan.marker) {
                float x=left+scan.x*iw, y=top+scan.y*ih;
                float r=zoom?34*d:19*d;
                paint.setStyle(Paint.Style.STROKE);
                paint.setStrokeWidth(5*d);paint.setColor(0x9514190c);c.drawCircle(x,y,r,paint);
                paint.setStrokeWidth(2.6f*d);paint.setColor(0xffffe462);c.drawCircle(x,y,r,paint);
                paint.setStyle(Paint.Style.FILL);
                paint.setTextSize(12*d);
                String text=zoom?"Show full photo":"Tap to zoom";
                float line=y>h*.68f?24*d:h-20*d;
                paint.setColor(0xc0112619);
                float box=paint.measureText(text)/2;
                c.drawRoundRect(w/2-box-12*d,line-16*d,w/2+box+12*d,line+9*d,14*d,14*d,paint);
                paint.setColor(Color.WHITE);c.drawText(text,w/2-box,line,paint);
            }
        }
        c.restore();
    }
}
