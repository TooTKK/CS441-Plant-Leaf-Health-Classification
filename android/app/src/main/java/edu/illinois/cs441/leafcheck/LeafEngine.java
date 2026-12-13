package edu.illinois.cs441.leafcheck;

import android.content.Context;
import android.content.res.AssetFileDescriptor;
import android.graphics.*;
import android.net.Uri;
import android.os.SystemClock;
import ai.onnxruntime.*;
import java.io.*;
import java.nio.*;
import java.nio.channels.FileChannel;
import java.util.Collections;
import org.json.JSONObject;

/** Single-worker inference. Image bytes and predictions stay on this device. */
final class LeafEngine {
    static final int SIDE = 448;
    private OrtEnvironment env;
    private OrtSession session;
    private float threshold, show;
    private MappedByteBuffer weights;

    static final class Scan {
        Bitmap bitmap;
        float score, x, y;
        float[] heat;
        float show;
        boolean weak, marker;
        long hash, reflected, millis;
        String sample;
    }

    static String read(Context c, String filename) throws IOException {
        try (InputStream in = c.getAssets().open(filename);
             ByteArrayOutputStream bytes = new ByteArrayOutputStream()) {
            byte[] buf = new byte[8192];
            int n;
            while ((n = in.read(buf)) != -1) bytes.write(buf, 0, n);
            return bytes.toString("UTF-8");
        }
    }

    private void start(Context c) throws Exception {
        if (session != null) return;
        JSONObject meta = new JSONObject(read(c, "leaf.json"));
        if (meta.getInt("size") != SIDE) throw new IOException("Unexpected input dimensions");
        threshold = (float) meta.getDouble("threshold");
        show = (float) meta.getDouble("show");
        try (AssetFileDescriptor fd = c.getAssets().openFd("leaf.onnx");
             FileInputStream stream = fd.createInputStream()) {
            weights = stream.getChannel().map(FileChannel.MapMode.READ_ONLY, fd.getStartOffset(), fd.getLength());
        }
        env = OrtEnvironment.getEnvironment();
        try (OrtSession.SessionOptions opts = new OrtSession.SessionOptions()) {
            opts.setIntraOpNumThreads(4);
            opts.setInterOpNumThreads(1);
            opts.addConfigEntry("session.intra_op.allow_spinning", "0");
            session = env.createSession(weights, opts);
        }
    }

    static Bitmap load(Context c, Uri uri, String sample) throws IOException {
        ImageDecoder.Source source;
        if (sample != null) source = ImageDecoder.createSource(c.getAssets(), sample + ".jpg");
        else if (CaptureProvider.URI.equals(uri)) source = ImageDecoder.createSource(CaptureProvider.file(c));
        else source = ImageDecoder.createSource(c.getContentResolver(), uri);
        return ImageDecoder.decodeBitmap(source, (decoder, info, src) -> {
            int w = info.getSize().getWidth(), h = info.getSize().getHeight();
            float f = Math.min(1f, 2304f / Math.max(w, h));
            if (f < 1) decoder.setTargetSize(Math.max(1, Math.round(w*f)), Math.max(1, Math.round(h*f)));
            decoder.setAllocator(ImageDecoder.ALLOCATOR_SOFTWARE);
            decoder.setTargetColorSpace(ColorSpace.get(ColorSpace.Named.SRGB));
        });
    }

    // A separable, antialiased triangle filter mirrors training-time bilinear resizing.
    // Android's default point-pair interpolation can discard tiny lesions on downsampling.
    private static int[] resize(int[] pixels, int width, int height, int n) {
        int[] result = new int[height*n];
        double factor = (double)width / n, radius = Math.max(1, factor);
        for (int j=0; j<n; j++) {
            double center = (j+.5)*factor;
            int from = Math.max(0, (int)(center - radius + .5));
            int to = Math.min(width, (int)(center + radius + .5));
            double[] weights = new double[to-from];
            double sum = 0;
            for (int i=from; i<to; i++) {
                double w = Math.max(0, 1-Math.abs(i+.5-center)/radius);
                weights[i-from] = w;
                sum += w;
            }
            for (int y=0; y<height; y++) {
                double red=0, green=0, blue=0;
                for (int k=from; k<to; k++) {
                    int p=pixels[y*width+k];
                    double weight=weights[k-from];
                    red += weight * ((p>>16)&255);
                    green += weight * ((p>>8)&255);
                    blue += weight * (p&255);
                }
                result[j*height+y] = Color.rgb((int)(red/sum+.5), (int)(green/sum+.5), (int)(blue/sum+.5));
            }
        }
        return result;
    }

    private static FloatBuffer input(Bitmap bitmap) {
        int w=bitmap.getWidth(), h=bitmap.getHeight(), area=SIDE*SIDE;
        int[] rgb = new int[w*h];
        bitmap.getPixels(rgb,0,w,0,0,w,h);
        int[] square = resize(resize(rgb,w,h,SIDE),h,SIDE,SIDE);
        FloatBuffer data=ByteBuffer.allocateDirect(3*area*4).order(ByteOrder.nativeOrder()).asFloatBuffer();
        for (int i=0;i<area;i++) {
            int p=square[i];
            data.put(i,(Color.red(p)/255f-.485f)/.229f);
            data.put(area+i,(Color.green(p)/255f-.456f)/.224f);
            data.put(2*area+i,(Color.blue(p)/255f-.406f)/.225f);
        }
        return data;
    }

    private static void fingerprint(Scan s) {
        Bitmap b = s.bitmap;
        while (b.getWidth()>36 || b.getHeight()>32) {
            b = Bitmap.createScaledBitmap(b,Math.max(9,b.getWidth()/2),Math.max(8,b.getHeight()/2),true);
        }
        b = Bitmap.createScaledBitmap(b,9,8,true);
        for(int y=0;y<8;y++) {
            int[] gray=new int[9];
            for(int x=0;x<9;x++) {
                int p=b.getPixel(x,y);
                gray[x]=(299*Color.red(p)+587*Color.green(p)+114*Color.blue(p)+500)/1000;
            }
            for(int x=0;x<8;x++) {
                s.hash=(s.hash<<1) | (gray[x+1]>gray[x]?1:0);
                s.reflected=(s.reflected<<1) | (gray[7-x]>gray[8-x]?1:0);
            }
        }
    }

    static final class Duplicate extends IOException {}

    Scan classify(Context context, Uri uri, String sample, Scan prior) throws Exception {
        Scan s=new Scan();
        s.bitmap=load(context, uri, sample);
        s.sample=sample;
        fingerprint(s);
        if (prior!=null && Math.min(Long.bitCount(s.hash^prior.hash),
                Long.bitCount(s.reflected^prior.hash))<=5) throw new Duplicate();
        start(context);
        long begin=SystemClock.elapsedRealtime();
        try (OnnxTensor image=OnnxTensor.createTensor(env,input(s.bitmap),new long[]{1,3,SIDE,SIDE});
             OrtSession.Result results=session.run(Collections.singletonMap("photo",image))) {
            s.score=((OnnxTensor)results.get(0)).getFloatBuffer().get(0);
            FloatBuffer map=((OnnxTensor)results.get(1)).getFloatBuffer();
            if (!Float.isFinite(s.score) || map.remaining()!=1024) throw new IOException("Unexpected model output");
            s.heat=new float[1024];
            s.show=show;
            map.get(s.heat);
            int peak=0;
            for(int i=0;i<1024;i++) {
                if (!Float.isFinite(s.heat[i])) throw new IOException("Invalid patch value");
                if (s.heat[i]>s.heat[peak]) peak=i;
            }
            s.x=(peak%32+.5f)/32;
            s.y=(peak/32+.5f)/32;
            s.weak=Math.abs(s.score)<threshold;
            s.marker=s.score > -threshold && s.heat[peak]>=show;
        }
        s.millis=SystemClock.elapsedRealtime()-begin;
        return s;
    }

    boolean agree(Scan first, Scan second) {
        return first.weak && second.weak && first.score*second.score>0
                && Math.abs(first.score+second.score)>=1.5f*threshold;
    }
}
