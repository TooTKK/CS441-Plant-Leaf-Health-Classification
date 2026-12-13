package edu.illinois.cs441.leafcheck;

import android.app.*;
import android.content.*;
import android.content.res.ColorStateList;
import android.graphics.*;
import android.graphics.drawable.*;
import android.net.Uri;
import android.os.Bundle;
import android.provider.MediaStore;
import android.util.Log;
import android.view.*;
import android.widget.*;
import java.io.*;
import java.util.Locale;
import java.util.concurrent.*;
import static android.view.ViewGroup.LayoutParams.*;
import static edu.illinois.cs441.leafcheck.LeafEngine.Scan;

public final class MainActivity extends Activity {
    static final int INK=0xff143c2d, GREEN=0xff126344, GRAY=0xff546b5e, BG=0xfff5f7f0;
    static final int CAMERA=51, PICK=52;
    static final int GRANT=Intent.FLAG_GRANT_READ_URI_PERMISSION | Intent.FLAG_GRANT_WRITE_URI_PERMISSION;
    static final ExecutorService WORKER=Executors.newSingleThreadExecutor();
    static final LeafEngine ENGINE=new LeafEngine();
    private ScrollView scroll;
    private LinearLayout main, samples, switcher;
    private TextView heading, detail, state, shoot, choose, reset, original, retaken, examples, report;
    private String document;
    private Dialog page;
    private ProgressBar loader;
    private PhotoView photo;
    private Bitmap cover;
    private Scan first, second;
    private boolean busy, pending, pairDemo;
    private int dp(float x) { return Math.round(x*getResources().getDisplayMetrics().density); }

    private LinearLayout line() {
        LinearLayout l=new LinearLayout(this); l.setGravity(Gravity.CENTER_VERTICAL);
        l.setOrientation(LinearLayout.HORIZONTAL);return l;
    }
    private TextView text(String s,int size,int color,boolean bold) {
        TextView t=new TextView(this);
        t.setText(s); t.setTextSize(size); t.setTextColor(color);t.setIncludeFontPadding(false);
        if(bold)t.setTypeface(Typeface.create("sans-serif-medium",Typeface.NORMAL));
        return t;
    }
    private GradientDrawable shape(int bg,int radius,int stroke) {
        GradientDrawable s=new GradientDrawable();
        s.setCornerRadius(dp(radius));s.setColor(bg);
        if(stroke!=0)s.setStroke(dp(1),stroke);
        return s;
    }
    private void buttonLook(View t, int bg,int radius,int stroke) {
        t.setBackground(new RippleDrawable(ColorStateList.valueOf(0x29719680),shape(bg,radius,stroke),null));
        t.setClickable(true);t.setFocusable(true);
    }
    private TextView action(String s,boolean primary,int icon) {
        TextView t=text(s,16,primary?Color.WHITE:INK,true);
        t.setGravity(Gravity.CENTER);
        buttonLook(t,primary?GREEN:Color.WHITE,17,primary?0:0xffccdcd0);
        if(icon!=0){
            t.setCompoundDrawablesRelativeWithIntrinsicBounds(icon,0,0,0);
            t.setCompoundDrawablePadding(dp(7)); t.setPadding(dp(15),0,dp(14),0);
        }
        return t;
    }
    private void add(View v,int height,int margin) {
        LinearLayout.LayoutParams params=new LinearLayout.LayoutParams(MATCH_PARENT,height<0?WRAP_CONTENT:dp(height));
        params.topMargin=dp(margin); main.addView(v,params);
    }
    private void cell(LinearLayout row,View item,float weight,int h,int gap) {
        LinearLayout.LayoutParams p=new LinearLayout.LayoutParams(0,h<0?WRAP_CONTENT:dp(h),weight);
        p.leftMargin=dp(gap); row.addView(item,p);
    }
    private void layout() {
        scroll=new ScrollView(this);scroll.setFillViewport(true);scroll.setBackgroundColor(BG);
        main=new LinearLayout(this);main.setOrientation(LinearLayout.VERTICAL);
        main.setPadding(dp(21),dp(14),dp(21),dp(20));
        scroll.addView(main,new ScrollView.LayoutParams(MATCH_PARENT,WRAP_CONTENT));
        LinearLayout bar=line();
        ImageView logo=new ImageView(this);logo.setImageResource(R.drawable.leaf);
        bar.addView(logo,dp(38),dp(38));
        TextView brand=text("LeafCheck",24,INK,true);
        brand.setLetterSpacing(-.04f);cell(bar,brand,1,-1,10);
        TextView about=text("About",14,GREEN,true);
        about.setGravity(Gravity.CENTER);buttonLook(about,0xffe4eee1,18,0);
        about.setOnClickListener(v->about());
        bar.addView(about,dp(76),dp(38));add(bar,44,0);
        photo=new PhotoView(this);
        int screen=Math.round(getResources().getDisplayMetrics().heightPixels/getResources().getDisplayMetrics().density);
        add(photo,Math.max(210,Math.min(322,(int)(screen*.34))),17);
        switcher=line();
        original=action("First photo",false,0);retaken=action("Second photo",false,0);
        original.setOnClickListener(v->viewScan(first));retaken.setOnClickListener(v->viewScan(second));
        cell(switcher,original,1,44,0);cell(switcher,retaken,1,44,8);add(switcher,44,10);
        state=text("",12,GREEN,true);state.setLetterSpacing(.09f);
        add(state,-1,20);
        heading=text("",27,INK,true);heading.setLetterSpacing(-.032f);add(heading,-1,7);
        detail=text("",15,GRAY,false); detail.setLineSpacing(dp(2),1.1f); add(detail,-1,8);
        report=action("View results",false,0);
        report.setOnClickListener(v->openReport());add(report,48,14);
        loader=new ProgressBar(this,null,android.R.attr.progressBarStyleHorizontal);
        loader.setIndeterminate(true);loader.setVisibility(View.GONE);add(loader,6,12);
        LinearLayout buttons=line();
        shoot=action("Take photo",true,R.drawable.camera);
        choose=action("Gallery",false,R.drawable.gallery);
        cell(buttons,shoot,1.28f,57,0);cell(buttons,choose,1,57,10);
        shoot.setOnClickListener(v->camera());choose.setOnClickListener(v->pick());
        add(buttons,57,18);
        reset=text("Start over",15,GREEN,true);reset.setGravity(Gravity.CENTER);
        buttonLook(reset,0x00ffffff,14,0); reset.setOnClickListener(v->clear());add(reset,46,8);
        examples=text("Try a sample",16,INK,true);add(examples,-1,23);
        samples=line();add(samples,58,11);
        sample("apple","Apple",0);sample("grape","Grape",8);sample("tomato","Tomato",8);
        TextView note=text("On-device analysis   •   No photo uploads",12,GRAY,false);
        note.setGravity(Gravity.CENTER);add(note,-1,18);
        setContentView(scroll);
        scroll.setOnApplyWindowInsetsListener((v, insets)->{
            v.setPadding(insets.getSystemWindowInsetLeft(),insets.getSystemWindowInsetTop(),
                insets.getSystemWindowInsetRight(),insets.getSystemWindowInsetBottom()); return insets;
        });
        try { cover=LeafEngine.load(this,null,"grape"); } catch(IOException ignored) {}
    }
    private void sample(String file,String title,int gap) {
        LinearLayout l=line(); l.setGravity(Gravity.CENTER);
        buttonLook(l,Color.WHITE,15,0xffdce6da);
        ImageView thumb=new ImageView(this);thumb.setScaleType(ImageView.ScaleType.CENTER_CROP);
        thumb.setBackground(shape(Color.WHITE,10,0));thumb.setClipToOutline(true);
        try(InputStream stream=getAssets().open(file+".jpg")){
            BitmapFactory.Options opts=new BitmapFactory.Options();opts.inSampleSize=4;
            thumb.setImageBitmap(BitmapFactory.decodeStream(stream,null,opts));
        }catch(IOException ignored){}
        l.addView(thumb,dp(31),dp(34));
        TextView t=text(title,13,INK,true);t.setPadding(dp(5),0,0,0);l.addView(t);
        l.setOnClickListener(v->analyze(null,file));cell(samples,l,1,56,gap);
    }

    @Override public void onCreate(Bundle saved) {
        super.onCreate(saved);
        layout();
        // A camera app may cause Android to reclaim the activity during a retake.
        // Read the private preview before clearing any stale session state.
        if(saved!=null && saved.containsKey("firstScore")) {
            File cache=new File(getCacheDir(),"first.jpg");
            Bitmap b=BitmapFactory.decodeFile(cache.getPath());
            if(b!=null) {
                pairDemo=saved.getBoolean("pair");
                first=new Scan();first.bitmap=b;first.weak=true;first.score=saved.getFloat("firstScore");
                first.hash=saved.getLong("hash");first.x=saved.getFloat("x");first.y=saved.getFloat("y");
                first.marker=saved.getBoolean("marker");
                first.heat=saved.getFloatArray("heat");first.show=saved.getFloat("show");
                first.millis=saved.getLong("millis");first.sample=saved.getString("sample");
                pending=true;result();
                Scan restored=first;
                WORKER.execute(()->{
                    String html=ResultPage.build(getApplicationContext(),false,false,restored);
                    runOnUiThread(()->{
                        if(!isDestroyed() && first==restored && second==null) {
                            document=html;controls(busy);
                        }
                    });
                });
                cache.delete();
                return;
            }
        }
        clear();
        if(saved==null && "samples".equals(getIntent().getStringExtra("check"))) {
            // Only bundled sample images are available to this diagnostics command.
            testSamples();
        }
    }

    @Override protected void onSaveInstanceState(Bundle out) {
        super.onSaveInstanceState(out);
        if(!pending || first==null)return;
        try(FileOutputStream f=openPreview()){
            first.bitmap.compress(Bitmap.CompressFormat.JPEG,91,f);
            out.putFloat("firstScore",first.score);out.putLong("hash",first.hash); out.putBoolean("pair",pairDemo);
            out.putFloat("x",first.x);out.putFloat("y",first.y);out.putBoolean("marker",first.marker);
            out.putFloatArray("heat",first.heat);out.putFloat("show",first.show);
            out.putLong("millis",first.millis);out.putString("sample",first.sample);
        } catch(IOException ignored) {}
    }
    private FileOutputStream openPreview() throws IOException {
        return new FileOutputStream(new File(getCacheDir(),"first.jpg"));
    }
    private void clear() {
        first=second=null;pending=false;pairDemo=false;document=null;
        new File(getCacheDir(),"first.jpg").delete();
        photo.show(cover,null,"Grape    /    Example");
        label("APPLE    /    GRAPE    /    TOMATO",GREEN,"Check a leaf",
                "Use natural light. Keep one leaf in focus and fill about half the frame with it.");
        controls(false);scroll.scrollTo(0,0);
    }
    private void label(String line,int color,String title,String message) {
        state.setTextColor(color);state.setText(line);heading.setText(title);detail.setText(message);
    }
    private void controls(boolean loading) {
        busy=loading;
        loader.setVisibility(busy?View.VISIBLE:View.GONE);
        report.setVisibility(!busy && document!=null ? View.VISIBLE : View.GONE);
        report.setText(first==null?"View sample results":"View results");
        reset.setVisibility(!busy && first!=null ? View.VISIBLE:View.GONE);
        switcher.setVisibility(!busy && second!=null ? View.VISIBLE:View.GONE);
        int vis=first==null && !busy ? View.VISIBLE:View.GONE;
        examples.setVisibility(vis);samples.setVisibility(vis);
        shoot.setText(pending?(pairDemo?"Next view":"Retake"):"Take photo");
        choose.setText("Gallery");
        shoot.setEnabled(!busy);choose.setEnabled(!busy);shoot.setAlpha(busy?.5f:1f);choose.setAlpha(busy?.5f:1f);
        choose.setVisibility(pending && pairDemo ? View.GONE:View.VISIBLE);
        if(pending && pairDemo)shoot.setCompoundDrawables(null,null,null,null);
        else shoot.setCompoundDrawablesRelativeWithIntrinsicBounds(R.drawable.camera,0,0,0);
    }
    private void viewScan(Scan s) {
        if(s==null)return;
        photo.show(s.bitmap,s,s.sample==null?"Selected photo":"Example photo");
        original.setTextColor(s==first?GREEN:GRAY);retaken.setTextColor(s==second?GREEN:GRAY);
        buttonLook(original,s==first?0xffdceddc:Color.WHITE,15,0);
        buttonLook(retaken,s==second?0xffdceddc:Color.WHITE,15,0);
    }
    private void result() {
        Scan current=second==null?first:second;
        boolean together=second!=null && ENGINE.agree(first,second);
        pending=second==null && first.weak;
        viewScan(current);
        String source=pairDemo?"SAMPLE PAIR":current.sample!=null?"SAMPLE":"YOUR PHOTO";
        String basis=together?"BOTH VIEWS":second!=null?"SECOND VIEW":source;
        if(pending) {
            label(source+"    /    LOW CONFIDENCE",0xff845516,"One more view",
                    pairDemo?"The first photo is unclear. Try the second view of this grape plant."
                     :"Move closer to the same leaf and take another photo from a different angle.");
        } else if(current.weak && !together) {
            label("TWO VIEWS    /    LOW CONFIDENCE",0xff845516,"Still uncertain",
                    "Check both sides of the leaf in daylight. The two photos do not give enough evidence.");
        } else if(current.score>0) {
            label(basis+"    /    CHECK CLOSER",0xff9c481e,"Possible disease",
                    (current.marker?"Check the yellow ring and nearby leaves. ":"Check both sides and nearby leaves. ")+
                    "A photo alone cannot confirm the cause.");
        } else {
            label(basis+"    /    CHECK COMPLETE",GREEN,"No obvious symptoms",
                    "This view looks healthy. If another leaf has spots or discoloration, check it separately.");
        }
        controls(false);scroll.scrollTo(0,0);
    }

    private void openReport() {
        if(document==null) {toast("The web page is unavailable. See the result on this screen.");return;}
        if(page!=null && page.isShowing())return;
        try {
            page=ResultPage.open(this,document,first==null,new ResultPage.Actions(){
                public void next(){if(pending)camera();}
                public void restart(){clear();}
            });
        } catch(RuntimeException | LinkageError e) {
            toast("Could not open the result page. Check Android System WebView.");
        }
    }
    private void camera() {
        if(busy)return;
        if(pairDemo && pending) { analyze(null,"pair2");return; }
        CaptureProvider.file(this).delete();
        Intent i=new Intent(MediaStore.ACTION_IMAGE_CAPTURE);
        i.putExtra(MediaStore.EXTRA_OUTPUT,CaptureProvider.URI);
        i.setClipData(ClipData.newRawUri("Photo",CaptureProvider.URI));i.addFlags(GRANT);
        try {startActivityForResult(i,CAMERA);}
        catch(ActivityNotFoundException | SecurityException e){ toast("Camera unavailable. Choose a photo from Gallery."); }
    }
    private void pick() {
        if(busy)return;
        Intent i=new Intent(Intent.ACTION_OPEN_DOCUMENT).setType("image/*").addCategory(Intent.CATEGORY_OPENABLE);
        i.addFlags(Intent.FLAG_GRANT_READ_URI_PERMISSION);
        try {startActivityForResult(i,PICK);} catch(ActivityNotFoundException e){toast("Photo picker unavailable.");}
    }
    @Override protected void onActivityResult(int request,int code,Intent data) {
        super.onActivityResult(request,code,data);
        if(request==CAMERA) {
            revokeUriPermission(CaptureProvider.URI, GRANT);
            if(code==RESULT_OK && CaptureProvider.file(this).length()>0)analyze(CaptureProvider.URI,null);
            else {CaptureProvider.file(this).delete(); if(code==RESULT_OK)toast("The camera did not save a photo.");}
        } else if(request==PICK && code==RESULT_OK && data!=null && data.getData()!=null) {
            if("content".equals(data.getData().getScheme()))analyze(data.getData(),null);
        }
    }
    private void toast(String s) { Toast.makeText(this,s,Toast.LENGTH_LONG).show(); }
    private void analyze(Uri uri,String sample) {
        if(busy)return;
        new File(getCacheDir(),"first.jpg").delete();
        final Scan prior=pending?first:null;
        controls(true);label("ON DEVICE",GREEN,"Checking the leaf…","Looking for visible symptoms across the photo.");
        WORKER.execute(()->{
            try {
                Scan s=ENGINE.classify(getApplicationContext(),uri,sample,prior);
                String html=prior==null ? ResultPage.build(getApplicationContext(),false,false,s)
                        : ResultPage.build(getApplicationContext(),false,ENGINE.agree(prior,s),prior,s);
                runOnUiThread(()->{
                    if(isFinishing()||isDestroyed())return;
                    if(prior!=null)second=s;
                    else {first=s;second=null;pairDemo="pair1".equals(sample);}
                    document=html;
                    result();
                    openReport();
                });
            } catch(Exception | LinkageError | OutOfMemoryError e) {
                Log.e("LeafCheck","Processing failed: "+e.getClass().getSimpleName());
                runOnUiThread(()->{
                    if(isFinishing()||isDestroyed())return;
                    if(first!=null)result();else clear();
                    toast(e instanceof LeafEngine.Duplicate?"This looks like the first photo. Change the angle and try again."
                          :"Could not check this image. Try a clear JPEG or restart LeafCheck.");
                });
            } finally { if(CaptureProvider.URI.equals(uri))CaptureProvider.file(this).delete(); }
        });
    }
    private void about() {
        String[] options={"Try a two-photo example","How to read results","Photo credits and licenses","Run offline sample check"};
        new AlertDialog.Builder(this).setTitle("About LeafCheck").setItems(options,(d,i)->{
            if(busy)return;
            if(i==0){clear();analyze(null,"pair1");}
            if(i==1)message("How it works","For apple, grape and tomato leaves. LeafCheck runs DINOv2 on your phone. It does not upload your photos.\n\nTap a yellow ring on the results page to inspect that area. The rings are approximate. Low confidence prompts one retake of the same plant.\n\nCamera apps and photo providers may keep their own copies.");
            if(i==2)licenses();
            if(i==3){clear();testSamples();}
        }).setNegativeButton("Close",null).show();
    }
    private void message(String title,String s) {
        new AlertDialog.Builder(this).setTitle(title).setMessage(s).setPositiveButton("Close",null).show();
    }
    private void licenses() {
        String[] names={"Sample photos","DINOv2","ONNX Runtime","Third-party notices"};
        String[] files={"credits.txt","dino-license.txt","ort-license.txt","ort-notices.txt"};
        new AlertDialog.Builder(this).setTitle("Credits").setItems(names,(d,i)->{
            try {message(names[i],LeafEngine.read(this,files[i]));}catch(IOException e){toast("Could not open the notice.");}
        }).show();
    }
    private void testSamples() {
        controls(true);label("LOCAL SELF-CHECK",GREEN,"Testing sample photos…","No camera or gallery access is used.");
        WORKER.execute(()->{
            try {
                Scan[] scans=new Scan[5];
                int index=0;
                Scan previous=null;
                for(String name:new String[]{"apple","grape","tomato","pair1","pair2"}){
                    Scan s=ENGINE.classify(getApplicationContext(),null,name,"pair2".equals(name)?previous:null);
                    String tag=s.weak?"Retake":s.score>0?"Possible disease":"No obvious symptoms";
                    String line=String.format(Locale.US,"%s  %s  %.2f s",name,tag,s.millis/1000.);
                    scans[index++]=s;
                    Log.i("LeafCheck",line+" score="+s.score+" marker="+s.marker);
                    if("pair2".equals(name) && (!previous.weak || s.weak || s.score<=0))
                        throw new IOException("Unexpected pair result");
                    previous=s;
                }
                String html=ResultPage.build(getApplicationContext(),true,false,scans);
                Log.i("LeafCheck","Sample check complete");
                runOnUiThread(()->{
                    if(isDestroyed()||isFinishing())return;
                    clear();document=html;controls(false);openReport();
                });
            }catch(Exception | OutOfMemoryError | LinkageError e){
                Log.e("LeafCheck","Bundled sample check failed",e);
                runOnUiThread(()->{if(!isDestroyed()&&!isFinishing()){clear();message("Sample check failed",e.getClass().getSimpleName());}});
            }
        });
    }
    @Override protected void onDestroy(){
        if(page!=null && page.isShowing())page.dismiss();
        if(isFinishing()){CaptureProvider.file(this).delete();new File(getCacheDir(),"first.jpg").delete();}
        super.onDestroy();
    }
}
