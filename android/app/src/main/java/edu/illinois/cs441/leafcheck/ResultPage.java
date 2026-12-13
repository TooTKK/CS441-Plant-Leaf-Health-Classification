package edu.illinois.cs441.leafcheck;

import android.app.Activity;
import android.app.Dialog;
import android.content.Context;
import android.graphics.Bitmap;
import android.util.Base64;
import android.util.Log;
import android.view.ViewGroup;
import android.webkit.*;
import java.io.*;
import org.json.JSONArray;
import org.json.JSONException;
import org.json.JSONObject;
import static edu.illinois.cs441.leafcheck.LeafEngine.Scan;

/** A self-contained, offline results page. */
final class ResultPage {
    private static final String ORIGIN="https://leafcheck.invalid/";
    interface Actions {
        void next();
        void restart();
    }

    private static String photo(Context c, Scan scan) throws IOException {
        ByteArrayOutputStream bytes=new ByteArrayOutputStream();
        if(scan.sample!=null) {
            // Preserve original licensed samples. A camera photo is always re-encoded
            // from the oriented preview, without the camera file's EXIF metadata.
            try(InputStream in=c.getAssets().open(scan.sample+".jpg")) {
                byte[] block=new byte[16384];
                int n;
                while((n=in.read(block))!=-1)bytes.write(block,0,n);
            }
        } else if(!scan.bitmap.compress(Bitmap.CompressFormat.JPEG,91,bytes)) {
            throw new IOException("Could not encode the preview");
        }
        return Base64.encodeToString(bytes.toByteArray(),Base64.NO_WRAP);
    }

    static String build(Context c, boolean samples, boolean agree, Scan... scans) {
        try {
            JSONArray photos=new JSONArray();
            boolean credits=false;
            for(Scan scan:scans) {
                JSONObject item=new JSONObject();
                item.put("sample",scan.sample);
                credits|=scan.sample!=null;
                item.put("weak",scan.weak);
                item.put("positive",scan.score>0);
                item.put("marker",scan.marker);
                item.put("show",scan.show);
                item.put("millis",scan.millis);
                if(scan.marker && scan.heat!=null) {
                    JSONArray heat=new JSONArray();
                    for(float value:scan.heat)heat.put((double)value);
                    item.put("heat",heat);
                }
                item.put("image",photo(c,scan));
                photos.put(item);
            }
            JSONObject report=new JSONObject();
            report.put("photos",photos);
            report.put("mode",samples?"samples":scans.length==2?"pair":"single");
            report.put("agree",agree);
            if(credits)report.put("credits",LeafEngine.read(c,"credits.txt"));
            return LeafEngine.read(c,"results.html").replace("__SCAN_DATA__",
                    report.toString().replace("<","\\u003c"));
        } catch(IOException | JSONException | OutOfMemoryError e) {
            Log.w("LeafCheck","Could not prepare the result page");
            return null;
        }
    }

    static Dialog open(Activity owner, String html, boolean samples, Actions actions) {
        Dialog dialog=new Dialog(owner,R.style.LeafTheme);
        WebView view=new WebView(owner);
        WebSettings settings=view.getSettings();
        settings.setAllowFileAccess(false);
        settings.setAllowContentAccess(false);
        settings.setBlockNetworkLoads(true);
        settings.setCacheMode(WebSettings.LOAD_NO_CACHE);
        // The only executable code is packaged in results.html. No JavaScript bridge.
        settings.setJavaScriptEnabled(true);
        view.setWebViewClient(new WebViewClient(){
            @Override public boolean shouldOverrideUrlLoading(WebView v, WebResourceRequest request) {
                if(request.isForMainFrame() && dialog.isShowing()) {
                    String url=request.getUrl().toString();
                    if(url.equals(ORIGIN+"close"))dialog.dismiss();
                    else if(url.equals(ORIGIN+"next")){dialog.dismiss();actions.next();}
                    else if(url.equals(ORIGIN+"restart")){dialog.dismiss();actions.restart();}
                }
                return true;
            }
            @Override public void onPageFinished(WebView v,String url) {
                if(!samples)return;
                // Only the built-in diagnostic reports rendering status to logcat.
                v.postDelayed(()->{
                    if(dialog.isShowing())v.evaluateJavascript(
                        "JSON.stringify({loaded:document.getElementById('photo').naturalWidth>0,"
                        +"samples:document.querySelectorAll('#views button').length,"
                        +"rings:document.querySelectorAll('.ring').length,"
                        +"actions:Array.from(document.querySelectorAll('header a'),a=>a.innerText),"
                        +"embedded:location.hostname==='leafcheck.invalid'})",
                        result->Log.i("LeafCheck","Sample page "+result));
                },500);
            }
        });
        dialog.setContentView(view);
        dialog.setOnDismissListener(d->{
            if(view.getParent() instanceof ViewGroup)((ViewGroup)view.getParent()).removeView(view);
            view.destroy();
        });
        dialog.show();
        view.loadDataWithBaseURL(ORIGIN,html,"text/html","UTF-8",null);
        return dialog;
    }
}
