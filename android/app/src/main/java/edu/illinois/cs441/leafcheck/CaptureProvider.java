package edu.illinois.cs441.leafcheck;

import android.content.*;
import android.database.Cursor;
import android.database.MatrixCursor;
import android.net.Uri;
import android.os.ParcelFileDescriptor;
import android.provider.OpenableColumns;
import java.io.*;

/** Temporary camera output only. The camera gets URI access for this file alone. */
public final class CaptureProvider extends ContentProvider {
    static final Uri URI = Uri.parse("content://edu.illinois.cs441.leafcheck.capture/capture.jpg");
    static File file(Context c) { return new File(c.getCacheDir(), "capture.jpg"); }
    @Override public boolean onCreate() { return true; }
    @Override public String getType(Uri u) { return URI.equals(u) ? "image/jpeg" : null; }
    @Override public ParcelFileDescriptor openFile(Uri u, String mode) throws FileNotFoundException {
        if (!URI.equals(u)) throw new FileNotFoundException();
        return ParcelFileDescriptor.open(file(getContext()), ParcelFileDescriptor.parseMode(mode));
    }
    @Override public Cursor query(Uri u, String[] cols, String s, String[] args, String order) {
        if (!URI.equals(u)) return null;
        String name = OpenableColumns.DISPLAY_NAME, size = OpenableColumns.SIZE;
        if (cols == null) cols = new String[] {name, size};
        MatrixCursor c = new MatrixCursor(cols);
        MatrixCursor.RowBuilder row = c.newRow();
        for (String col: cols) {
            if (name.equals(col)) row.add("leaf.jpg");
            else if (size.equals(col)) row.add(file(getContext()).length());
            else row.add(null);
        }
        return c;
    }
    @Override public Uri insert(Uri u, ContentValues v) { throw new UnsupportedOperationException(); }
    @Override public int update(Uri u, ContentValues v, String w, String[] a) { return 0; }
    @Override public int delete(Uri u, String w, String[] a) { return 0; }
}
