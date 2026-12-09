package de.rd.fb;

import android.app.Activity;
import android.app.AlertDialog;
import android.content.SharedPreferences;
import android.os.Bundle;
import android.text.InputType;
import android.webkit.HttpAuthHandler;
import android.webkit.WebView;
import android.webkit.WebViewClient;
import android.widget.EditText;
import java.net.HttpURLConnection;
import java.net.URL;

/** Vollbild-Hülle für die FB-Web-UI auf dem Jetson: findet den erreichbaren Weg, merkt sich das Passwort. */
public class MainActivity extends Activity {
    private WebView web;
    private SharedPreferences prefs;
    private boolean askedOnce;

    @Override
    protected void onCreate(Bundle state) {
        super.onCreate(state);
        prefs = getSharedPreferences("fb", MODE_PRIVATE);
        web = new WebView(this);
        web.getSettings().setJavaScriptEnabled(true);
        web.getSettings().setMediaPlaybackRequiresUserGesture(false);
        web.setWebViewClient(new WebViewClient() {
            @Override
            public void onReceivedHttpAuthRequest(WebView v, HttpAuthHandler h, String host, String realm) {
                String pw = prefs.getString("pw", null);
                if (pw != null && !askedOnce) { askedOnce = true; h.proceed("fb", pw); }
                else askPassword(h);
            }
            @Override
            public void onPageFinished(WebView v, String url) { askedOnce = false; }
        });
        setContentView(web);
        if (state != null) web.restoreState(state); else findHost();
    }

    private void askPassword(final HttpAuthHandler h) {
        final EditText in = new EditText(this);
        in.setInputType(InputType.TYPE_CLASS_TEXT | InputType.TYPE_TEXT_VARIATION_PASSWORD);
        new AlertDialog.Builder(this).setTitle("FB – Passwort").setView(in).setCancelable(false)
            .setPositiveButton("OK", (d, w) -> {
                String pw = in.getText().toString();
                prefs.edit().putString("pw", pw).apply();
                h.proceed("fb", pw);
            }).show();
    }

    /** Erster erreichbarer Host aus res/values/config.xml (USB vor WLAN vor LAN). */
    private void findHost() {
        final String[] hosts = getResources().getStringArray(R.array.hosts);
        new Thread(() -> {
            String found = hosts[hosts.length - 1];
            for (String h : hosts) {
                try {
                    HttpURLConnection c = (HttpURLConnection) new URL(h).openConnection();
                    c.setConnectTimeout(1500);
                    c.setReadTimeout(1500);
                    c.getResponseCode();   // 200 oder 401 = Server da
                    c.disconnect();
                    found = h;
                    break;
                } catch (Exception ignored) { }
            }
            final String url = found;
            runOnUiThread(() -> web.loadUrl(url));
        }).start();
    }

    @Override
    protected void onSaveInstanceState(Bundle out) { super.onSaveInstanceState(out); web.saveState(out); }

    @Override
    public void onBackPressed() { if (web.canGoBack()) web.goBack(); else super.onBackPressed(); }
}
