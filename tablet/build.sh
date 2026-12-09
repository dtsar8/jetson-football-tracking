#!/usr/bin/env bash
# Baut tablet/FB.apk ohne Gradle. Voraussetzung: ANDROID_SDK mit build-tools;34.0.0 + platforms;android-23, JDK 17 (JAVA_HOME).
set -euo pipefail
cd "$(dirname "$0")"
SDK="${ANDROID_SDK:?ANDROID_SDK setzen}"; BT="$SDK/build-tools/34.0.0"; JAR="$SDK/platforms/android-23/android.jar"
rm -rf build && mkdir -p build/gen build/classes build/dex
"$BT/aapt2" compile --dir res -o build/res.zip
"$BT/aapt2" link -I "$JAR" --manifest AndroidManifest.xml --java build/gen -o build/unsigned.apk build/res.zip
"$JAVA_HOME/bin/javac" --release 8 -classpath "$JAR" -d build/classes $(find src build/gen -name '*.java')
"$BT/d8" --min-api 21 --lib "$JAR" --output build/dex $(find build/classes -name '*.class')
(cd build/dex && zip -q ../unsigned.apk classes.dex)
"$BT/zipalign" -f 4 build/unsigned.apk build/aligned.apk
[[ -f debug.keystore ]] || "$JAVA_HOME/bin/keytool" -genkeypair -keystore debug.keystore -storepass android -keypass android \
  -alias fb -keyalg RSA -validity 10000 -dname "CN=FB" >/dev/null
"$BT/apksigner" sign --ks debug.keystore --ks-pass pass:android --out FB.apk build/aligned.apk
echo "-> tablet/FB.apk"
