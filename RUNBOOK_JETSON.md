# Runbook – Jetson Orin Nano

Voraussetzung: JetPack 6.x (L4T R36.4), Docker mit NVIDIA-Runtime, Basisimage `pytorch:r36.4.tegra-aarch64-cu126-22.04`.
Alle Messwerte landen in `raw/` (nicht im Git); zusammengefasst in `results/RESULTS.md`.

## 0. Code auf das Gerät
    rsync -av --exclude .git --exclude .vendor --exclude 'models/*.engine' --exclude raw/ ./ <user>@<board>:~/FB/

## 1. Umgebung + Baseline (PyTorch, COCO yolo11n)
    cd ~/FB
    bash bench/env_capture.sh
    docker compose -f compose.jetson.yaml up -d --build
    docker compose -f compose.jetson.yaml exec fb python3 -m bench.e2e --demo        # Selbsttest
    docker compose -f compose.jetson.yaml exec fb python3 -m bench.e2e data/clip.mp4 --encoder mjpg --out raw/e2e_baseline.json
Offline-Gerät: `models/yolo11n.pt` vorher ablegen (sha256 prüfen), dann ist kein Internet nötig.

## 2. Pipeline-Profiling
    docker compose -f compose.jetson.yaml exec fb python3 -m bench.e2e data/clip.mp4 --encoder pipe --out raw/e2e_pipe.json
`stage_ms_per_frame` zeigt decode / detect / track / draw / encode.

## 3. TensorRT-Engines (auf dem Gerät bauen – gerätespezifisch)
    docker compose -f compose.jetson.yaml exec fb bash bench/build_engines.sh            # FP32 + FP16, 640
    docker compose -f compose.jetson.yaml exec fb python3 -m bench.e2e data/clip.mp4 --encoder pipe \
      --weights models/engines/yolo11n_fp16_640.engine --out raw/e2e_trt_fp16.json
TensorRT kommt aus JetPack (Host) und wird per Volume eingebunden – pip-Wheels für aarch64/Jetson existieren nicht.
INT8 nur mit Kalibrierdatensatz: `bash bench/build_engines.sh models/football.pt datasets/football/data.yaml 640`.

## 3b. Genauigkeit PyTorch vs FP32/FP16/INT8 (mAP)
Nur COCO val2017 (~1 GB) statt komplettem coco.yaml (~20 GB train):
    mkdir -p datasets/coco/images datasets/coco/labels
    curl -fLO https://github.com/ultralytics/assets/releases/download/v0.0.0/coco2017labels.zip && python3 -m zipfile -e coco2017labels.zip datasets/coco
    curl -fLO http://images.cocodataset.org/zips/val2017.zip && python3 -m zipfile -e val2017.zip datasets/coco/images
    find datasets/coco/images/val2017 -name "*.jpg" | sed "s|datasets/coco/||" | sort > datasets/coco/val2017.txt
    # datasets/coco_val.yaml wie für die Läufe oben erstellt:
    #   path: /app/datasets/coco
    #   train: val2017.txt
    #   val: val2017.txt
    #   names: vollständige COCO-Klassenliste (80 Klassen) aus Ultralytics' coco.yaml, Indizes unverändert
INT8 kalibrieren auf coco128 (train2017-Bilder, keine Überschneidung mit val2017):
    yolo export model=models/yolo11n.pt format=engine imgsz=640 device=0 workspace=2 int8=True data=coco128.yaml
    mv models/yolo11n.engine models/engines/yolo11n_int8_640.engine
Messen (gleicher Power-Mode wie fps-Messungen, nichts parallel):
    docker compose -f compose.jetson.yaml exec fb python3 -m bench.accuracy --data datasets/coco_val.yaml \
      models/yolo11n.pt models/engines/yolo11n_{fp32,fp16,int8}_640.engine \
      --classes person "sports ball" --out raw/accuracy_coco.json
Nach dem Fine-Tuning dasselbe mit `models/football.pt` und `datasets/football/data.yaml`.

## 3c. Hybrid Ball-Fallback A/B (Variante A, auf dem Gerät)
Fußball-Modell findet den Ball auf dem Ziel-Clip kaum (0.2 % der Frames, COCO: 27 %); `YoloDetector` nutzt deshalb COCO (`yolo11n`) nur als Ball-Fallback, wenn das Fußball-Modell keinen Ball sieht. Zuerst sicherstellen, dass `models/engines/yolo11n_fp16_640.engine` existiert (`bash bench/build_engines.sh models/yolo11n.pt - 640`), sonst greift langsamer PyTorch-Fallback aus `models/yolo11n.pt` (im Feld `model` der JSON-Ausgabe sichtbar). A/B sequenziell, gleicher Power-Mode, nichts parallel:
    docker compose -f compose.jetson.yaml exec fb python3 -m bench.e2e data/clip.mp4 --encoder pipe \
      --weights models/engines/football_fp16_640.engine --no-ball-fallback --out raw/e2e_football_fp16_only.json
    docker compose -f compose.jetson.yaml exec fb python3 -m bench.e2e data/clip.mp4 --encoder pipe \
      --weights models/engines/football_fp16_640.engine --out raw/e2e_football_fp16_hybrid.json
Erwartet: ball_frame_ratio deutlich höher im Hybrid, detect_ms/frame um den zweiten Engine-Durchlauf schlechter. Beide JSONs nach `raw/` auf dem PC übernehmen.

## 4. Fine-Tuning (done 2026-12-14, siehe results/RESULTS.md)
    python3 bench/train.py --data datasets/football/data.yaml --model models/yolo11n.pt --epochs 60 --name fb_n
    cp runs/detect/runs/train/fb_n/weights/best.pt models/football.pt
    # Hinweis: Ultralytics legt den Run unter runs/detect/runs/train/<name>/ an (project-Pfad nestet).

## Leistung/Temperatur mitschreiben
    tegrastats --interval 500 --logfile raw/tegra.log &   # … Messung …   kill %1

## Tablet als Bildschirm (USB, ohne Netzfreigabe)
Android-Tablet per USB am Jetson, USB-Debugging an. adb läuft in einem eigenen Container (kein sudo/adb auf dem Host nötig),
`adb reverse` leitet `localhost:8888` des Tablets auf die FB-UI des Jetson:
    docker run -d --name fb-adb --restart unless-stopped --privileged --net=host \
      -v /dev/bus/usb:/dev/bus/usb -v adbkeys:/root/.android pytorch:r36.4.tegra-aarch64-cu126-22.04 \
      bash -c "apt-get update -qq && apt-get install -y -qq adb; adb start-server; while true; do adb wait-for-device; adb reverse tcp:8888 tcp:8888; sleep 10; done"
Beim ersten Start auf dem Tablet „USB-Debugging zulassen → immer“ bestätigen (Schlüssel liegt im Volume `adbkeys`).
Auf dem Tablet: Browser → http://localhost:8888. `style.css` hat Fallbacks für alte Browser (Android 6: ohne CSS-Variablen/grid/flex-gap).

## Zugang per WLAN und LAN
`~/FB/.env` auf dem Jetson (nicht im Git, chmod 600): `FB_PASSWORD` (UI, Benutzer `fb`), `AP_PASSWORD` (WLAN), `FB_DEMO_JOB`.
- LAN: http://<jetson>:8888, Basic Auth. Video-Links tragen ein signiertes `?t=` (Mediaplayer alter Browser schickt keine Basic Auth).
- Eigener Hotspot "FB-Jetson" (WPA2, 2,4 GHz Kanal 6, 192.168.50.1/24, kein Routing ins LAN). Ohne sudo per Container:
      docker run -d --name fb-ap --restart unless-stopped --privileged --net=host --env-file .env \
        -v $PWD/ap:/ap pytorch:r36.4.tegra-aarch64-cu126-22.04 /ap/start.sh
  Tablet: WLAN "FB-Jetson" → Browser http://192.168.50.1:8888. Abschalten: `docker rm -f fb-ap`.
- Demo-Knopf: zeigt die fertige Auswertung `FB_DEMO_JOB` (echter Clip), sonst das synthetische Beispiel.

## 5. Letzte Geräte-Session vor Rückgabe (~19.12.2026) – Checkliste
Einmal durchlaufen, alles Messbare vorher erledigen; danach `raw/` komplett auf den PC übernehmen (T8):
    bash bench/env_capture.sh   # env_*.txt in raw/ ablegen (Gerät, Versionen, Power-Mode)
    nvpmodel -q --verbose       # aktuellen Power-Mode notieren (Ausgangslage 15 W)
1. **Hybrid-A/B** nach Schritt 3c (beide JSONs, Feld `model` prüft Fallback-Engine).
2. **MAXN-Zeile**: ein Befehl auf dem Gerät: `sudo bash bench/final_device_session.sh` – findet die MAXN-ID in `/etc/nvpmodel.conf`, misst Hybrid-FP16-E2E mit pipe + tegrastats und schaltet per trap garantiert auf den vorherigen Modus (15 W) zurück. fps/Watt aus fps_e2e und mittlerem VDD_IN der tegrastats-Logs rechnen. (Vom PC aus nicht ausführbar: sudo braucht ein Passwort auf dem Gerät.)
3. **Crash-Test (T6)**: `docker compose -f compose.jetson.yaml up -d`, `docker compose ... ps` (Healthcheck muss nach start_period auf `healthy` gehen), dann Crash simulieren: `docker exec fb-fb-1 python3 -c "import os,signal; os.kill(1, signal.SIGTERM)"` – PID 1 (uvicorn) beendet sich, `restart: unless-stopped` muss den Container ohne Handeingriff zurückbringen (`RestartCount` steigt, Health wieder `healthy`); Logs als Nachweis nach `raw/` kopieren. **Achtung:** `docker kill` ist eine explizite Operator-Stopp – `unless-stopped` startet danach bewusst nicht neu (gemessen 2026-12-14). Und `SIGKILL` an PID 1 aus dem Namespace heraus ignoriert der Kernel (Init-Schutz) – ebenfalls gemessen.
4. **T8-Backup**: `raw/` (alle JSONs/Logs, Engine-Hashes), `models/engines/`-Liste mit sha256 (`sha256sum models/engines/*`), Test-Clips und `env_*.txt` auf den PC übertragen; erst danach Gerät zurückgeben.
