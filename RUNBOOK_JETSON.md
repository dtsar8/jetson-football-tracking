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
COCO-Modell gegen COCO val2017 (Klassen passen; ~1 GB Download beim ersten Lauf, ca. 5000 Bilder):
    docker compose -f compose.jetson.yaml exec fb bash bench/build_engines.sh models/yolo11n.pt coco.yaml 640   # + INT8
    docker compose -f compose.jetson.yaml exec fb python3 -m bench.accuracy --data coco.yaml \
      models/yolo11n.pt models/engines/yolo11n_fp32_640.engine models/engines/yolo11n_fp16_640.engine \
      models/engines/yolo11n_int8_640.engine --classes person "sports ball" --out raw/accuracy_coco.json
Gleiche Power-Mode wie bei den fps-Messungen, nichts anderes parallel. Achtung: INT8 kalibriert auf dem
Split aus `data` – kalibriert er auf val, ist der INT8-Wert leicht geschönt; im Ergebnis vermerken.
Nach dem Fine-Tuning dasselbe mit `models/football.pt` und `datasets/football/data.yaml`.

## 4. Fine-Tuning (geplant)
    python3 bench/train.py --data datasets/football/data.yaml --model models/yolo11n.pt --epochs 60 --name fb_n
    cp runs/train/fb_n/weights/best.pt models/football.pt

## Leistung/Temperatur mitschreiben
    tegrastats --interval 500 --logfile raw/tegra.log &   # … Messung …   kill %1
