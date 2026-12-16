# FB – Football player tracking on Jetson Orin Nano

Edge-AI case study: detect and track players and the ball in football video **on a Jetson Orin Nano (15 W)**, then measure and optimise the whole pipeline – not only the model.

**Pipeline with COCO weights: 10.7 → 30.7 fps end-to-end (2.9×)** on the same clip and hardware. **Fine-tuned roles model (TensorRT FP16): 26.6 fps — ball visibility on this clip comes from the hybrid COCO ball fallback (27.1 % of frames at 16.0 fps).** Details and raw numbers: [results/RESULTS.md](results/RESULTS.md).

COCO pipeline steps:

| Step | fps e2e |
|---|---:|
| Baseline – PyTorch, double CPU encoding | 10.7 |
| Pipeline fix – single-pass encoder (Orin Nano has no NVENC) | 21.3 |
| TensorRT FP32 engine | 23.3 |
| **TensorRT FP16 engine** | **30.7** |

## What it does
- Detector (Ultralytics YOLO11n) → tracker (ByteTrack via `trackers`) → per-player stats: distance, zones, ball possession, passes
- Small web UI (FastAPI) to upload a clip and get an annotated video + table
- Benchmark tooling in `bench/`: per-stage timing, TensorRT engine build on device, tegrastats logging

## Method
1. Measure end-to-end first, then per stage (`bench/e2e.py` → `stage_ms_per_frame`)
2. Fix the biggest bottleneck, re-measure (Amdahl: optimise what dominates)
3. Record versions per run (`bench/env_capture.sh`); Jetson base image is tag-pinned and torch is pinned via `constraints.txt`, other dependencies resolve at build time and are recorded, not locked. Keep weights/engines out of Git, verify by sha256
4. Claim only what is measured – FP32/FP16/INT8 accuracy is validated in `results/RESULTS.md`; open items stay listed there

## Quick start (Jetson)
See [RUNBOOK_JETSON.md](RUNBOOK_JETSON.md).

Prerequisites (not in git): create `.env` from `.env.example` and set `FB_PASSWORD` (compose requires it); place a test clip at `data/clip.mp4` (source/license: `data/CLIP_SOURCE.md`) and COCO weights at `models/yolo11n.pt` (sha256 `0ebbc80d4a7680d14987a577cd21342b65ecfd94632bd9a8da63ae6417644ee1`).

    docker compose -f compose.jetson.yaml up -d --build
    docker compose -f compose.jetson.yaml exec fb python3 -m bench.e2e --demo
    docker compose -f compose.jetson.yaml exec fb bash bench/build_engines.sh
    docker compose -f compose.jetson.yaml exec fb python3 -m bench.e2e data/clip.mp4 --encoder pipe \
      --weights models/engines/yolo11n_fp16_640.engine

Notes for Jetson:
- TensorRT comes from JetPack on the host and is mounted into the container (no pip wheels for Jetson).
- `YOLO_AUTOINSTALL=false`: no silent package installs at runtime; dependencies are in the image.

## Tests
    PYTHONPATH=. python3 -m unittest discover -s tests

(In the Jetson container all dependencies are preinstalled; on a PC use the vendored deps if present: `PYTHONPATH=.vendor:$PWD python3 -m unittest discover -s tests`.)

## Roadmap
- [x] Fine-tune on football dataset v20 (ball/goalkeeper/player/referee; mAP50 0.775 on valid) – ball recall weak (R 0.32 valid, 0.2 % of clip frames); hybrid COCO ball fallback added and measured on device (ball 27.1 % at 16.0 fps, 15 W; isolated fb_n2 ball 0.6 % on this clip – domain gap, see RESULTS.md)
- [x] mAP PyTorch vs FP32 vs FP16 vs INT8 on COCO val2017 (FP16 −0.08 pp, INT8 −1.2 pp) and football valid (FP16 +0.14 pp, INT8 −1.18 pp) – see [results/RESULTS.md](results/RESULTS.md)
- [x] MAXN vs 15 W, fps per watt (hybrid: MAXN 30.66 fps @ 12.45 W mean = 2.46 fps/W; 15 W 2.45 fps/W)
- [ ] GPU pre/post-processing, DeepStream comparison

## Licences
Code: AGPL-3.0 (see LICENSE) because Ultralytics YOLO is AGPL-3.0. Tracker `trackers`: Apache-2.0.
Test clip: Mixkit License, not included. Pipeline idea based on Roboflow's public football tracking tutorial; no paid APIs.

---
**Kurzfassung (DE):** Edge-AI-Fallstudie auf Jetson Orin Nano: Profiling der gesamten Video-Pipeline, Engpass doppeltes CPU-Encoding behoben (2,0×), danach TensorRT FP16 – insgesamt 2,9× End-to-End bei 15 W. Messmethodik, Rohwerte und offene Punkte sind dokumentiert.
