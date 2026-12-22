# Results – Jetson Orin Nano 8 GB, 2026-12-08

Setup: JetPack 6 (L4T R36.4.4), TensorRT 10.3.0, torch 2.11 (CUDA), Ultralytics 8.4.201, power mode **15 W**, batch 1, imgsz 640.
Model: YOLO11n, COCO weights (classes `person`, `sports ball`) – no fine-tuning yet (baseline setup of 2026-12-08; fine-tuning follows below).
Clip: 46 s, 1280×720, 25 fps, 1150 frames, Mixkit License (aerial + pitch-level shots), not redistributed.
Every row: full pipeline decode → detect → ByteTrack → draw → H.264 encode. Run-to-run variation ≈ ±1 %.

## End-to-end
| # | Change | Backend | fps e2e | detect ms/frame | encode ms/frame | ball found in frames |
|---|---|---|---:|---:|---:|---:|
| 1 | Baseline | PyTorch FP32 | 10.67 | 35.7 | 23.4 + 30.1 (2nd pass) | 27.9 % |
| 2 | Single-pass encoder (raw frames → ffmpeg pipe) | PyTorch FP32 | 21.34 | 37.9 | 4.2 | 27.9 % |
| 3 | TensorRT | TRT FP32 | 23.30 | 31.9 | – | 27.0 % |
| 4 | TensorRT | **TRT FP16** | **30.68** | 22.3 | 4.2 | 27.0 % |

**Overall: 2.9× end-to-end.** The largest single gain (2.0×) came from the pipeline, not from the model.

## Where the time goes (row 4)
| Stage | ms/frame | Share |
|---|---:|---:|
| decode | 2.1 | 6.5 % |
| detect (pre + inference + post) | 22.4 | 68.6 % |
| track (ByteTrack) | 2.6 | 8.0 % |
| draw | 1.0 | 3.2 % |
| encode (x264, parallel process) | 4.2 | 12.8 % |

Detect split (Ultralytics timings, median / p95 over 1120 frames after warm-up):
| Phase | median ms | p95 ms | Runs on |
|---|---:|---:|---|
| preprocess (letterbox, normalise) | 4.64 | 5.03 | CPU |
| inference TensorRT FP16 | 10.98 | 11.20 | GPU |
| postprocess (NMS) | 6.09 | 6.39 | CPU |

## Engine build (on device)
| Precision | Build time | Size | Peak host RAM |
|---|---:|---:|---:|
| FP32 | 301 s | 12.6 MB | 2.5 GB |
| FP16 | 481 s | 8.7 MB | 2.7 GB |

## Power (baseline run, tegrastats)
VDD_IN ≈ 7.3 W average, SoC ≈ 50 °C, no throttling. GPU (GR3D) idle in most samples of the baseline → pipeline was CPU-bound.

## Findings
1. Orin Nano has **no NVENC**. Baseline encoded twice on CPU (MJPG, then x264). A single x264 pass in a separate process doubles throughput.
2. After that, detection dominates (81 %) – only now TensorRT pays off (FP16 +32 % vs FP32 engine).
3. Half of "detection" is CPU Python (pre/post). Next levers: MAXN mode, GPU pre/post-processing, DeepStream.
4. Ball recall with COCO weights is low (≈ 27 % of frames, small ball in aerial shots) → fine-tuning on football data is the next step.

## Accuracy: PyTorch vs TensorRT (COCO val2017)
yolo11n COCO weights, COCO val2017 (5000 images), imgsz 640, batch 1, conf 0.001, iou 0.7, 15 W, `bench/accuracy.py` (Ultralytics 8.4.201, TensorRT 10.3). Raw: `raw/accuracy_coco.json`.

| Model | mAP50 | mAP50-95 | Δ mAP50-95 (pp) | person Δ (pp) | sports ball Δ (pp) | inference ms |
|---|---:|---:|---:|---:|---:|---:|
| PyTorch | 0.5461 | 0.3888 | ref | ref (0.518) | ref (0.366) | 28.6 |
| TRT FP32 | 0.5450 | 0.3878 | −0.09 | +0.05 | −1.35 | 19.9 |
| TRT FP16 | 0.5450 | 0.3880 | −0.08 | +0.05 | −1.36 | 11.0 |
| TRT INT8 | 0.5338 | 0.3768 | −1.20 | −1.14 | −2.66 | 8.8 |

INT8: calibrated on coco128 (train2017 images, no overlap with val2017), build 709 s, engine 5.3 MB.

Reading:
- FP16 = FP32 within 0.02 pp → **FP16 costs no measurable accuracy** vs the FP32 engine.
- Ball −1.35 pp already appears at FP32, so it is not a precision effect. Likely cause (not verified): the .pt run uses rectangular letterbox, the static engine always 640×640.
- INT8: −1.2 pp overall, −2.7 pp on the ball (the class that is already weakest), for −20 % inference time (11.0 → 8.8 ms). Inference is no longer the bottleneck in the e2e pipeline (CPU pre/post ≈ 10.7 ms) → **FP16 stays the default**.

## Fine-tuned football model (2026-12-14)
Dataset: football-players-detection v20 (Roboflow, CC BY 4.0), 298/49/25 images, classes ball/goalkeeper/player/referee (`datasets/README.md`).
Training: YOLO11n → 60 epochs, imgsz 640, batch 16 on PC CPU (torch 2.15.0+cpu via `.vendor`, Ultralytics 8.4.200), `bench/train.py`, 3404 s total. Weights: `models/football.pt`, sha256 `89aded7a510132b4b1778c3638b818c9a754b305775ddb780d63d527d4766e2a` (run dir `runs/detect/runs/train/fb_n/` – project path nests under `runs/detect/`).

Valid split (49 images, final `model.val` after training): P 0.886, R 0.726, mAP50 0.775, mAP50-95 0.459 (epoch 60 = best).

| Class | P | R | mAP50 | mAP50-95 | Instances |
|---|---:|---:|---:|---:|---:|
| ball | 0.829 | 0.323 | 0.329 | 0.100 | 45 |
| goalkeeper | 0.934 | 0.795 | 0.909 | 0.565 | 39 |
| player | 0.931 | 0.964 | 0.979 | 0.664 | 973 |
| referee | 0.865 | 0.820 | 0.882 | 0.508 | 117 |

Ball recall is the weak point (dataset imbalance: 7427 player vs 327 ball annotations overall).

### Accuracy: PyTorch vs TensorRT (football valid, Jetson)
Same protocol as the COCO section above (imgsz 640, batch 1, conf 0.001, iou 0.7, `bench/accuracy.py`), raw: `raw/accuracy_football.json`. 49 images → deltas below ≈ ±0.3 pp are noise.

| Model | mAP50 | mAP50-95 | Δ mAP50-95 (pp) | inference ms |
|---|---:|---:|---:|---:|
| PyTorch | 0.7747 | 0.4591 | ref | 33.6 |
| TRT FP32 | 0.7677 | 0.4615 | +0.25 | 19.5 |
| TRT FP16 | 0.7677 | 0.4605 | +0.14 | 10.6 |
| TRT INT8 | 0.7751 | 0.4473 | −1.18 | 8.3 |

INT8 per-class Δ mAP50-95: goalkeeper −1.67, player −1.62, referee −1.26, ball −0.17 pp. Ball ≈ 0.10 in every variant – its problem is in the training data, not the precision.

### Engine build (on device, from `models/football.pt`)
| Precision | Build time | Size |
|---|---:|---:|
| FP32 | 209 s | 12 MB |
| FP16 | 461 s | 8.3 MB |
| INT8 (calibrated on `datasets/football/data.yaml`) | 641 s | 5.3 MB |

sha256: FP32 `efdc8c4e585b1d174e500d3f6a658feb388e320256b1e5550e655d9ea1a19211`, FP16 `03fb65152b90761f832cc1ab139521d3310e99498d2ca0424bb78809036351f9`, INT8 `e6f268dd63b6713cfdb94008a5c805eeca4ff10dbd0bfe4f615049b4768254ff` (full list: `raw/engine_hashes_jetson.txt`).

### End-to-end (same clip/protocol as above, `--encoder pipe`, sequential runs)
| Backend | fps e2e | detect ms/frame | track ms/frame | ball found in frames |
|---|---:|---:|---:|---:|
| PyTorch (`football.pt`) | 20.24 | 35.0 | 8.1 | 0.2 % |
| TRT FP16 | 26.60 | 20.2 | 11.1 | 0.2 % |
| TRT INT8 | 30.36 | 17.5 | 9.6 | 0.0 % |

FP16 = 1.31× e2e vs PyTorch on the fine-tuned model; INT8 = 1.50× (30.36 fps, `raw/e2e_football_int8.json`) at −1.18 pp mAP50-95. Track share is now 29 % (next lever per Amdahl). Tegrastats peaks ≈ 44.5 °C, VDD_IN ≈ 7–8 W, no throttling (`raw/tegra_football_*.log`; the pytorch log also contains preceding idle from a stray logger process). Tabellarische Übersicht aller Läufe: `results/summary.csv`, Diagramm: `results/summary_fps_map.png`. Anonymisierte Roh-JSON-Kopien der gemessenen Läufe: `results/evidence/` (Originale in `raw/`, lokal).
Ball in the pipeline: 0.2 % of frames at conf 0.25 vs 27 % with COCO weights – a regression on this clip. Cause not verified; candidates: broadcast-only, 576×576-stretched training data vs the aerial + pitch-level clip, letterbox at runtime (see `datasets/README.md` limitations).

### Hybrid ball fallback (variant A, measured 2026-12-14 on PC CPU)
Diagnosis first (raw/diag_ball_2026-12-14.txt): lowering conf (0.25→0.05: ball in 0.9%→7.0% of sampled clip frames) and imgsz 1280 (0.0% at conf 0.25) do **not** fix the ball – it is a training-domain gap, not a threshold/resolution issue. Test-split mAP50-95 0.472 ≈ valid 0.459 (no overfitting).
`YoloDetector` (`app/detect.py`) therefore runs the COCO model (`yolo11n`, engine `yolo11n_fp16_640` preferred) **only as a ball fallback**: if `football.pt` finds no ball in a frame, the best `sports ball` detection of the COCO model is used; all other COCO classes are ignored. Disable with `ball_fallback=False` / `bench.e2e --no-ball-fallback` for A/B measurement.

| Config (PC CPU, sampled every 10th frame, 115 frames, conf 0.25) | ball in frames | detect ms/frame |
|---|---:|---:|
| `football.pt` only | 0.9 % | 75 |
| Hybrid + COCO ball fallback | **31.3 %** | 131 |

Full-pipeline PC run (`bench/e2e.py`, stride 2, 575 frames, encoder pipe, sequential): football only – ball 0.2 %, detect 92.6 ms/frame, 9.13 fps_e2e; hybrid – ball **28.3 %**, detect 187.1 ms/frame (+94.5 ms for the second model on PC CPU), 4.78 fps_e2e (raw/e2e_pc_*.json). First football-only attempt (encode 306 ms/frame, total 273 s) overlapped a server restart and was discarded/rerun clean (62.95 s).
On-device A/B (2026-12-14, sequential, 15 W, both TRT FP16, RUNBOOK step 3c): football only – **26.87 fps**, detect 20.13 ms/frame, ball 0.2 %; hybrid – **16.04 fps**, detect 42.25 ms/frame (**+22.1 ms** for the second engine), ball **27.1 %**, track 13.7 ms/frame (`raw/e2e_football_fp16_only.json`, `raw/e2e_football_fp16_hybrid.json`). The second engine runs on ~99.8 % of frames (whenever the football model misses the ball), so the hybrid trades ~40 % e2e fps for ball visibility on this clip.

MAXN (`bench/final_device_session.sh`, 2026-12-14): same hybrid config in MAXN_SUPER – **30.66 fps e2e**, detect 20.35 ms/frame (≈ 15 W football-only level), ball 27.1 %, track 7.0 ms/frame. Mean VDD_IN over the tegrastats log (96 samples @500 ms) = **12.45 W** → **2.46 fps/W**. Mode was switched back to 15 W afterwards (verified `nvpmodel -q`). A clean 15 W hybrid run with tegrastats followed on 2026-12-16 (see open list): 16.32 fps at 6.67 W run-window mean = 2.45 fps/W ≈ MAXN efficiency (`raw/e2e_football_n2_fp16_hybrid_15w_2026-12-16.json`, `raw/tegra_hybrid_fp16_15w_2026-12-16.log`). MAXN rerun 2026-12-22 with the current engines (`football_fp16_640.engine` on the board carries the fb_n2 weights, sha256 `89f37f5f…`): **34.7 fps e2e**, detect 18.46 ms/frame, ball 27.2 %, mode reverted to 15 W (verified). Power: tegrastats appended to the old log, so the run-window mean is computed from the 2026-12-22 segment only (78 samples @500 ms, 01:05:13–01:05:52): **11.11 W → 3.12 fps/W** (`raw/e2e_football_fp16_hybrid_maxn.json`, `raw/tegra_football_fp16_hybrid_maxn.log`, evidence `results/evidence/e2e_football_fp16_hybrid_maxn.json`).

### Restart/crash test (2026-12-14, on device, raw/killtest_2026-12-14.log)
- Container recreated with healthcheck: `healthy` within ~20 s.
- `docker kill` (exit 137) does **not** restart under `restart: unless-stopped` – an explicit operator stop is respected by design; service restored manually with `docker compose up -d`.
- Crash simulation instead: SIGTERM to PID 1 from inside the container (uvicorn handler) – main process exits unexpectedly, daemon restarts the container automatically (RestartCount=1), `healthy` again within ~10–20 s. SIGKILL from inside the namespace is ignored by the kernel (namespace-init protection) – verified twice (`kill -9 1`, python `os.kill(1, SIGKILL)` had no effect).

### Ball-focused retrain `fb_n2` (2026-12-14, local PC CPU)
Alternative/complement to the hybrid fallback: continue training from run-1 `football.pt` for 30 epochs, lr0 0.002, on a ball-oversampled train copy (`datasets/football_aug/`: 298 → 812 images, ball annotations 258 → 774; valid/test unchanged), 4331 s; training curves: `results/train_fb_n2_curves.png`. Diagnostics before retraining: conf sweep (valid ball AP 0.100 @conf 0.001 → 0.098 @0.25; val P/R are best-F1 points) and imgsz 960 (ball R 0.335 valid / 0.208 test) do not fix the ball.

Valid (49 images): P 0.867, R 0.739, mAP50 0.785, mAP50-95 0.483 (run 1: 0.775 / 0.459).

| Class | P | R | mAP50-95 | (run 1 R) |
|---|---:|---:|---:|---:|
| ball | 0.771 | 0.375 | 0.125 | 0.323 |
| goalkeeper | 0.936 | 0.744 | 0.576 | 0.795 |
| player | 0.946 | 0.976 | 0.689 | 0.964 |
| referee | 0.815 | 0.868 | 0.545 | 0.820 |

Test (25 images, `best.pt`): mAP50 0.813, mAP50-95 0.520, P 0.919, R 0.771 (run 1: 0.767 / 0.472, ball R 0.217). Ball test: P 0.874, R 0.292, mAP50-95 0.135.
Clip through the local pipeline (1150 frames): ball in 27.8 % of frames at conf 0.25, 40.0 % at conf 0.1 – **but these runs already used the hybrid ball fallback** (model field `best.pt + ball: yolo11n.pt`), so they do not isolate `fb_n2`. Isolated on Jetson (TRT FP16, `--no-ball-fallback`, `raw/e2e_football_n2_fp16_only.json`): 26.78 fps, detect 19.7 ms/frame, **ball 0.6 %** (run 1 alone: 0.2 %). The retrain improves dataset-domain ball metrics (above) but not clip-domain ball visibility; the ~27 % ball frames on this clip come from the COCO fallback. Clip false-positive ball detections not counted.
Jetson verification (2026-12-14): engines rebuilt on device from `fb_n2` weights (FP32 203 s, FP16 448 s, INT8 671 s; sha256 `e93359e5…`, `89f37f5f…`, `1b119596…`, full list `raw/engine_hashes_jetson2.txt`). Accuracy on valid: PyTorch mAP50-95 0.4834; FP32 −0.51 pp, **FP16 −0.47 pp**, INT8 −1.74 pp (ball Δ FP16 −0.61 pp; `raw/accuracy_football2.json`). A parallel session simultaneously built same-weight engines as `football_n2_*` — duplicate work, timings overlapped.
E2E on Jetson ran **with the hybrid ball fallback active** (app default, `--no-ball-fallback` not passed): FP16 16.74 fps, detect 41.1 ms/frame, ball 27.2 %; INT8 18.29 fps, detect 36.6 ms/frame, ball 27.0 % (`raw/e2e_football2_*.json`). Measured while the parallel engine build contended for GPU/CPU – treat fps as a lower bound. Clean no-fallback e2e for `fb_n2` alone (parallel branch, identical weights sha256 `74fd53…`): 26.78 fps, detect 19.7 ms/frame, ball 0.6 % – see the retrain paragraph above.

Second clip (domain check, 2026-12-15): `data/clip2.mp4` – Stade de France wide shot, France–Germany 2018 (Wikimedia Commons, CC BY-SA 4.0, `data/CLIP2_SOURCE.md`; not committed, `data/` ignored), ~17 s, 1920x1080 H.264. Isolated local PyTorch (`football.pt`, `--no-ball-fallback`, conf 0.25): ball in 17.7 % of 508 frames vs 0.3 % on the protocol clip – domain sensitivity of the ball class confirmed locally (no ground truth on clip2, false positives not excluded). Jetson FP16-only e2e on clip2 (board on the home LAN, `--no-ball-fallback`): 17.2 fps e2e (1080p clip – decode/encode heavier than the protocol clip, fps not comparable), detect 22.9 ms/frame, **ball 16.7 %** (`raw/e2e_football_n2_fp16_clip2.json`) – device confirms the local result; protocol clip unchanged for fps comparability.

Track-stage profile + camera micro-optimisation (Jetson, FP16-only protocol clip, sub-timers `trk_*` retained in `app/pipeline.py`): ByteTrack update itself is only 0.53 ms/frame – CameraMotion dominated the track bucket at 9.53 ms/frame (24.5 % of frame time; tracker+items+accumulator ≈ 2.5 ms). `cv2.setNumThreads(2)` in `CameraMotion` (small 320px frames – thread-pool overhead): camera 9.53 → 7.32 ms/frame, e2e 25.67 → 27.42 fps (+6.8 %), detect unchanged (20.6 ms), **no accuracy change – kept**. Threads=1 measured no gain (9.55 ms). PyrLK winSize 21→15 (maxLevel 3, on top of threads=2): camera 6.02 ms/frame, 28.37 fps measured, but the local drift check shows −6.4 % accumulated pan compensation on the montage clip (mean |Δshift| 0.24 px/frame) – **rejected** (stats accuracy over ~+3.5 % fps). Downscaled (192px), frame-skipped and replenish-only camera variants drifted more (local final-offset comparison) and were not adopted. Raw: `raw/e2e_profile_*.json`.

Clean no-fallback e2e (parallel session, 2026-12-14): `football_n2_fp16_640.engine` alone (`--no-ball-fallback`): **26.78 fps**, detect 19.7 ms/frame, **ball 0.6 %** (`raw/e2e_football_n2_fp16_only.json`). The earlier local 27.8 % was measured **with** fallback (see above); isolated PyTorch locally also misses the clip ball (0.3 % at conf 0.25), so this is a model/domain gap, not a static-engine effect. Clean re-check on device in a quiet window (2026-12-14, `--no-ball-fallback`, `raw/e2e_check_*_only.json`): FP16 27.05 fps, detect 19.5 ms/frame, ball 0.6 %; INT8 30.45 fps, detect 16.7 ms/frame, ball 0.2 %. Verdict: fb_n2 does not replace the hybrid fallback on device; the better roles model (valid TRT FP16 mAP50-95 0.479 vs run-1 0.460) still needs the COCO ball fallback on this clip (measured hybrid: 16.74 fps, ball 27.2 %).

## Measured (previously open items, closed 2026-12-20 to 2026-12-22)

All three items that used to be listed here as not yet measured are now measured; the bullet text below is kept as the record. The one remaining known limitation is not a missing measurement: the ball regression on the protocol clip is a documented domain gap (see the ball recall bullet), so the hybrid ball fallback remains required on device.

- fps per watt: 15 W hybrid clean run (2026-12-16, quiet window): 16.32 fps at 6.67 W run-window mean (last 141 tegrastats samples 01:21:06–01:22:17; log also contains preceding idle from a first aborted attempt) = **2.45 fps/W**; MAXN rerun 2026-12-22 with the current engines gave 34.7 fps at 11.11 W run-segment mean = **3.12 fps/W** (`raw/e2e_football_n2_fp16_hybrid_15w_2026-12-16.json`, `raw/tegra_hybrid_fp16_15w_2026-12-16.log`, `raw/e2e_football_fp16_hybrid_maxn.json`).
- Ball recall on real clips: hybrid fallback measured – PC sampled 31.3 %, Jetson e2e 27.1 % at +22.1 ms detect/frame. Retrain `fb_n2` measured local: valid ball R 0.375 (target ≥ 0.5 not met), clip ball 27.8 % @conf 0.25 was measured **with** fallback active (local pipeline model field `best.pt + ball: yolo11n.pt`); Jetson `fb_n2` accuracy + hybrid e2e measured; isolated no-fallback TRT e2e ball is 0.6 % (26.78 fps), so the hybrid fallback remains required on device. Isolated PyTorch locally also misses the clip ball (0.3 %), ruling out a TRT-static-engine cause.
- Test-split mAP measured: run 1 mAP50-95 0.472, `fb_n2` 0.520 (local val). Clip ball false-positive rate measured 2026-12-20 (PC PyTorch hybrid, `bench/ball_audit.py`, every 10th frame of the protocol clip, conf 0.25): 36 ball detections in 115 sampled frames (31.3 %), visual audit (expanded crops + annotated full frames; FP = box does not contain the ball): **32 TP / 4 FP → precision 88.9 %**, FP detections 11.1 % of ball detections / 3.5 % of sampled frames; FP frames 30 (conf 0.266), 740 (0.369), 960 (0.723), 970 (0.356) — in 960/970 the real ball is airborne near the goal while the box sits on the pitch line. Evidence: `results/evidence/ball_audit_hybrid.json` (crops/manifest in ignored `raw/ball_audit_hybrid/`). Single-reviewer audit without ground-truth boxes. On-device TRT counterpart measured 2026-12-21 (`bench/ball_audit.py` in the fb container, `football_n2_fp16_640.engine` + `yolo11n_fp16_640.engine` fallback, same sampling/conf): 34 detections in 115 sampled frames (29.6 %), 31 TP / 3 FP, precision 91.2 % (FP frames 740, 960, 970 — the same sideline boxes as PC; evidence `results/evidence/ball_audit_trt.json`). TRT and PC agree closely.
