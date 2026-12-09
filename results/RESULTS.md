# Results – Jetson Orin Nano 8 GB, 2026-12-08

Setup: JetPack 6 (L4T R36.4.4), TensorRT 10.3.0, torch 2.11 (CUDA), Ultralytics 8.4.201, power mode **15 W**, batch 1, imgsz 640.
Model: YOLO11n, COCO weights (classes `person`, `sports ball`) – no fine-tuning yet.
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

## Not yet measured (open)
- mAP on football data (player/ball/referee/goalkeeper) – needs the fine-tuned model.
- INT8 end-to-end fps, MAXN power mode, fps per watt per configuration.
