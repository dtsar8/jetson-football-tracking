# Changelog

## [0.2.0] – 2026-12-16

- Ball-focused retrain `fb_n2` (ball-oversampled continuation): better roles model on valid/test; isolated clip ball remains weak (domain gap) — hybrid COCO ball fallback remains required on device
- Jetson benchmarks: hybrid A/B (FP16/INT8), MAXN row (30.66 fps @ 12.45 W mean), 15 W fps/W clean run (2.45 fps/W), second-clip domain check
- Crash-restart test (healthcheck + SIGTERM-to-PID-1 auto-restart), TensorRT accuracy tables, `results/summary.csv` + chart
- Mentor review T3 accepted with documented deviations (no MLflow run, no yolo11s comparison, CPU training)

## [0.1.0] – 2026-12-14

- Pipeline profiling: single-pass encoder fix (2.0× e2e), TensorRT FP16 engine (2.9× e2e vs baseline, COCO weights)
- Fine-tuned football model v1 (60 epochs): per-class mAP on valid/test, ball recall weak on the protocol clip
- TensorRT accuracy FP32/FP16/INT8 on COCO val2017 and football valid (FP16 ≈ lossless, INT8 −1.2 pp)
- Dataset T2 documented (public dataset, CC BY 4.0, split 298/49/25)
