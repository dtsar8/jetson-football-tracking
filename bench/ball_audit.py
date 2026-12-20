"""Ball false-positive audit on a clip (no ground truth available).

Runs the detector (hybrid by default) on sampled frames, saves every ball
detection as an expanded crop plus an annotated full-frame thumbnail, and
writes a JSON manifest. A human/vision reviewer then labels each crop as
TP/FP; precision = TP / (TP + FP) over ball detections.

Usage:
    PYTHONPATH=.vendor python3 -m bench.ball_audit data/clip.mp4 \
        --stride 10 --conf 0.25 --out-dir raw/ball_audit_hybrid
"""
import argparse
import json
import time
from pathlib import Path

import cv2


def expand_box(x1, y1, x2, y2, w, h, pad_frac=2.0, min_pad=40):
    bw, bh = max(1.0, x2 - x1), max(1.0, y2 - y1)
    padx = max(min_pad, pad_frac * bw)
    pady = max(min_pad, pad_frac * bh)
    return (max(0, int(x1 - padx)), max(0, int(y1 - pady)),
            min(w, int(x2 + padx)), min(h, int(y2 + pady)))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("video")
    ap.add_argument("--stride", type=int, default=10)
    ap.add_argument("--conf", type=float, default=0.25)
    ap.add_argument("--imgsz", type=int, default=640)
    ap.add_argument("--weights", default=None)
    ap.add_argument("--ball-weights", default=None)
    ap.add_argument("--no-ball-fallback", action="store_true")
    ap.add_argument("--out-dir", required=True)
    a = ap.parse_args()

    from app.detect import YoloDetector

    out = Path(a.out_dir)
    crops = out / "crops"
    frames_dir = out / "frames"
    crops.mkdir(parents=True, exist_ok=True)
    frames_dir.mkdir(parents=True, exist_ok=True)

    det = YoloDetector(confidence=a.conf, imgsz=a.imgsz, weights=a.weights,
                       ball_weights=a.ball_weights,
                       ball_fallback=not a.no_ball_fallback)
    cap = cv2.VideoCapture(a.video)
    if not cap.isOpened():
        raise SystemExit(f"cannot open video: {a.video}")
    fps = cap.get(cv2.CAP_PROP_FPS) or 25.0

    records = []
    sampled = 0
    t0 = time.perf_counter()
    idx = 0
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        if idx % a.stride == 0:
            sampled += 1
            dets = det.detect(frame, idx)
            labels = dets.data.get("label") if len(dets) else None
            if labels is not None:
                for i, label in enumerate(map(str, labels)):
                    if label != "мяч":
                        continue
                    x1, y1, x2, y2 = [float(v) for v in dets.xyxy[i]]
                    conf = float(dets.confidence[i])
                    h, w = frame.shape[:2]
                    cx1, cy1, cx2, cy2 = expand_box(x1, y1, x2, y2, w, h)
                    crop_name = f"f{idx:05d}.png"
                    cv2.imwrite(str(crops / crop_name), frame[cy1:cy2, cx1:cx2])
                    ann = frame.copy()
                    cv2.rectangle(ann, (int(x1), int(y1)), (int(x2), int(y2)),
                                  (0, 0, 255), 3)
                    cv2.rectangle(ann, (cx1, cy1), (cx2, cy2), (255, 255, 0), 2)
                    small = cv2.resize(ann, (640, int(640 * h / w)))
                    cv2.imwrite(str(frames_dir / crop_name), small)
                    records.append({
                        "frame_idx": idx,
                        "timestamp_s": round(idx / fps, 2),
                        "conf": round(conf, 3),
                        "xyxy": [round(x1, 1), round(y1, 1), round(x2, 1), round(y2, 1)],
                        "crop": f"crops/{crop_name}",
                        "frame_thumb": f"frames/{crop_name}",
                        "audit": None,  # reviewer: "TP" | "FP" | "unsure"
                    })
        idx += 1
    cap.release()

    manifest = {
        "video": a.video,
        "model": det.name,
        "conf": a.conf,
        "imgsz": a.imgsz,
        "stride": a.stride,
        "frames_total": idx,
        "frames_sampled": sampled,
        "ball_detections": len(records),
        "ball_frame_ratio_sampled": round(len(records) / sampled, 4) if sampled else None,
        "detect_seconds": round(time.perf_counter() - t0, 1),
        "records": records,
    }
    (out / "manifest.json").write_text(json.dumps(manifest, indent=2, ensure_ascii=False))
    print(json.dumps({k: manifest[k] for k in
                      ("model", "frames_total", "frames_sampled", "ball_detections",
                       "ball_frame_ratio_sampled", "detect_seconds")},
                     ensure_ascii=False, indent=2))
    print(f"-> {out / 'manifest.json'}; audit crops in {crops}")


if __name__ == "__main__":
    main()
