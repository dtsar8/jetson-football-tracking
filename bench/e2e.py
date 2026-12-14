"""End-to-end-Messung der FB-Pipeline (Decode + Detect + Track + Draw + Write).

python3 -m bench.e2e <video> [--stride 1] [--out raw/e2e_<tag>.json]
Misst: Frames, Gesamtzeit, FPS end-to-end, Anteil Detektor, Ball-Frames (wie oft Ball erkannt).
"""
import argparse
import json
import tempfile
import time
from pathlib import Path

from app.detect import YoloDetector
from app.pipeline import process_video


class TimedDetector:
    def __init__(self, inner):
        self.inner = inner
        self.name = getattr(inner, "name", "")
        self.calls = 0
        self.seconds = 0.0
        self.ball_frames = 0

    def detect(self, frame, frame_idx: int = 0):
        t0 = time.perf_counter()
        det = self.inner.detect(frame, frame_idx)
        self.seconds += time.perf_counter() - t0
        self.calls += 1
        labels = det.data.get("label") if len(det) else None
        if labels is not None and "мяч" in set(map(str, labels)):
            self.ball_frames += 1
        return det


ap = argparse.ArgumentParser()
ap.add_argument("video", nargs="?")
ap.add_argument("--demo", action="store_true", help="Skript-Detektor + Demo-Clip, ohne Modell (Selbsttest)")
ap.add_argument("--stride", type=int, default=1)
ap.add_argument("--conf", type=float, default=0.25)
ap.add_argument("--imgsz", type=int, default=640)
ap.add_argument("--out", default=None)
ap.add_argument("--weights", default=None, help="z. B. models/engines/yolo11n_fp16_640.engine (imgsz muss passen)")
ap.add_argument("--ball-weights", default=None, help="Override Ball-Fallback (COCO); Standard: Auto-Auflösung in app/detect.py")
ap.add_argument("--no-ball-fallback", action="store_true", help="Ball-Fallback (Hybrid) deaktivieren, z. B. für A/B-Messung")
ap.add_argument("--encoder", choices=["mjpg", "pipe"], default="mjpg", help="mjpg = alt (MJPG + 2. Transcoding), pipe = ein Durchgang x264")
a = ap.parse_args()

if a.demo:
    from app.demo import ScriptDetector, write_demo_video

    det = TimedDetector(ScriptDetector())
    demo_dir = Path(tempfile.mkdtemp())
    a.video = str(demo_dir / "demo.avi")
    write_demo_video(Path(a.video))
else:
    det = TimedDetector(YoloDetector(confidence=a.conf, imgsz=a.imgsz, weights=a.weights,
                                     ball_weights=a.ball_weights, ball_fallback=not a.no_ball_fallback))
    det.detect(__import__("numpy").zeros((a.imgsz, a.imgsz, 3), dtype="uint8"))  # Warm-up
det.calls = det.ball_frames = 0
det.seconds = 0.0
stages: dict = {}
with tempfile.TemporaryDirectory() as tmp:
    t0 = time.perf_counter()
    process_video(Path(a.video), Path(tmp), det, stride=a.stride, crop_top=0.0, meters_per_pixel=None, timings=stages, encoder=a.encoder)
    total = time.perf_counter() - t0
stages["post_transcode"] = max(0.0, total - sum(stages.values()))
res = {
    "model": det.name,
    "imgsz": a.imgsz,
    "encoder": a.encoder,
    "frames": det.calls,
    "total_s": round(total, 2),
    "fps_e2e": round(det.calls / total, 2) if total else None,
    "detect_ms_per_frame": round(1000 * det.seconds / det.calls, 2) if det.calls else None,
    "detect_share": round(det.seconds / total, 3) if total else None,
    "ball_frame_ratio": round(det.ball_frames / det.calls, 3) if det.calls else None,
    "stage_ms_per_frame": {k: round(1000 * v / det.calls, 2) for k, v in stages.items()} if det.calls else None,
    "stage_share": {k: round(v / total, 3) for k, v in stages.items()} if total else None,
    "note": "detect enthält crop_stands; post_transcode = ffmpeg nach der Schleife; total_s enthält auch das abschließende Transcoding (ffmpeg)",
}
print(json.dumps(res, ensure_ascii=False, indent=2))
if a.out:
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    Path(a.out).write_text(json.dumps(res, ensure_ascii=False, indent=2))
