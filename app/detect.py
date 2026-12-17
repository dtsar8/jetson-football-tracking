from pathlib import Path

import numpy as np

from app.classify import classify_name
from app.config import MODELS_DIR

_MODELS: dict[str, object] = {}


def resolve_weights(models_dir=None) -> tuple[str, str]:
    """Order: TensorRT engine (only on the board it was built on) -> own weights -> COCO."""
    folder = MODELS_DIR if models_dir is None else models_dir
    for name in ("football.engine", "football.pt"):
        custom = folder / name
        if custom.is_file():
            return str(custom), custom.name
    coco = folder / "yolo11n.pt"  # offline board: weights are pre-placed in models/
    weights = str(coco) if coco.is_file() else "yolo11n.pt"
    return weights, "yolo11n.pt (COCO: person и sports ball)"


def resolve_ball_fallback(models_dir=None, main_weights: str | None = None, imgsz: int = 640):
    """Fallback model for the ball only (variant A, 2026-12-14).

    If the main model is COCO (yolo11n), it already detects sports ball,
    so a second model isn't needed. For the football model, the ball is
    barely found on aerial clips (see results/RESULTS.md), so COCO is
    added as a fallback. Order: COCO engine for the current imgsz ->
    local yolo11n.pt (any imgsz).
    """
    folder = MODELS_DIR if models_dir is None else models_dir
    main_name = Path(main_weights).name if main_weights else ""
    if "yolo11n" in main_name:
        return None
    engines = folder / "engines"
    for name in (f"yolo11n_fp16_{imgsz}.engine", f"yolo11n_fp32_{imgsz}.engine"):
        candidate = engines / name
        if candidate.is_file():
            return str(candidate)
    coco = folder / "yolo11n.pt"
    return str(coco) if coco.is_file() else None


def best_ball_from(xyxy, conf, cls, names):
    """Best (by confidence) ball among the detector's arrays; None if there's no ball."""
    best = None
    for i, class_id in enumerate(cls):
        raw = names[int(class_id)] if isinstance(names, dict) else names[int(class_id)]
        parsed = classify_name(str(raw))
        if parsed is None or parsed[0] != "мяч":
            continue
        row = (float(conf[i]), xyxy[i], parsed[0], parsed[1])
        if best is None or row[0] > best[0]:
            best = row
    return best


def load_yolo(weights: str):
    cached = _MODELS.get(weights)
    if cached is not None:
        return cached
    from ultralytics import YOLO

    model = YOLO(weights)
    _MODELS[weights] = model
    return model


def empty_detections():
    import supervision as sv

    det = sv.Detections(
        xyxy=np.zeros((0, 4), dtype=float),
        confidence=np.zeros((0,), dtype=float),
        class_id=np.zeros((0,), dtype=int),
    )
    det.data["label"] = np.zeros((0,), dtype=object)
    det.data["role"] = np.zeros((0,), dtype=object)
    return det


class YoloDetector:
    def __init__(
        self,
        confidence: float,
        imgsz: int,
        weights: str | None = None,
        ball_weights: str | None = None,
        ball_fallback: bool = True,
    ) -> None:
        if weights:
            title = Path(weights).name
        else:
            weights, title = resolve_weights()
        self.model = load_yolo(weights)
        self.confidence = confidence
        self.imgsz = imgsz
        self.name = title
        # Hybrid (variant A): the COCO model is only a fallback ball detector.
        # A failure to load the fallback model must not break main detection.
        self.ball_model = None
        if ball_fallback:
            resolved = ball_weights or resolve_ball_fallback(main_weights=weights, imgsz=imgsz)
            if resolved:
                try:
                    self.ball_model = load_yolo(resolved)
                    self.name = f"{title} + ball: {Path(resolved).name}"
                except Exception:
                    self.ball_model = None
        try:
            import torch

            self.device = "cuda" if torch.cuda.is_available() else "cpu"
        except Exception:
            self.device = "cpu"

    def detect(self, frame, frame_idx: int = 0):
        result = self.model.predict(
            frame,
            conf=self.confidence,
            iou=0.5,
            imgsz=self.imgsz,
            device=self.device,
            verbose=False,
        )[0]
        boxes = result.boxes
        if boxes is None or len(boxes) == 0:
            xyxy = np.zeros((0, 4), dtype=float)
            conf = np.zeros((0,), dtype=float)
            cls = np.zeros((0,), dtype=int)
        else:
            xyxy = boxes.xyxy.cpu().numpy()
            conf = boxes.conf.cpu().numpy()
            cls = boxes.cls.cpu().numpy().astype(int)
        names = self.model.names
        keep_xyxy = []
        keep_conf = []
        keep_cls = []
        keep_label = []
        keep_role = []
        for i, class_id in enumerate(cls):
            raw = names[int(class_id)] if isinstance(names, dict) else names[int(class_id)]
            parsed = classify_name(str(raw))
            if parsed is None:
                continue
            label, role = parsed
            if label == "мяч":
                continue
            keep_xyxy.append(xyxy[i])
            keep_conf.append(float(conf[i]))
            keep_cls.append(3 if role == "вратарь" else (0 if label == "игрок" else 2))
            keep_label.append(label)
            keep_role.append(role)
        best_ball = best_ball_from(xyxy, conf, cls, names)
        if best_ball is None and getattr(self, "ball_model", None) is not None:
            # Main model found no ball — take only the ball from the fallback (COCO).
            fb_result = self.ball_model.predict(
                frame,
                conf=self.confidence,
                iou=0.5,
                imgsz=self.imgsz,
                device=self.device,
                verbose=False,
            )[0]
            fb_boxes = fb_result.boxes
            if fb_boxes is not None and len(fb_boxes) > 0:
                best_ball = best_ball_from(
                    fb_boxes.xyxy.cpu().numpy(),
                    fb_boxes.conf.cpu().numpy(),
                    fb_boxes.cls.cpu().numpy().astype(int),
                    self.ball_model.names,
                )
        if best_ball is not None:
            keep_xyxy.append(best_ball[1])
            keep_conf.append(best_ball[0])
            keep_cls.append(1)
            keep_label.append(best_ball[2])
            keep_role.append(best_ball[3])
        if not keep_xyxy:
            return empty_detections()
        import supervision as sv

        det = sv.Detections(
            xyxy=np.asarray(keep_xyxy, dtype=float),
            confidence=np.asarray(keep_conf, dtype=float),
            class_id=np.asarray(keep_cls, dtype=int),
        )
        det.data["label"] = np.asarray(keep_label, dtype=object)
        det.data["role"] = np.asarray(keep_role, dtype=object)
        return det


def crop_stands(detections, frame_h: int, crop_top: float):
    if crop_top <= 0 or len(detections) == 0:
        return detections
    labels = detections.data.get("label")
    keep = []
    for i, box in enumerate(detections.xyxy):
        label = str(labels[i]) if labels is not None else ""
        cy = (float(box[1]) + float(box[3])) / 2.0
        if label != "мяч" and cy < crop_top * frame_h:
            continue
        keep.append(i)
    if len(keep) == len(detections):
        return detections
    if not keep:
        return empty_detections()
    return detections[keep]
