from pathlib import Path

import numpy as np

from app.classify import classify_name
from app.config import MODELS_DIR

_MODELS: dict[str, object] = {}


def resolve_weights(models_dir=None) -> tuple[str, str]:
    """Порядок: TensorRT-движок (только на той плате, где собран) -> свои веса -> COCO."""
    folder = MODELS_DIR if models_dir is None else models_dir
    for name in ("football.engine", "football.pt"):
        custom = folder / name
        if custom.is_file():
            return str(custom), custom.name
    coco = folder / "yolo11n.pt"  # офлайн-плата: веса кладём заранее в models/
    weights = str(coco) if coco.is_file() else "yolo11n.pt"
    return weights, "yolo11n.pt (COCO: person и sports ball)"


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
    def __init__(self, confidence: float, imgsz: int, weights: str | None = None) -> None:
        if weights:
            title = Path(weights).name
        else:
            weights, title = resolve_weights()
        self.model = load_yolo(weights)
        self.confidence = confidence
        self.imgsz = imgsz
        self.name = title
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
            return empty_detections()
        xyxy = boxes.xyxy.cpu().numpy()
        conf = boxes.conf.cpu().numpy()
        cls = boxes.cls.cpu().numpy().astype(int)
        names = self.model.names
        keep_xyxy = []
        keep_conf = []
        keep_cls = []
        keep_label = []
        keep_role = []
        best_ball = None
        for i, class_id in enumerate(cls):
            raw = names[int(class_id)] if isinstance(names, dict) else names[int(class_id)]
            parsed = classify_name(str(raw))
            if parsed is None:
                continue
            label, role = parsed
            row = (float(conf[i]), xyxy[i], label, role)
            if label == "мяч":
                if best_ball is None or row[0] > best_ball[0]:
                    best_ball = row
                continue
            keep_xyxy.append(xyxy[i])
            keep_conf.append(float(conf[i]))
            keep_cls.append(3 if role == "вратарь" else (0 if label == "игрок" else 2))
            keep_label.append(label)
            keep_role.append(role)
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
