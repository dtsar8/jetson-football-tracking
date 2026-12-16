import subprocess
from collections import deque
from pathlib import Path

import time

import cv2
import numpy as np

from app.camera import CameraMotion
from app.config import DISTANCE_GAP_S, MAX_PLAUSIBLE_KMH
from app.detect import crop_stands
from app.metrics import Det, MatchAccumulator, build_report

LIM_SPEED = ("Скорость считается по отрезкам в 1 с, движение камеры вычитается. Отрезки быстрее 40 км/ч "
             "считаются перескоком трека и не входят ни в путь, ни в скорость.")
LIM_SCALE = ("Больше 20% отрезков быстрее 40 км/ч: ширина кадра в метрах не подходит к этому видео "
             "(крупный план, зум или смена ракурса). Километры и скорости здесь ненадёжны.")

TRAIL = 24


def jersey_bgr(frame, xyxy):
    h, w = frame.shape[:2]
    x1, y1, x2, y2 = (int(round(float(v))) for v in xyxy)
    x1, y1 = max(0, x1), max(0, y1)
    x2, y2 = min(w, x2), min(h, y2)
    box_h = y2 - y1
    box_w = x2 - x1
    if box_h < 24 or box_w < 10:
        return None
    tx1 = x1 + int(box_w * 0.25)
    tx2 = x1 + int(box_w * 0.75)
    ty1 = y1 + int(box_h * 0.15)
    ty2 = y1 + int(box_h * 0.45)
    crop = frame[ty1:ty2, tx1:tx2]
    if crop.size == 0:
        return None
    med = np.median(crop.reshape(-1, 3), axis=0)
    return float(med[0]), float(med[1]), float(med[2])


# Цвета маркеров, как в разметке ролика: команды, вратарь, судья, мяч.
# BGR. Эллипс у ног и треугольник мяча не берут цвет футболки.
_MARK_TEAM_A = (0, 140, 255)
_MARK_TEAM_B = (255, 191, 0)
_MARK_GK = (0, 215, 255)
_MARK_REF = (147, 20, 255)
_MARK_BALL = (255, 255, 255)


def _color_bgr(state) -> tuple[int, int, int]:
    if state.label == "мяч" or state.role == "мяч":
        return _MARK_BALL
    if state.label == "судья" or state.role == "судья":
        return _MARK_REF
    if state.role == "вратарь":
        return _MARK_GK
    if state.team == "команда A":
        return _MARK_TEAM_A
    if state.team == "команда B":
        return _MARK_TEAM_B
    return (80, 220, 180)


def _tag(state) -> str:
    if state.role == "вратарь":
        return "GK"
    if state.label == "судья" or state.role == "судья":
        return "REF"
    return ""


def _put_label(frame, text: str, x: int, y: int, color: tuple[int, int, int]) -> None:
    font = cv2.FONT_HERSHEY_SIMPLEX
    scale = 0.55
    (tw, th), base = cv2.getTextSize(text, font, scale, 1)
    y = max(th + 6, y)
    x = max(0, x)
    cv2.rectangle(frame, (x, y - th - 6), (x + tw + 8, y + base), color, -1)
    cv2.putText(frame, text, (x + 4, y - 2), font, scale, (0, 0, 0), 1, cv2.LINE_AA)


def _draw_ellipse(frame, x1: int, y1: int, x2: int, y2: int, color: tuple[int, int, int]) -> None:
    width = max(12, x2 - x1)
    center = ((x1 + x2) // 2, y2)
    axes = (width, max(4, int(0.35 * width)))
    cv2.ellipse(frame, center, axes, 0, -45, 235, (0, 0, 0), 5, cv2.LINE_AA)
    cv2.ellipse(frame, center, axes, 0, -45, 235, color, 3, cv2.LINE_AA)


def _draw_ball(frame, x1: int, y1: int, x2: int, y2: int) -> None:
    tip_x = (x1 + x2) // 2
    tip_y = y1
    base, height = 18, 16
    vertices = np.array(
        [
            [tip_x - base // 2, tip_y - height],
            [tip_x + base // 2, tip_y - height],
            [tip_x, tip_y],
        ],
        np.int32,
    )
    cv2.fillPoly(frame, [vertices], _MARK_BALL)
    cv2.polylines(frame, [vertices], True, (0, 0, 0), 2, cv2.LINE_AA)


def _draw(frame, items: list[Det], states: dict, trails: dict):
    for det in items:
        state = states.get(det.track_id)
        if state is None:
            continue
        color = _color_bgr(state)
        x1, y1, x2, y2 = (int(round(float(v))) for v in det.xyxy)
        if state.label == "мяч":
            _draw_ball(frame, x1, y1, x2, y2)
            continue
        trail = trails.get(det.track_id)
        if trail and len(trail) > 1:
            pts = np.asarray(trail, dtype=np.int32).reshape(-1, 1, 2)
            cv2.polylines(frame, [pts], False, color, 2, cv2.LINE_AA)
        _draw_ellipse(frame, x1, y1, x2, y2, color)
        tag = _tag(state)
        _put_label(frame, f"#{det.track_id}" + (f" {tag}" if tag else ""), x1, y1 - 4, color)


def _open_writer(path: Path, fps: float, size: tuple[int, int]):
    writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"MJPG"), fps, size)
    if not writer.isOpened():
        raise RuntimeError("Не удалось открыть запись результата")
    return writer


class PipeWriter:
    """Ein Durchgang: Rohframes per stdin an ffmpeg/libx264 (läuft parallel zur Schleife).
    Orin Nano hat keinen NVENC – daher CPU-x264, aber ohne MJPG-Zwischenschritt und ohne zweites Transcoding."""

    def __init__(self, path: Path, fps: float, size: tuple[int, int], preset: str = "veryfast") -> None:
        w, h = size
        cmd = [
            "ffmpeg", "-y", "-loglevel", "error",
            "-f", "rawvideo", "-pix_fmt", "bgr24", "-s", f"{w}x{h}", "-r", f"{fps:.3f}", "-i", "-",
            "-c:v", "libx264", "-preset", preset, "-pix_fmt", "yuv420p", "-movflags", "+faststart",
            str(path),
        ]
        self.proc = subprocess.Popen(cmd, stdin=subprocess.PIPE)

    def write(self, frame) -> None:
        self.proc.stdin.write(frame.tobytes())

    def release(self) -> None:
        if self.proc.stdin and not self.proc.stdin.closed:
            self.proc.stdin.close()
        if self.proc.wait() != 0:
            raise RuntimeError("ffmpeg-Pipe fehlgeschlagen")


def transcode(src: Path, dst: Path) -> None:
    cmd = [
        "ffmpeg",
        "-y",
        "-i",
        str(src),
        "-c:v",
        "libx264",
        "-pix_fmt",
        "yuv420p",
        "-movflags",
        "+faststart",
        str(dst),
    ]
    subprocess.run(cmd, check=True, capture_output=True)


def process_video(
    input_path: Path,
    work_dir: Path,
    detector,
    *,
    stride: int,
    crop_top: float,
    meters_per_pixel: float | None,
    frame_width_m: float | None = None,
    progress=None,
    timings: dict | None = None,
    encoder: str = "mjpg",
) -> dict:
    """timings: optionaler dict, wird mit Sekunden je Stufe gefüllt (Benchmark T1b)."""
    tm = timings if timings is not None else {}
    for k in ("decode", "detect", "track", "draw", "encode"):
        tm.setdefault(k, 0.0)
    clock = time.perf_counter
    cap = cv2.VideoCapture(str(input_path))
    if not cap.isOpened():
        raise RuntimeError("Видео не открывается")
    fps = float(cap.get(cv2.CAP_PROP_FPS) or 0)
    if fps < 1 or fps > 240:
        fps = 25.0
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    if frame_width_m and frame_width_m > 0 and width > 0:
        meters_per_pixel = frame_width_m / width
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
    stride = max(1, int(stride))
    out_fps = max(1.0, fps / stride)
    if encoder == "pipe":
        raw_path = work_dir / "annotated.mp4"
        writer = PipeWriter(raw_path, out_fps, (width, height))
    else:
        raw_path = work_dir / "annotated.avi"
        writer = _open_writer(raw_path, out_fps, (width, height))

    from trackers import ByteTrackTracker

    tracker = ByteTrackTracker(
        frame_rate=float(out_fps),
        lost_track_buffer=30,
        track_activation_threshold=0.25,
        minimum_consecutive_frames=1,
        high_conf_det_threshold=0.25,
    )
    max_step = MAX_PLAUSIBLE_KMH / 3.6 / meters_per_pixel if meters_per_pixel else None
    acc = MatchAccumulator(max_step_px_s=max_step)
    camera = CameraMotion()
    trails: dict[int, deque] = {}
    frame_idx = 0
    processed = 0
    try:
        while True:
            c0 = clock()
            ok, frame = cap.read()
            tm["decode"] += clock() - c0
            if not ok:
                break
            if frame_idx % stride == 0:
                c0 = clock()
                detections = detector.detect(frame, frame_idx)
                detections = crop_stands(detections, height, crop_top)
                c1 = clock()
                tm["detect"] += c1 - c0
                _t0 = clock()
                tracked = tracker.update(detections)
                _t1 = clock()
                tm["trk_tracker"] = tm.get("trk_tracker", 0.0) + (_t1 - _t0)
                items = _items_from_tracked(tracked, frame)
                _t2 = clock()
                tm["trk_items"] = tm.get("trk_items", 0.0) + (_t2 - _t1)
                t = frame_idx / fps
                cam = camera.update(frame, [d.xyxy for d in items])
                _t3 = clock()
                tm["trk_camera"] = tm.get("trk_camera", 0.0) + (_t3 - _t2)
                acc.update(items, t, width, height, cam_offset=cam)
                for det in items:
                    fx = int(round((float(det.xyxy[0]) + float(det.xyxy[2])) / 2))
                    fy = int(round(float(det.xyxy[3])))
                    trails.setdefault(det.track_id, deque(maxlen=TRAIL)).append((fx, fy))
                c2 = clock()
                tm["trk_acc"] = tm.get("trk_acc", 0.0) + (c2 - _t3)
                tm["track"] += c2 - c1
                _draw(frame, items, acc.states, trails)
                c3 = clock()
                tm["draw"] += c3 - c2
                writer.write(frame)
                tm["encode"] += clock() - c3
                processed += 1
            frame_idx += 1
            if progress and (frame_idx % 10 == 0 or frame_idx == total):
                progress(frame_idx, total)
    finally:
        cap.release()
        c0 = clock()
        writer.release()
        tm["encode"] += clock() - c0

    if processed == 0:
        raise RuntimeError("В видео нет кадров")

    mp4_path = work_dir / "annotated.mp4"
    limitations = [
        "Касание считается один раз, когда мяч два кадра подряд у игрока. Пока он его ведёт и не теряет, это всё то же касание.",
        "Километры - путь точки ног по плоскости кадра. Ширина кадра в метрах задаётся вручную, это не GPS и не разметка поля.",
        "Зоны - левая, средняя и правая треть кадра, не атака и защита. Камера их не различает.",
        "Передача - мяч устойчиво перешёл к другому игроку. Короткий промах детектора отсекается двумя кадрами.",
        "Активность - доля внутри этого клипа: 70% дистанция, 30% время у мяча. Это не рейтинг матча.",
        f"Разрыв дорожки длиннее {DISTANCE_GAP_S:.2f} с в дистанцию не входит.",
    ]
    if frame_width_m:
        limitations.insert(2, f"Для этого прогона ширина кадра принята за {frame_width_m:g} м.")
    else:
        limitations.insert(2, "Ширина кадра в метрах не задана, километры не посчитаны.")
    if "COCO" in getattr(detector, "name", ""):
        limitations.insert(
            0,
            "Сейчас детектор COCO. Он путает болельщиков с игроками и почти не видит мяч. Своя модель: файл models/football.pt.",
        )
    limitations.append(LIM_SPEED)
    steps = acc.accepted_steps + acc.rejected_steps
    if meters_per_pixel and steps and acc.rejected_steps / steps > 0.2:
        limitations.insert(0, LIM_SCALE)
    try:
        if encoder != "pipe":
            transcode(raw_path, mp4_path)
            raw_path.unlink(missing_ok=True)
    except Exception:
        limitations.append("Не удалось перекодировать в H.264, оставлен исходный файл записи.")
        mp4_path = raw_path

    frame_dt = stride / fps
    video = {
        "fps": round(fps, 3),
        "width": width,
        "height": height,
        "frames_read": frame_idx,
        "frames_processed": processed,
        "stride": stride,
        "duration_s": round(frame_idx / fps, 2),
    }
    return build_report(
        acc,
        video=video,
        frame_dt=frame_dt,
        meters_per_pixel=meters_per_pixel,
        detector_name=getattr(detector, "name", "детектор"),
        limitations=limitations,
        frame_width_m=frame_width_m,
    )


_CLASS_FALLBACK = {
    0: ("игрок", "полевой"),
    1: ("мяч", "мяч"),
    2: ("судья", "судья"),
    3: ("игрок", "вратарь"),
}


def _items_from_tracked(tracked, frame) -> list[Det]:
    if tracked is None or len(tracked) == 0 or tracked.tracker_id is None:
        return []
    labels = tracked.data.get("label") if tracked.data else None
    roles = tracked.data.get("role") if tracked.data else None
    items: list[Det] = []
    for i, track_id in enumerate(tracked.tracker_id):
        if track_id is None or int(track_id) < 0:
            continue
        class_id = int(tracked.class_id[i]) if tracked.class_id is not None else 0
        fallback = _CLASS_FALLBACK.get(class_id, ("игрок", "полевой"))
        label = str(labels[i]) if labels is not None else fallback[0]
        role = str(roles[i]) if roles is not None else fallback[1]
        xyxy = tuple(float(v) for v in tracked.xyxy[i])
        jersey = jersey_bgr(frame, xyxy) if label == "игрок" else None
        items.append(
            Det(
                track_id=int(track_id),
                xyxy=xyxy,
                label=label,
                role=role,
                jersey_bgr=jersey,
            )
        )
    return items
