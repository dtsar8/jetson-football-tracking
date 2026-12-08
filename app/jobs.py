import json
import threading
import traceback
import uuid
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from app.config import DATA_DIR
from app.demo import ScriptDetector, write_demo_video
from app.detect import YoloDetector
from app.pipeline import process_video

_LOCK = threading.Lock()
_JOBS: dict[str, dict] = {}
_EXEC = ThreadPoolExecutor(max_workers=1, thread_name_prefix="fb")


def _safe_id(job_id: str) -> bool:
    return len(job_id) == 8 and all(c in "0123456789abcdef" for c in job_id)


def _write_status(job: dict) -> None:
    job_dir = DATA_DIR / job["id"]
    job_dir.mkdir(parents=True, exist_ok=True)
    payload = {
        "id": job["id"],
        "state": job["state"],
        "progress": job["progress"],
        "frame": job["frame"],
        "total": job["total"],
        "message": job["message"],
        "error": job["error"],
        "video": job.get("video"),
        "mode": job.get("mode"),
    }
    (job_dir / "status.json").write_text(json.dumps(payload, ensure_ascii=False), encoding="utf-8")


def _remember(job: dict) -> None:
    with _LOCK:
        _JOBS[job["id"]] = job
        _write_status(job)


def create_job(mode: str) -> str:
    job = {
        "id": uuid.uuid4().hex[:8],
        "state": "queued",
        "progress": 0,
        "frame": 0,
        "total": 0,
        "message": "В очереди",
        "error": None,
        "video": None,
        "mode": mode,
    }
    _remember(job)
    return job["id"]


def fail_job(job_id: str, message: str) -> None:
    with _LOCK:
        job = _JOBS.get(job_id)
        if job is None:
            return
        job["state"] = "error"
        job["error"] = message
        job["message"] = "Ошибка"
        _write_status(job)


def get_job(job_id: str) -> dict | None:
    if not _safe_id(job_id):
        return None
    with _LOCK:
        if job_id in _JOBS:
            return dict(_JOBS[job_id])
    status_file = DATA_DIR / job_id / "status.json"
    if not status_file.is_file():
        return None
    job = json.loads(status_file.read_text(encoding="utf-8"))
    report_file = DATA_DIR / job_id / "report.json"
    if report_file.is_file():
        job["report"] = json.loads(report_file.read_text(encoding="utf-8"))
    return job


def report_for(job_id: str) -> dict | None:
    job = get_job(job_id)
    if not job:
        return None
    if "report" in job:
        return job["report"]
    path = DATA_DIR / job_id / "report.json"
    if path.is_file():
        return json.loads(path.read_text(encoding="utf-8"))
    return None


def result_name(job_id: str) -> str | None:
    job_dir = DATA_DIR / job_id
    for name in ("annotated.mp4", "annotated.avi"):
        if (job_dir / name).is_file():
            return name
    return None


def _progress(job_id: str, frame: int, total: int) -> None:
    with _LOCK:
        job = _JOBS[job_id]
        job["state"] = "running"
        job["frame"] = frame
        job["total"] = total
        job["progress"] = int(frame / total * 100) if total else 0
        job["message"] = f"Кадр {frame}" + (f" из {total}" if total else "")
        if frame % 30 == 0:
            _write_status(job)


def _run(job_id: str, work) -> None:
    try:
        with _LOCK:
            job = _JOBS[job_id]
            job["state"] = "running"
            job["message"] = "Открываю видео"
            _write_status(job)
        report = work(lambda frame, total: _progress(job_id, frame, total))
        (DATA_DIR / job_id / "report.json").write_text(
            json.dumps(report, ensure_ascii=False, indent=2),
            encoding="utf-8",
        )
        with _LOCK:
            job = _JOBS[job_id]
            job["state"] = "done"
            job["progress"] = 100
            job["message"] = "Готово"
            job["video"] = result_name(job_id)
            job["report"] = report
            _write_status(job)
    except Exception as exc:
        traceback.print_exc()
        fail_job(job_id, str(exc))


def start_video_job(
    job_id: str,
    input_path: Path,
    *,
    confidence: float,
    imgsz: int,
    stride: int,
    crop_top: float,
    frame_width_m: float | None,
) -> None:
    def work(progress):
        detector = YoloDetector(confidence=confidence, imgsz=imgsz)
        with _LOCK:
            _JOBS[job_id]["message"] = f"Детектор: {detector.name}"
            _write_status(_JOBS[job_id])
        return process_video(
            input_path,
            DATA_DIR / job_id,
            detector,
            stride=stride,
            crop_top=crop_top,
            meters_per_pixel=None,
            frame_width_m=frame_width_m,
            progress=progress,
        )

    _EXEC.submit(_run, job_id, work)


def submit_demo() -> str:
    job_id = create_job("demo")

    def work(progress):
        source = DATA_DIR / job_id / "input.avi"
        write_demo_video(source)
        return process_video(
            source,
            DATA_DIR / job_id,
            ScriptDetector(),
            stride=1,
            crop_top=0.0,
            meters_per_pixel=None,
            progress=progress,
        )

    _EXEC.submit(_run, job_id, work)
    return job_id
