import base64
import hashlib
import hmac
import os
import secrets
from pathlib import Path

from fastapi import FastAPI, File, Form, HTTPException, Request, UploadFile
from fastapi.responses import FileResponse, HTMLResponse, RedirectResponse, Response
from fastapi.staticfiles import StaticFiles
from fastapi.templating import Jinja2Templates

from app.config import ALLOWED_SUFFIXES, DATA_DIR, MAX_UPLOAD_BYTES
from app.i18n import LANGS, normalize_lang, text, tr
from app.jobs import create_job, fail_job, get_job, report_for, result_name, start_video_job, submit_demo

APP_DIR = Path(__file__).resolve().parent
templates = Jinja2Templates(directory=str(APP_DIR / "templates"))

app = FastAPI(title="FB")
app.mount("/static", StaticFiles(directory=str(APP_DIR / "static")), name="static")
DATA_DIR.mkdir(parents=True, exist_ok=True)

# Zugang im LAN/WLAN: HTTP Basic Auth, wenn FB_PASSWORD gesetzt ist (Benutzer FB_USER, Standard "fb").
# Basic Auth statt Login-Seite, weil sie auch alte Tablet-Browser können.
AUTH_USER = os.environ.get("FB_USER", "fb")
AUTH_PASSWORD = os.environ.get("FB_PASSWORD", "")


def credentials_ok(header: str | None, user: str, password: str) -> bool:
    if not password:
        return True
    if not header or not header.startswith("Basic "):
        return False
    try:
        got_user, _, got_pw = base64.b64decode(header[6:]).decode().partition(":")
    except ValueError:
        return False
    return secrets.compare_digest(got_user, user) & secrets.compare_digest(got_pw, password)


def media_token(path: str, password: str = "") -> str:
    """Signatur für /media-Links: der Mediaplayer alter Android-Browser schickt keine Basic-Auth mit."""
    key = (password or AUTH_PASSWORD).encode()
    return hmac.new(key, path.encode(), hashlib.sha256).hexdigest()[:32]


def media_token_ok(path: str, token: str | None, password: str) -> bool:
    return bool(password and token and path.startswith("/media/")
                and hmac.compare_digest(token, media_token(path, password)))


templates.env.globals["media_url"] = lambda path: f"{path}?t={media_token(path)}" if AUTH_PASSWORD else path


@app.middleware("http")
async def basic_auth(request: Request, call_next):
    if media_token_ok(request.url.path, request.query_params.get("t"), AUTH_PASSWORD):
        return await call_next(request)
    if not credentials_ok(request.headers.get("authorization"), AUTH_USER, AUTH_PASSWORD):
        return Response(status_code=401, headers={"WWW-Authenticate": 'Basic realm="FB"'})
    return await call_next(request)


def _lang(request: Request) -> str:
    return normalize_lang(request.cookies.get("fb_lang"))


def _page(request: Request, name: str, **extra):
    lang = _lang(request)
    return templates.TemplateResponse(
        request,
        name,
        {
            "request": request,
            "lang": lang,
            "t": lambda key, **kwargs: text(lang, key, **kwargs),
            "tr": lambda value: tr(lang, value),
            **extra,
        },
    )


def _next_path(value: str) -> str:
    if not value.startswith("/") or value.startswith("//"):
        return "/"
    return value


def _check_id(job_id: str, lang: str) -> dict:
    job = get_job(job_id)
    if job is None:
        raise HTTPException(status_code=404, detail=text(lang, "err_missing"))
    return job


@app.get("/", response_class=HTMLResponse)
def index(request: Request):
    return _page(request, "index.html")


@app.get("/lang/{code}")
def set_lang(code: str, next: str = "/"):
    if code not in LANGS:
        code = "de"
    response = RedirectResponse(_next_path(next), status_code=303)
    response.set_cookie("fb_lang", code, max_age=60 * 60 * 24 * 365, path="/", samesite="lax")
    return response


@app.get("/jobs")
async def jobs_get_redirect():
    # Browser reload after a form POST lands here; send it home instead of 405.
    return RedirectResponse(url="/", status_code=303)


@app.post("/jobs")
async def create_upload(
    request: Request,
    video: UploadFile = File(...),
    confidence: float = Form(0.25),
    imgsz: int = Form(640),
    stride: int = Form(1),
    crop_stands: str | None = Form(None),
    frame_width_m: str = Form(""),
):
    lang = _lang(request)
    suffix = Path(video.filename or "").suffix.lower()
    if suffix not in ALLOWED_SUFFIXES:
        raise HTTPException(status_code=400, detail=text(lang, "err_type"))
    if imgsz not in {320, 640, 960, 1280}:
        raise HTTPException(status_code=400, detail=text(lang, "err_imgsz"))
    if not 1 <= stride <= 5:
        raise HTTPException(status_code=400, detail=text(lang, "err_stride"))
    if not 0.05 <= confidence <= 0.9:
        raise HTTPException(status_code=400, detail=text(lang, "err_conf"))

    width_m = None
    raw_width = frame_width_m.strip().replace(",", ".")
    if raw_width:
        try:
            width_m = float(raw_width)
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=text(lang, "err_width_num")) from exc
        if width_m < 1 or width_m > 150:
            raise HTTPException(status_code=400, detail=text(lang, "err_width_range"))

    job_id = create_job("video")
    target = DATA_DIR / job_id / f"input{suffix}"
    size = 0
    try:
        with target.open("wb") as handle:
            while True:
                chunk = await video.read(1024 * 1024)
                if not chunk:
                    break
                size += len(chunk)
                if size > MAX_UPLOAD_BYTES:
                    raise HTTPException(status_code=400, detail=text(lang, "err_big"))
                handle.write(chunk)
        if size == 0:
            raise HTTPException(status_code=400, detail=text(lang, "err_empty"))
    except HTTPException as exc:
        target.unlink(missing_ok=True)
        fail_job(job_id, str(exc.detail))
        raise
    except Exception as exc:
        target.unlink(missing_ok=True)
        fail_job(job_id, str(exc))
        raise HTTPException(status_code=400, detail=text(lang, "err_save")) from exc

    start_video_job(
        job_id,
        target,
        confidence=confidence,
        imgsz=imgsz,
        stride=stride,
        crop_top=0.18 if crop_stands else 0.0,
        frame_width_m=width_m,
    )
    return RedirectResponse(url=f"/jobs/{job_id}", status_code=303)


# Fertige Auswertung eines echten Clips als Demo (FB_DEMO_JOB=<job_id>), sonst synthetisches Beispiel.
DEMO_JOB = os.environ.get("FB_DEMO_JOB", "")


@app.post("/demo")
def create_demo():
    job = get_job(DEMO_JOB) if DEMO_JOB else None
    if job is not None and job.get("state") == "done":
        return RedirectResponse(url=f"/jobs/{DEMO_JOB}", status_code=303)
    return RedirectResponse(url=f"/jobs/{submit_demo()}", status_code=303)


@app.get("/jobs/{job_id}", response_class=HTMLResponse)
def job_page(request: Request, job_id: str):
    job = _check_id(job_id, _lang(request))
    report = job.get("report") or report_for(job_id)
    return _page(
        request,
        "job.html",
        job=job,
        report=report,
        video=result_name(job_id),
    )


@app.get("/media/{job_id}/{name}")
def media(request: Request, job_id: str, name: str):
    if name not in {"annotated.mp4", "annotated.avi", "report.json"}:
        raise HTTPException(status_code=404)
    _check_id(job_id, _lang(request))
    path = DATA_DIR / job_id / name
    if not path.is_file():
        raise HTTPException(status_code=404)
    return FileResponse(path)
