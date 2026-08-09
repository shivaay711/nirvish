"""NIRVISH web app. Starlette + no build step.

    python -m uvicorn web.app:app --port 8000
"""
import base64
import json
import sys
import time
from pathlib import Path

import cv2
import numpy as np
from starlette.applications import Starlette
from starlette.responses import FileResponse, JSONResponse
from starlette.routing import Mount, Route
from starlette.staticfiles import StaticFiles

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from nirvish import explain, triage as tri
from nirvish.config import CFG
from nirvish.features import extract
from nirvish.selective import Thresholds

STATIC = Path(__file__).parent / "static"
MAX_BYTES = 12 * 1024 * 1024
_cache = {}


def model():
    if "model" not in _cache:
        import joblib
        p = CFG.artifacts_dir / "model.joblib"
        if not p.exists():
            raise FileNotFoundError("run scripts/prepare_data.py then python -m nirvish.train")
        _cache["model"] = joblib.load(p)
    return _cache["model"]


def facilities():
    if "fac" not in _cache:
        _cache["fac"] = tri.load_facilities()
    return _cache["fac"]



def png(img):
    ok, buf = cv2.imencode(".png", img)
    return "data:image/png;base64," + base64.b64encode(buf).decode() if ok else ""


def as_float(v):
    try:
        return float(v)
    except (TypeError, ValueError):
        return None


async def read_image(upload):
    """Validate and decode an uploaded file."""
    if upload is None or not hasattr(upload, "read"):
        return None, "no image supplied"
    if not (getattr(upload, "content_type", "") or "").startswith("image/"):
        return None, "not an image"
    raw = await upload.read()
    if len(raw) > MAX_BYTES:
        return None, "image over 12 MB"
    img = cv2.imdecode(np.frombuffer(raw, np.uint8), cv2.IMREAD_COLOR)
    return (img, None) if img is not None else (None, "could not decode image")


def analyse(img, lat, lon):
    m = model()
    t = time.time()
    v, _, _ = extract(img, CFG)
    p_raw = float(m.raw_proba(v.reshape(1, -1))[0])
    p = float(m.proba(v.reshape(1, -1))[0])
    thr = Thresholds(*m.thresholds)
    code = int(thr.decide(np.array([p]))[0])

    out = tri.triage(p, code, lat, lon, facilities()).as_dict()
    out["model"] = {
        "name": m.name,
        "p_uncalibrated": p_raw,
        "abstain_band": thr.as_dict(),
        "inference_ms": round(1000 * (time.time() - t), 1),
        "family": "hand-designed CV features + scikit-learn",
    }
    out["preview"] = png(cv2.resize(img, (320, 320), interpolation=cv2.INTER_AREA))
    return out


# --- routes ----------------------------------------------------------------
async def index(req):
    return FileResponse(STATIC / "index.html")


async def health(req):
    return JSONResponse({
        "model_ready": (CFG.artifacts_dir / "model.joblib").exists(),
        "metrics_ready": (CFG.reports_dir / "metrics.json").exists(),
    })


async def metrics(req):
    p = CFG.reports_dir / "metrics.json"
    if not p.exists():
        return JSONResponse({"error": "run python -m nirvish.evaluate"}, 404)
    return JSONResponse(json.loads(p.read_text()))


async def samples(req):
    p = STATIC / "samples" / "samples.json"
    return JSONResponse(json.loads(p.read_text()) if p.exists() else {"samples": []})


async def analyze(req):
    form = await req.form()
    img, err = await read_image(form.get("image"))
    if err:
        return JSONResponse({"error": err}, 400)
    try:
        return JSONResponse(analyse(img, as_float(form.get("lat")), as_float(form.get("lon"))))
    except FileNotFoundError as e:
        return JSONResponse({"error": str(e)}, 503)


async def analyze_sample(req):
    body = await req.json()
    name = str(body.get("file", ""))
    if not name or "/" in name or "\\" in name or ".." in name:
        return JSONResponse({"error": "bad sample name"}, 400)
    path = STATIC / "samples" / name
    if not path.exists():
        return JSONResponse({"error": "sample not found"}, 404)
    img = cv2.imread(str(path), cv2.IMREAD_COLOR)
    out = analyse(img, as_float(body.get("lat")), as_float(body.get("lon")))
    out["sample_file"] = name
    return JSONResponse(out)


async def explain_route(req):
    form = await req.form()
    img, err = await read_image(form.get("image"))
    if err:
        return JSONResponse({"error": err}, 400)

    m = model()
    f = explain.score_fn(m, CFG)
    t = time.time()
    sal, base = explain.occlusion(img, f, CFG.occlusion_patch, CFG.occlusion_stride, CFG)
    small = cv2.resize(img, (CFG.image_size,) * 2, interpolation=cv2.INTER_AREA)
    overlay = cv2.addWeighted(small, .55, explain.heatmap(sal), .45, 0)

    mask = explain.foreground(img, CFG)
    fg = explain.masked(img, mask, True, CFG)
    bg = explain.masked(img, mask, False, CFG)

    return JSONResponse({
        "baseline_p_venomous": base,
        "overlay": png(overlay),
        "foreground_only": png(fg),
        "background_only": png(bg),
        "p_foreground_only": f(fg),
        "p_background_only": f(bg),
        "foreground_fraction": float((mask > 0).mean()),
        "elapsed_s": round(time.time() - t, 2),
    })


app = Starlette(routes=[
    Route("/", index),
    Route("/api/health", health),
    Route("/api/metrics", metrics),
    Route("/api/samples", samples),
    Route("/api/analyze", analyze, methods=["POST"]),
    Route("/api/analyze_sample", analyze_sample, methods=["POST"]),
    Route("/api/explain", explain_route, methods=["POST"]),
    Mount("/static", StaticFiles(directory=str(STATIC)), name="static"),
])
