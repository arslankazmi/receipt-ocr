#!/usr/bin/env python3
"""OCR-comparator — side-by-side runs of every wired OCR/extraction model.

Usage:
    python comparator/app.py \
        --annotated-dir /path/to/my-receipts/annotated \
        [--cord-dir /path/to/cord] \
        [--port 7861] \
        [--keep-loaded]
"""

import argparse
import asyncio
import concurrent.futures
import gc
import json
import logging
import os
import shutil
import threading
import time
import uuid
import webbrowser
from pathlib import Path
from threading import Timer
from typing import Optional

# ── Logger ───────────────────────────────────────────────────────────────────
LOG_PATH = Path("/tmp/comparator.log")
_LOG_FMT = logging.Formatter(
    "%(asctime)s [%(levelname)s] %(name)s — %(message)s", datefmt="%H:%M:%S"
)
log = logging.getLogger("comparator")
if not log.handlers:
    _stream = logging.StreamHandler()
    _stream.setFormatter(_LOG_FMT)
    log.addHandler(_stream)
    try:
        _file = logging.FileHandler(LOG_PATH, mode="a", encoding="utf-8")
        _file.setFormatter(_LOG_FMT)
        log.addHandler(_file)
    except OSError:
        pass
log.setLevel(logging.INFO)
log.propagate = False  # don't duplicate via uvicorn's root logger

import uvicorn
from fastapi import FastAPI, HTTPException, UploadFile, File
from fastapi.responses import FileResponse, HTMLResponse, JSONResponse, StreamingResponse

# Reused helpers from the annotator (verified safe to import — no server boot)
import annotator.app as _annotator_mod
from annotator.app import _sync_claude_suggest, _sync_ocr_llm_suggest

# Eval framework runner registry
from eval.compare_models import _MODEL_CLASSES, _load_runner

# ── Module-level state ───────────────────────────────────────────────────────
ANNOTATED_DIR: Optional[Path] = None
UPLOADS_DIR: Optional[Path] = None
CORD_DIR: Optional[Path] = None
UNLOAD_AFTER_USE: bool = True
PER_MODEL_TIMEOUT_S: int = 180

_run_state: dict[str, dict] = {}  # run_id -> {model_id: {status, result?, latency_ms?, error?}}
_run_lock = threading.Lock()
_thread_pool = concurrent.futures.ThreadPoolExecutor(max_workers=2)

# ── Model registry with UI metadata ──────────────────────────────────────────

# kind: ocr (raw text) | structured (receipt JSON) | vlm (vision-language) | pipeline (chained)
MODEL_META: dict[str, dict] = {
    # Default-on — fast + cheap
    "easyocr":        {"label": "EasyOCR",                "kind": "ocr",        "size_mb": 100,  "default_on": True},
    "paddleocr":      {"label": "PaddleOCR",              "kind": "ocr",        "size_mb": 60,   "default_on": True},
    "claude-haiku":   {"label": "Claude Haiku 4.5",       "kind": "vlm",        "size_mb": 0,    "default_on": True,  "via": "cli"},
    "ocr-haiku":      {"label": "EasyOCR → Haiku",        "kind": "pipeline",   "size_mb": 0,    "default_on": True,  "via": "cli"},
    # Default-off — heavier
    "claude-sonnet":  {"label": "Claude Sonnet 4.5",      "kind": "vlm",        "size_mb": 0,    "default_on": False, "via": "cli"},
    "donut-cord":     {"label": "Donut (CORD)",           "kind": "structured", "size_mb": 800,  "default_on": False},
    "layoutlmv3":     {"label": "LayoutLMv3",             "kind": "structured", "size_mb": 500,  "default_on": False},
    "donut-pkr":      {"label": "Donut (PKR-finetuned)",  "kind": "structured", "size_mb": 800,  "default_on": False},
    "layoutlmv3-pkr": {"label": "LayoutLMv3 (PKR-finetuned)", "kind": "structured", "size_mb": 500, "default_on": False},
    "trocr-base":     {"label": "TrOCR-base",             "kind": "ocr",        "size_mb": 600,  "default_on": False},
    "qwen2vl-2b":     {"label": "Qwen2-VL 2B",            "kind": "vlm",        "size_mb": 4500, "default_on": False},
    "nanonets-ocr-s": {"label": "Nanonets-OCR-s",         "kind": "ocr",        "size_mb": 7000, "default_on": False},
    "paddleocr-vl":        {"label": "PaddleOCR-VL (0.9B)",     "kind": "vlm",        "size_mb": 900,  "default_on": False},
    "paddleocr-structure": {"label": "PP-StructureV3",          "kind": "structured", "size_mb": 1500, "default_on": False},
    "ocr-ollama":     {"label": "EasyOCR → Ollama",       "kind": "pipeline",   "size_mb": 0,    "default_on": False},
    "paddleocr-haiku":  {"label": "PaddleOCR → Haiku",     "kind": "pipeline",   "size_mb": 0,    "default_on": False, "via": "cli"},
    "paddleocr-ollama": {"label": "PaddleOCR → Ollama",    "kind": "pipeline",   "size_mb": 0,    "default_on": False},
}

# Models that go through annotator helpers (CLI subprocess or HTTP), not via _load_runner
_CLAUDE_VARIANT_FOR_MODEL = {"claude-sonnet": "sonnet", "claude-haiku": "haiku"}
# OCR → LLM pipelines: model_id -> (ocr_engine, llm)
_OCR_LLM_FOR_MODEL = {
    "ocr-haiku":       ("easyocr", "haiku"),
    "ocr-ollama":      ("easyocr", "ollama"),
    "paddleocr-haiku": ("paddleocr", "haiku"),
    "paddleocr-ollama":("paddleocr", "ollama"),
}


# ── Helpers ──────────────────────────────────────────────────────────────────

def _free_mps():
    gc.collect()
    try:
        import torch
        if hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
            torch.mps.empty_cache()
        elif torch.cuda.is_available():
            torch.cuda.empty_cache()
    except Exception:
        pass


def _list_dir_images(d: Optional[Path], source: str) -> list[dict]:
    if not d or not d.is_dir():
        return []
    out = []
    for f in sorted(d.iterdir()):
        if f.is_file() and f.suffix.lower() in (".jpg", ".jpeg", ".png"):
            out.append({
                "name": f.name,
                "source": source,
                "url": f"/api/image/{source}/{f.name}",
            })
    return out


def _resolve_image_path(source: str, name: str) -> Optional[Path]:
    base = {"annotated": ANNOTATED_DIR, "uploaded": UPLOADS_DIR, "cord": CORD_DIR}.get(source)
    if not base:
        return None
    p = base / name
    return p if p.is_file() else None


def _update_state(run_id: str, model_id: str, **fields):
    with _run_lock:
        if run_id in _run_state and model_id in _run_state[run_id]:
            _run_state[run_id][model_id].update(fields)


def _sync_paddleocr_llm_suggest(image_path: Path, llm: str) -> dict:
    """OCR via PaddleOCR → refine via Haiku/Ollama. Uses the annotator's prompt builder + LLM helpers."""
    from datetime import datetime, timezone
    from PIL import Image
    from eval.models.paddleocr_runner import PaddleOCRRunner

    runner = PaddleOCRRunner()
    try:
        with Image.open(image_path) as img:
            ocr_data = runner.extract(img.convert("RGB"))
    finally:
        try:
            runner.unload()
        except Exception:
            pass
        _free_mps()

    if not ocr_data.get("text") and not ocr_data.get("raw_text"):
        return {
            "store": {"name": ""}, "date": "", "items": [],
            "total": 0.0, "currency": "GBP",
            "_error": "PaddleOCR returned no text — image may be too noisy.",
        }
    # Annotator's prompt builder expects {"text", "words", "engine"}; PaddleOCR runner returns
    # {"raw_text", "words", "boxes", "engine"} — normalise to the annotator's shape
    ocr_for_prompt = {
        "text": ocr_data.get("raw_text", "") or ocr_data.get("text", ""),
        "words": ocr_data.get("words", []),
        "engine": ocr_data.get("engine", "paddleocr"),
    }
    today_iso = datetime.now(timezone.utc).date().isoformat()
    prompt = _annotator_mod._build_ocr_extraction_prompt(ocr_for_prompt, today_iso)
    try:
        if llm == "haiku":
            raw = _annotator_mod._refine_haiku(prompt)
        elif llm == "ollama":
            raw = _annotator_mod._refine_ollama(prompt)
        else:
            raise ValueError(f"Unknown llm={llm!r}")
    except Exception as exc:
        log.warning("paddleocr→%s failed: %s", llm, exc)
        return {
            "store": {"name": ""}, "date": "", "items": [],
            "total": 0.0, "currency": "GBP",
            "_error": f"{llm} failed: {str(exc)[:200]}",
        }
    return _annotator_mod._normalize_runner_output(raw)


# Models whose raw output we should refine to schema-JSON via Haiku for the
# extra "Receipt JSON" toggle view. Only worth doing for OCR-style outputs
# (markdown / text); structured-extractor cards already have their own JSON.
_AUGMENT_WITH_RECEIPT_JSON = {"paddleocr-vl", "paddleocr-structure", "nanonets-ocr-s"}


def _augment_with_receipt_json(result: dict) -> dict:
    """Pipe the model's markdown/raw_text through Haiku to also produce a schema-shaped receipt JSON.
    Mutates result in-place and returns it. Failure is non-fatal — result stays usable without receipt_json."""
    from datetime import datetime, timezone
    text = (result.get("markdown") or result.get("raw_text") or "").strip()
    if not text:
        return result
    ocr_for_prompt = {
        "text": text,
        "words": [],
        "engine": result.get("engine", "?"),
    }
    today_iso = datetime.now(timezone.utc).date().isoformat()
    prompt = _annotator_mod._build_ocr_extraction_prompt(ocr_for_prompt, today_iso)
    try:
        raw = _annotator_mod._refine_haiku(prompt)
        result["receipt_json"] = _annotator_mod._normalize_runner_output(raw)
        log.info("augment-receipt-json: ok (text=%d chars)", len(text))
    except Exception as exc:
        log.warning("augment-receipt-json failed: %s", exc)
        result["receipt_json_error"] = str(exc)[:200]
    return result


def _run_one_model(image_path: Path, model_id: str) -> dict:
    """Run a single model, returning its result dict. Raises on any failure."""
    if model_id in _CLAUDE_VARIANT_FOR_MODEL:
        return _sync_claude_suggest(image_path, _CLAUDE_VARIANT_FOR_MODEL[model_id])

    if model_id in _OCR_LLM_FOR_MODEL:
        ocr_engine, llm = _OCR_LLM_FOR_MODEL[model_id]
        if ocr_engine == "easyocr":
            return _sync_ocr_llm_suggest(image_path, llm)
        if ocr_engine == "paddleocr":
            return _sync_paddleocr_llm_suggest(image_path, llm)
        raise ValueError(f"Unknown ocr_engine {ocr_engine!r}")

    # Generic ModelRunner path
    if model_id not in _MODEL_CLASSES:
        raise ValueError(f"Unknown model_id {model_id!r} — not in _MODEL_CLASSES")

    from PIL import Image
    runner = _load_runner(model_id)
    try:
        with Image.open(image_path) as img:
            img = img.convert("RGB")
            result = runner.extract(img)
    finally:
        if UNLOAD_AFTER_USE:
            try:
                runner.unload()
            except Exception:
                pass
            _free_mps()

    # Augment markdown-output OCR cards with a schema-shaped receipt JSON via Haiku
    if model_id in _AUGMENT_WITH_RECEIPT_JSON and isinstance(result, dict):
        _augment_with_receipt_json(result)
    return result


def _run_models_sequential(image_path: Path, model_ids: list[str], run_id: str):
    """Background-thread worker: runs each requested model in order with per-model timeout."""
    log.info("run %s START — image=%s, models=%s", run_id, image_path.name, model_ids)
    t_run = time.time()
    for mid in model_ids:
        t0 = time.time()
        log.info("run %s  → %s loading…", run_id, mid)
        _update_state(run_id, mid, status="loading", started=t0)
        future = _thread_pool.submit(_run_one_model, image_path, mid)
        try:
            result = future.result(timeout=PER_MODEL_TIMEOUT_S)
            latency_ms = int((time.time() - t0) * 1000)
            _update_state(run_id, mid, status="done", result=result, latency_ms=latency_ms, error=None)
            log.info("run %s  ✓ %s done in %.1fs", run_id, mid, latency_ms / 1000)
        except concurrent.futures.TimeoutError:
            latency_ms = int((time.time() - t0) * 1000)
            _update_state(run_id, mid, status="error", error=f"timeout after {PER_MODEL_TIMEOUT_S}s",
                          latency_ms=latency_ms, result=None)
            log.warning("run %s  ⚠ %s TIMEOUT after %ds", run_id, mid, PER_MODEL_TIMEOUT_S)
            future.cancel()
        except Exception as exc:
            latency_ms = int((time.time() - t0) * 1000)
            _update_state(run_id, mid, status="error", error=str(exc)[:400],
                          latency_ms=latency_ms, result=None)
            log.error("run %s  ✗ %s FAILED: %s", run_id, mid, exc)
    log.info("run %s DONE — total %.1fs", run_id, time.time() - t_run)


# ── FastAPI app ──────────────────────────────────────────────────────────────

app = FastAPI(title="OCR Comparator")


@app.get("/")
def index():
    return HTMLResponse(HTML)


@app.get("/api/images")
def list_images():
    out = _list_dir_images(ANNOTATED_DIR, "annotated")
    out += _list_dir_images(UPLOADS_DIR, "uploaded")
    return out


@app.get("/api/image/{source}/{name:path}")
def get_image(source: str, name: str):
    p = _resolve_image_path(source, name)
    if not p:
        raise HTTPException(404, "Image not found")
    return FileResponse(str(p))


@app.post("/api/upload")
async def upload_image(file: UploadFile = File(...)):
    if not file.filename:
        raise HTTPException(400, "No filename")
    ext = Path(file.filename).suffix.lower()
    if ext not in (".jpg", ".jpeg", ".png"):
        raise HTTPException(400, f"Unsupported extension {ext!r}")
    if not UPLOADS_DIR:
        raise HTTPException(500, "UPLOADS_DIR not configured")
    dest = UPLOADS_DIR / file.filename
    # If dup, append suffix
    if dest.exists():
        stem, suffix = dest.stem, dest.suffix
        i = 2
        while (UPLOADS_DIR / f"{stem}-{i}{suffix}").exists():
            i += 1
        dest = UPLOADS_DIR / f"{stem}-{i}{suffix}"
    with dest.open("wb") as f:
        f.write(await file.read())
    log.info("POST /api/upload — saved %s", dest.name)
    return {"name": dest.name, "source": "uploaded", "url": f"/api/image/uploaded/{dest.name}"}


@app.get("/api/models")
def list_models():
    out = []
    for mid, meta in MODEL_META.items():
        out.append({"model_id": mid, **meta})
    out.sort(key=lambda x: (not x["default_on"], x["label"]))
    return out


class _RunReq:
    def __init__(self, body: dict):
        self.image_src = body.get("image_src", "")
        self.image_name = body.get("image_name", "")
        self.model_ids = body.get("model_ids", [])


@app.post("/api/run")
async def start_run(body: dict):
    image_src = body.get("image_src", "")
    image_name = body.get("image_name", "")
    model_ids = body.get("model_ids", [])

    if not model_ids:
        raise HTTPException(400, "No model_ids provided")
    unknown = [m for m in model_ids if m not in MODEL_META]
    if unknown:
        raise HTTPException(400, f"Unknown model_ids: {unknown}")

    image_path = _resolve_image_path(image_src, image_name)
    if not image_path:
        raise HTTPException(404, f"Image not found: {image_src}/{image_name}")

    run_id = uuid.uuid4().hex[:12]
    with _run_lock:
        _run_state[run_id] = {m: {"status": "pending"} for m in model_ids}

    log.info("POST /api/run — run=%s image=%s/%s models=%s",
             run_id, image_src, image_name, model_ids)
    threading.Thread(
        target=_run_models_sequential,
        args=(image_path, model_ids, run_id),
        daemon=True,
        name=f"run-{run_id}",
    ).start()
    return {"run_id": run_id}


@app.get("/api/run/{run_id}/stream")
async def stream_run(run_id: str):
    if run_id not in _run_state:
        raise HTTPException(404, "Unknown run_id")

    async def gen():
        last_snapshot = {}
        terminal = {"done", "error"}
        # Initial state
        with _run_lock:
            snapshot = json.loads(json.dumps(_run_state.get(run_id, {})))
        yield f"data: {json.dumps({'run_id': run_id, 'models': snapshot})}\n\n"
        last_snapshot = snapshot

        # Poll for changes
        while True:
            await asyncio.sleep(0.25)
            with _run_lock:
                cur = json.loads(json.dumps(_run_state.get(run_id, {})))
            if cur != last_snapshot:
                yield f"data: {json.dumps({'run_id': run_id, 'models': cur})}\n\n"
                last_snapshot = cur
            all_done = all(v.get("status") in terminal for v in cur.values())
            if all_done:
                yield f"event: done\ndata: {json.dumps({'run_id': run_id})}\n\n"
                return

    return StreamingResponse(gen(), media_type="text/event-stream")


@app.get("/api/logs/tail")
def tail_logs(lines: int = 200):
    """Return the last N lines of the comparator log file. Used by the in-app log viewer."""
    lines = max(1, min(lines, 2000))
    if not LOG_PATH.is_file():
        return {"path": str(LOG_PATH), "lines": [], "missing": True}
    try:
        with LOG_PATH.open("rb") as f:
            try:
                f.seek(-min(64 * 1024, LOG_PATH.stat().st_size), 2)  # last 64KB
            except OSError:
                f.seek(0)
            data = f.read().decode("utf-8", errors="replace")
        tail = data.splitlines()[-lines:]
    except Exception as e:
        return {"path": str(LOG_PATH), "lines": [], "error": str(e)[:200]}
    return {"path": str(LOG_PATH), "lines": tail, "missing": False}


@app.get("/api/cord-samples")
def cord_samples():
    if not CORD_DIR or not CORD_DIR.is_dir():
        return []
    # Pre-pick known-interesting ones if present
    preferred = ["cord_00000.jpg", "cord_00003.jpg", "cord_00036.jpg",
                 "cord_00001.jpg", "cord_00010.jpg", "cord_00020.jpg",
                 "cord_00050.jpg", "cord_00100.jpg"]
    found = []
    for name in preferred:
        if (CORD_DIR / name).is_file():
            found.append({"name": name, "source": "cord", "url": f"/api/image/cord/{name}"})
    # Pad with the next few CORD files if our preferred list is short
    if len(found) < 8:
        seen = {f["name"] for f in found}
        for f in sorted(CORD_DIR.iterdir()):
            if f.suffix.lower() in (".jpg", ".jpeg", ".png") and f.name not in seen:
                found.append({"name": f.name, "source": "cord", "url": f"/api/image/cord/{f.name}"})
                if len(found) >= 8:
                    break
    return found


# ── Embedded HTML ────────────────────────────────────────────────────────────

HTML = """<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="UTF-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>OCR Comparator</title>
<style>
:root {
  --accent: #7c3aed;
  --header-bg: #1e1b4b;
  --ocr: #0ea5e9;
  --structured: #a855f7;
  --vlm: #f97316;
  --pipeline: #10b981;
  --bg: #f1f5f9;
  --card-shadow: 0 2px 12px rgba(0,0,0,0.08);
  --font: -apple-system, BlinkMacSystemFont, 'Segoe UI', sans-serif;
}
* { box-sizing: border-box; margin: 0; padding: 0; }
body { font-family: var(--font); font-size: 14px; background: var(--bg); min-height: 100vh; display: flex; flex-direction: column; }

/* ── Header ─────────────────────────────────────────────────────── */
#header {
  background: var(--header-bg);
  color: #fff;
  padding: 12px 22px;
  display: flex; align-items: center; gap: 16px;
  box-shadow: 0 2px 8px rgba(0,0,0,0.3);
  position: sticky; top: 0; z-index: 10;
}
#header-title { font-size: 18px; font-weight: 700; letter-spacing: -0.3px; }
#header-title span { color: #a78bfa; }
#stat-strip { display: flex; gap: 12px; color: #cbd5e1; font-size: 13px; }
#stat-strip b { color: #fff; font-weight: 700; }
#run-btn {
  margin-left: auto;
  padding: 9px 22px; height: 38px;
  background: linear-gradient(135deg, #7c3aed, #a855f7);
  color: #fff; border: none; border-radius: 8px;
  font-size: 14px; font-weight: 700; cursor: pointer;
  box-shadow: 0 4px 12px rgba(124,58,237,0.4);
  display: flex; align-items: center; gap: 6px;
}
#run-btn:hover { transform: translateY(-1px); box-shadow: 0 6px 16px rgba(124,58,237,0.55); }
#run-btn:disabled { opacity: 0.45; cursor: not-allowed; transform: none; }

/* ── Top row (picker + preview + checklist) ─────────────────────── */
#top-row {
  display: grid;
  grid-template-columns: 220px 1fr 300px;
  gap: 16px;
  padding: 16px 22px;
  height: 360px;
  flex-shrink: 0;
}
.panel {
  background: #fff;
  border-radius: 12px;
  box-shadow: var(--card-shadow);
  overflow: hidden;
  display: flex; flex-direction: column;
}
.panel-title {
  padding: 10px 14px;
  background: #f8fafc;
  border-bottom: 1px solid #e2e8f0;
  font-size: 11px; font-weight: 700;
  text-transform: uppercase; letter-spacing: 0.6px;
  color: #64748b;
  display: flex; justify-content: space-between; align-items: center;
}
.panel-body { padding: 10px; overflow-y: auto; flex: 1; }

/* Image picker */
#thumbs { display: grid; grid-template-columns: repeat(2, 1fr); gap: 8px; }
.thumb {
  position: relative;
  cursor: pointer;
  border-radius: 6px;
  overflow: hidden;
  aspect-ratio: 3/4;
  background: #f1f5f9;
  border: 2px solid transparent;
  transition: border-color 0.15s, transform 0.1s;
}
.thumb:hover { transform: scale(1.02); }
.thumb.active { border-color: var(--accent); }
.thumb img { width: 100%; height: 100%; object-fit: cover; }
.thumb-src {
  position: absolute; bottom: 4px; left: 4px;
  background: rgba(0,0,0,0.65); color: #fff;
  font-size: 9px; font-weight: 700;
  padding: 2px 5px; border-radius: 3px;
  text-transform: uppercase;
}
.thumb-src.annotated { background: rgba(16,185,129,0.85); }
.thumb-src.uploaded  { background: rgba(124,58,237,0.85); }
.thumb-src.cord      { background: rgba(14,165,233,0.85); }

#picker-actions { display: flex; gap: 6px; padding: 8px 10px; border-top: 1px solid #e2e8f0; }
#picker-actions button, #picker-actions label {
  flex: 1; padding: 6px 8px;
  background: #f8fafc; border: 1px solid #e2e8f0; border-radius: 6px;
  font-size: 12px; font-weight: 600; color: #475569;
  cursor: pointer; text-align: center;
}
#picker-actions button:hover, #picker-actions label:hover { background: #e2e8f0; }

/* Image preview center */
#preview-panel { display: flex; flex-direction: column; }
#preview-body {
  flex: 1; background: #0f172a;
  display: flex; align-items: center; justify-content: center;
  overflow: hidden;
}
#preview-img { max-width: 100%; max-height: 100%; object-fit: contain; user-select: none; }
#preview-empty { color: #64748b; font-size: 13px; text-align: center; padding: 20px; }

/* Model checklist */
#model-list { display: flex; flex-direction: column; gap: 4px; }
.model-section {
  font-size: 10px; font-weight: 700;
  text-transform: uppercase; letter-spacing: 0.6px;
  color: #94a3b8;
  padding: 8px 4px 4px;
}
.model-row {
  display: flex; align-items: center; gap: 8px;
  padding: 6px 8px;
  border-radius: 6px;
  cursor: pointer;
  font-size: 13px;
}
.model-row:hover { background: #f8fafc; }
.model-row input { cursor: pointer; }
.model-row label { flex: 1; cursor: pointer; color: #1e293b; }
.size-pill {
  font-size: 10px; font-weight: 600; color: #94a3b8;
  background: #f1f5f9; padding: 2px 6px; border-radius: 10px;
}
.size-pill.free { background: #ecfdf5; color: #047857; }

#checklist-actions {
  display: flex; gap: 6px; padding: 8px 10px; border-top: 1px solid #e2e8f0;
}
#checklist-actions button {
  flex: 1; padding: 5px;
  background: transparent; border: none;
  font-size: 11px; font-weight: 600; color: var(--accent);
  cursor: pointer;
}
#checklist-actions button:hover { color: #5b21b6; text-decoration: underline; }

/* Kind badge */
.kind-badge {
  font-size: 9px; font-weight: 700;
  text-transform: uppercase; letter-spacing: 0.5px;
  padding: 2px 6px; border-radius: 3px; color: #fff;
}
.kind-ocr        { background: var(--ocr); }
.kind-structured { background: var(--structured); }
.kind-vlm        { background: var(--vlm); }
.kind-pipeline   { background: var(--pipeline); }

/* ── Results grid ───────────────────────────────────────────────── */
#results-section {
  padding: 0 22px 22px;
  flex: 1;
}
#results-header {
  display: flex; align-items: center; gap: 14px;
  padding: 8px 4px;
  color: #475569; font-size: 13px; font-weight: 600;
}
#progress-bar {
  flex: 1; height: 4px; background: #e2e8f0; border-radius: 99px; overflow: hidden;
}
#progress-fill {
  height: 100%; background: linear-gradient(90deg, #a78bfa, #7c3aed);
  width: 0%; transition: width 0.3s;
}
#results-grid {
  display: grid;
  grid-template-columns: repeat(auto-fill, minmax(360px, 1fr));
  gap: 14px;
}
.result-card {
  background: #fff;
  border-radius: 10px;
  box-shadow: var(--card-shadow);
  border-left: 3px solid #e2e8f0;
  overflow: hidden;
  display: flex; flex-direction: column;
  min-height: 120px;
  transition: border-left-color 0.2s, transform 0.2s;
}
.result-card.pending { border-left-color: #cbd5e1; }
.result-card.loading { border-left-color: var(--accent); animation: pulse 1.4s ease-in-out infinite; }
.result-card.done    { border-left-color: #10b981; }
.result-card.error   { border-left-color: #ef4444; }

@keyframes pulse {
  0%, 100% { box-shadow: var(--card-shadow); }
  50%      { box-shadow: 0 2px 18px rgba(124,58,237,0.35); }
}

@keyframes fade-in {
  from { opacity: 0; transform: translateY(4px); }
  to   { opacity: 1; transform: translateY(0); }
}
.result-card.done > .card-body { animation: fade-in 0.35s ease-out; }

.card-header {
  display: flex; align-items: center; gap: 8px;
  padding: 10px 14px;
  border-bottom: 1px solid #f1f5f9;
}
.card-header .label { font-weight: 700; color: #1e293b; }
.card-header .latency { margin-left: auto; font-size: 12px; color: #64748b; }
.card-header .status-icon { font-size: 14px; }
.card-body {
  flex: 1;
  padding: 10px 14px;
  display: flex; flex-direction: column;
  min-height: 0;
}
.card-body pre {
  background: #f8fafc;
  border: 1px solid #f1f5f9;
  border-radius: 6px;
  padding: 8px 10px;
  font-family: ui-monospace, Menlo, monospace;
  font-size: 11.5px; color: #1e293b;
  white-space: pre-wrap; word-break: break-word;
  max-height: 280px; overflow-y: auto;
  line-height: 1.45;
}
.card-body .error-msg { color: #b91c1c; font-size: 13px; padding: 6px 0; }
.card-footer {
  padding: 6px 14px 10px;
  display: flex; gap: 6px; align-items: center;
}
.card-footer .toggle-group {
  display: inline-flex;
  border: 1px solid #e2e8f0;
  border-radius: 6px;
  overflow: hidden;
  background: #f8fafc;
}
.card-footer .toggle-group button {
  border: none; background: transparent;
  font-size: 11px; font-weight: 600; color: #64748b;
  padding: 4px 10px; cursor: pointer;
  border-radius: 0;
}
.card-footer .toggle-group button:not(:last-child) { border-right: 1px solid #e2e8f0; }
.card-footer .toggle-group button:hover { background: #e2e8f0; color: #1e293b; }
.card-footer .toggle-group button.active {
  background: var(--accent); color: #fff;
}
.card-footer .spacer { flex: 1; }
.card-footer .copy-btn {
  font-size: 11px; font-weight: 600; color: #475569;
  background: #f1f5f9; border: 1px solid #e2e8f0;
  padding: 4px 10px; border-radius: 5px; cursor: pointer;
  display: flex; align-items: center; gap: 4px;
}
.card-footer .copy-btn:hover { background: #e2e8f0; }
.card-footer .copy-btn.copied { background: #dcfce7; border-color: #86efac; color: #166534; }
.card-footer .retry-btn {
  font-size: 11px; font-weight: 600; color: #b91c1c;
  background: #fef2f2; border: 1px solid #fecaca;
  padding: 4px 10px; border-radius: 5px; cursor: pointer;
}
.card-footer .retry-btn:hover { background: #fee2e2; }

/* Per-view tints inside the card pre */
.card-body pre.md-view      { background: #fffbeb; border-color: #fde68a; }
.card-body pre.html-view    { background: #fef3c7; border-color: #fcd34d; font-size: 11px; }
.card-body pre.layout-view  { background: #ecfeff; border-color: #a5f3fc; font-size: 11px; }
.card-body pre.receipt-view { background: #f0fdf4; border-color: #86efac; }
/* Rendered iframe view (Markdown or HTML) */
.card-body iframe.render-frame {
  width: 100%;
  height: 320px;
  border: 1px solid #fde68a;
  border-radius: 6px;
  background: #fff;
}
.card-body iframe.render-frame.html-frame {
  border-color: #fcd34d; background: #fffdf7;
}

/* Log viewer button + drawer */
#logs-btn {
  background: rgba(255,255,255,0.08); border: 1px solid rgba(255,255,255,0.18);
  color: #fff; font-size: 15px;
  padding: 0; width: 38px; height: 38px;
  border-radius: 8px; cursor: pointer;
}
#logs-btn:hover { background: rgba(255,255,255,0.16); }
#logs-drawer {
  position: fixed; bottom: 0; left: 0; right: 0;
  height: 280px; background: #0b1220; color: #cbd5e1;
  border-top: 1px solid #1e293b;
  transform: translateY(100%); transition: transform 0.25s ease-out;
  z-index: 60; display: flex; flex-direction: column;
  box-shadow: 0 -8px 24px rgba(0,0,0,0.5);
}
#logs-drawer.open { transform: translateY(0); }
#logs-header {
  padding: 8px 14px;
  background: #1e293b;
  display: flex; justify-content: space-between; align-items: center;
  font-size: 13px; font-weight: 700; color: #f1f5f9;
}
#logs-header button {
  background: transparent; border: none; color: #cbd5e1;
  font-size: 14px; padding: 4px 10px; cursor: pointer;
  border-radius: 4px;
}
#logs-header button:hover { background: rgba(255,255,255,0.1); color: #fff; }
#logs-body {
  flex: 1; overflow-y: auto;
  font-family: ui-monospace, Menlo, monospace;
  font-size: 11.5px; line-height: 1.55;
  padding: 10px 14px;
  white-space: pre-wrap; word-break: break-word;
  margin: 0;
}
.log-line-INFO   { color: #cbd5e1; }
.log-line-WARN   { color: #fbbf24; }
.log-line-WARNING { color: #fbbf24; }
.log-line-ERROR  { color: #fca5a5; }
.log-line-DEBUG  { color: #94a3b8; }

/* CORD dropdown */
#cord-dropdown {
  position: absolute; background: #fff;
  box-shadow: 0 6px 24px rgba(0,0,0,0.18);
  border-radius: 8px;
  min-width: 200px;
  padding: 6px;
  display: none;
  z-index: 50;
}
#cord-dropdown.open { display: block; }
#cord-dropdown div {
  padding: 6px 10px; font-size: 12px; cursor: pointer; border-radius: 4px;
}
#cord-dropdown div:hover { background: #f1f5f9; }

#banner {
  margin: 0 22px 0;
  padding: 10px 14px;
  background: #fef2f2; border: 1px solid #fecaca; color: #b91c1c;
  border-radius: 8px; font-size: 13px;
  display: none;
}
#banner.show { display: block; }
</style>
</head>
<body>

<div id="header">
  <div id="header-title">🔬 OCR <span>Comparator</span></div>
  <div id="stat-strip">
    <span><b id="model-count">0</b> models</span>
    <span><b id="selected-count">0</b> selected</span>
    <span id="image-name" style="color:#a78bfa">— no image selected —</span>
  </div>
  <button id="logs-btn" onclick="toggleLogs()" title="Backend logs">🗒️</button>
  <button id="run-btn" onclick="runSelected()" disabled>
    <span>▶</span> <span id="run-label">Run selected</span>
  </button>
</div>

<div id="banner"></div>

<!-- Slide-out backend log viewer -->
<div id="logs-drawer">
  <div id="logs-header">
    <span>🗒️ Backend logs <span id="logs-path" style="color:#94a3b8;font-weight:400">/tmp/comparator.log</span></span>
    <span>
      <button onclick="refreshLogs()" id="logs-refresh-btn">↻</button>
      <button onclick="toggleLogs()">×</button>
    </span>
  </div>
  <pre id="logs-body">Click ↻ or open this drawer to load logs.</pre>
</div>

<div id="top-row">
  <!-- Image picker -->
  <div class="panel">
    <div class="panel-title">
      <span>📂 Images</span>
      <span id="image-count" style="color:#94a3b8;font-weight:600">0</span>
    </div>
    <div class="panel-body">
      <div id="thumbs"></div>
    </div>
    <div id="picker-actions">
      <label for="upload-input">+ Upload</label>
      <input id="upload-input" type="file" accept=".jpg,.jpeg,.png" style="display:none" onchange="uploadFile(this)">
      <button id="cord-btn" onclick="toggleCord(event)">📁 CORD</button>
      <div id="cord-dropdown"></div>
    </div>
  </div>

  <!-- Image preview -->
  <div class="panel" id="preview-panel">
    <div class="panel-title">
      <span>🖼️ Preview</span>
      <span id="preview-meta" style="color:#94a3b8;font-weight:600"></span>
    </div>
    <div id="preview-body">
      <div id="preview-empty">Pick an image from the left to begin</div>
      <img id="preview-img" style="display:none">
    </div>
  </div>

  <!-- Model checklist -->
  <div class="panel">
    <div class="panel-title">
      <span>🤖 Models</span>
      <span style="color:#94a3b8">(checked = will run)</span>
    </div>
    <div class="panel-body">
      <div id="model-list"></div>
    </div>
    <div id="checklist-actions">
      <button onclick="selectModels('default')">Default</button>
      <button onclick="selectModels('all')">All</button>
      <button onclick="selectModels('none')">Clear</button>
    </div>
  </div>
</div>

<!-- Results grid -->
<div id="results-section">
  <div id="results-header">
    <span><b id="done-count">0</b>/<span id="total-count">0</span> models</span>
    <div id="progress-bar"><div id="progress-fill"></div></div>
    <span id="run-status">idle</span>
  </div>
  <div id="results-grid"></div>
</div>

<script>
let images = [];
let models = [];
let cordSamples = [];
let activeImage = null;
let currentRunId = null;
let currentEventSource = null;

const KIND_ICON = { ocr: '📝', structured: '🧱', vlm: '👁️', pipeline: '⛓️' };
const STATUS_ICON = { pending: '◯', loading: '⏳', done: '✅', error: '⚠️' };

// ── Init ────────────────────────────────────────────────────────────────────
// ── Log drawer (backend log viewer) ─────────────────────────────────────────
let _logsTimer = null;

function toggleLogs() {
  const d = document.getElementById('logs-drawer');
  const open = d.classList.toggle('open');
  if (open) {
    refreshLogs();
    if (!_logsTimer) _logsTimer = setInterval(refreshLogs, 3000);
  } else {
    if (_logsTimer) { clearInterval(_logsTimer); _logsTimer = null; }
  }
}

async function refreshLogs() {
  try {
    const r = await fetch('/api/logs/tail?lines=200');
    const d = await r.json();
    document.getElementById('logs-path').textContent = d.path || '/tmp/comparator.log';
    const body = document.getElementById('logs-body');
    if (d.missing) {
      body.textContent = '(log file not found at ' + d.path + ')';
      return;
    }
    if (d.error) {
      body.textContent = '⚠ ' + d.error;
      return;
    }
    const lines = (d.lines || []).map(line => {
      let cls = 'log-line-INFO';
      if (line.indexOf('[ERROR]') !== -1)   cls = 'log-line-ERROR';
      else if (line.indexOf('[WARNING]') !== -1 || line.indexOf('[WARN]') !== -1) cls = 'log-line-WARN';
      else if (line.indexOf('[DEBUG]') !== -1) cls = 'log-line-DEBUG';
      return '<span class="' + cls + '">' + esc(line) + '</span>';
    }).join('\\n');
    body.innerHTML = lines || '(no log lines yet)';
    body.scrollTop = body.scrollHeight;
  } catch (e) {
    document.getElementById('logs-body').textContent = '⚠ fetch failed: ' + e.message;
  }
}

// ── Frontend logger ─────────────────────────────────────────────────────────
const _LOG_STYLE_BASE  = 'color:#7c3aed;font-weight:bold';
const _LOG_STYLE_OK    = 'color:#10b981;font-weight:bold';
const _LOG_STYLE_WARN  = 'color:#f59e0b;font-weight:bold';
const _LOG_STYLE_ERR   = 'color:#ef4444;font-weight:bold';
function log(msg, ...args)  { console.log ('%c[Comparator]', _LOG_STYLE_BASE, msg, ...args); }
function logOk(msg, ...args){ console.log ('%c[Comparator ✓]', _LOG_STYLE_OK,   msg, ...args); }
function warn(msg, ...args) { console.warn('%c[Comparator ⚠]', _LOG_STYLE_WARN, msg, ...args); }
function err(msg, ...args)  { console.error('%c[Comparator ✗]', _LOG_STYLE_ERR, msg, ...args); }

async function init() {
  log('init start');
  await Promise.all([loadImages(), loadModels(), loadCord()]);
  renderModelChecklist();
  renderThumbs();
  renderCord();
  document.getElementById('model-count').textContent = models.length;
  updateSelectedCount();
  logOk('init complete:', images.length, 'images,', models.length, 'models,', cordSamples.length, 'CORD samples');
  log('Backend logs: /tmp/comparator.log · in-app log viewer at the 🗒️ icon in the header');
}

async function loadImages() {
  const r = await fetch('/api/images');
  images = await r.json();
}
async function loadModels() {
  const r = await fetch('/api/models');
  models = await r.json();
}
async function loadCord() {
  try {
    const r = await fetch('/api/cord-samples');
    cordSamples = await r.json();
  } catch (e) { cordSamples = []; }
}

// ── Thumbs ─────────────────────────────────────────────────────────────────
function renderThumbs() {
  const wrap = document.getElementById('thumbs');
  wrap.innerHTML = '';
  images.forEach(img => {
    const t = document.createElement('div');
    t.className = 'thumb';
    if (activeImage && activeImage.name === img.name && activeImage.source === img.source) {
      t.classList.add('active');
    }
    t.onclick = () => selectImage(img);
    t.innerHTML = '<img src="' + img.url + '" alt="" loading="lazy">' +
                  '<span class="thumb-src ' + img.source + '">' + img.source + '</span>';
    wrap.appendChild(t);
  });
  document.getElementById('image-count').textContent = images.length;
}

function selectImage(img) {
  activeImage = img;
  log('image selected:', img.source + '/' + img.name);
  document.getElementById('preview-img').src = img.url;
  document.getElementById('preview-img').style.display = '';
  document.getElementById('preview-empty').style.display = 'none';
  document.getElementById('image-name').textContent = '🖼️ ' + img.name;
  document.getElementById('preview-meta').textContent = img.source;
  renderThumbs();
  updateRunButton();
}

// ── CORD dropdown ──────────────────────────────────────────────────────────
function renderCord() {
  const dd = document.getElementById('cord-dropdown');
  if (!cordSamples.length) { document.getElementById('cord-btn').style.display = 'none'; return; }
  dd.innerHTML = '';
  cordSamples.forEach(c => {
    const d = document.createElement('div');
    d.textContent = c.name;
    d.onclick = () => {
      // Add to images list (transient) and select
      if (!images.find(i => i.source === 'cord' && i.name === c.name)) {
        images.unshift(c);
        renderThumbs();
      }
      selectImage(c);
      dd.classList.remove('open');
    };
    dd.appendChild(d);
  });
}
function toggleCord(e) {
  const dd = document.getElementById('cord-dropdown');
  const r = e.target.getBoundingClientRect();
  dd.style.left = r.left + 'px';
  dd.style.top = (r.bottom + 4) + 'px';
  dd.classList.toggle('open');
}
document.addEventListener('click', e => {
  if (!e.target.closest('#cord-dropdown') && !e.target.closest('#cord-btn')) {
    document.getElementById('cord-dropdown').classList.remove('open');
  }
});

// ── Model checklist ────────────────────────────────────────────────────────
function renderModelChecklist() {
  const wrap = document.getElementById('model-list');
  wrap.innerHTML = '';
  const sections = {
    'Vision-language':       models.filter(m => m.kind === 'vlm'),
    'OCR engines':           models.filter(m => m.kind === 'ocr'),
    'Structured extractors': models.filter(m => m.kind === 'structured'),
    'Pipelines':             models.filter(m => m.kind === 'pipeline'),
  };
  for (const [title, list] of Object.entries(sections)) {
    if (!list.length) continue;
    const h = document.createElement('div');
    h.className = 'model-section';
    h.textContent = title;
    wrap.appendChild(h);
    list.forEach(m => {
      const row = document.createElement('div');
      row.className = 'model-row';
      const sizeLabel = m.size_mb >= 1000 ? (m.size_mb/1000).toFixed(1) + ' GB'
                      : m.size_mb > 0 ? m.size_mb + ' MB' : 'free';
      row.innerHTML = '<input type="checkbox" id="m-' + m.model_id + '" ' +
                      (m.default_on ? 'checked' : '') + ' onchange="updateSelectedCount()">' +
                      '<label for="m-' + m.model_id + '">' + esc(m.label) + '</label>' +
                      '<span class="kind-badge kind-' + m.kind + '">' + m.kind + '</span>' +
                      '<span class="size-pill' + (m.size_mb===0 ? ' free' : '') + '">' + sizeLabel + '</span>';
      wrap.appendChild(row);
    });
  }
}

function getSelectedModelIds() {
  return models
    .filter(m => document.getElementById('m-' + m.model_id)?.checked)
    .map(m => m.model_id);
}
function updateSelectedCount() {
  const n = getSelectedModelIds().length;
  document.getElementById('selected-count').textContent = n;
  updateRunButton();
}
function updateRunButton() {
  const btn = document.getElementById('run-btn');
  btn.disabled = !activeImage || getSelectedModelIds().length === 0 || currentEventSource !== null;
}
function selectModels(which) {
  models.forEach(m => {
    const cb = document.getElementById('m-' + m.model_id);
    if (!cb) return;
    if (which === 'all')     cb.checked = true;
    if (which === 'none')    cb.checked = false;
    if (which === 'default') cb.checked = !!m.default_on;
  });
  updateSelectedCount();
}

// ── Upload ─────────────────────────────────────────────────────────────────
async function uploadFile(input) {
  const f = input.files[0]; if (!f) return;
  const fd = new FormData(); fd.append('file', f);
  try {
    const r = await fetch('/api/upload', { method: 'POST', body: fd });
    if (!r.ok) throw new Error((await r.json()).detail || 'upload failed');
    const newImg = await r.json();
    images.unshift(newImg);
    renderThumbs();
    selectImage(newImg);
    showBanner('', false);
    logOk('upload saved:', newImg.name);
  } catch (e) {
    showBanner('Upload failed: ' + e.message, true);
    err('upload failed:', e.message);
  } finally {
    input.value = '';
  }
}

// ── Run ────────────────────────────────────────────────────────────────────
const _modelStatusSeen = {};  // modelId -> last status (avoid duplicate logs)

async function runSelected() {
  if (!activeImage) return;
  const modelIds = getSelectedModelIds();
  if (!modelIds.length) return;

  // Reset results grid + cached card state
  const grid = document.getElementById('results-grid');
  grid.innerHTML = '';
  modelIds.forEach(mid => {
    delete _cardResults[mid];
    delete _cardViews[mid];
    delete _modelStatusSeen[mid];
  });
  modelIds.forEach(mid => grid.appendChild(makeCard(mid, 'pending')));
  document.getElementById('total-count').textContent = modelIds.length;
  document.getElementById('done-count').textContent = 0;
  document.getElementById('progress-fill').style.width = '0%';
  document.getElementById('run-status').textContent = 'running…';
  showBanner('', false);

  log('RUN START — image:', activeImage.source + '/' + activeImage.name, '— models:', modelIds);
  const _t0 = performance.now();

  try {
    const r = await fetch('/api/run', {
      method: 'POST', headers: {'Content-Type':'application/json'},
      body: JSON.stringify({ image_src: activeImage.source, image_name: activeImage.name, model_ids: modelIds }),
    });
    if (!r.ok) throw new Error((await r.json()).detail || 'start failed');
    const { run_id } = await r.json();
    currentRunId = run_id;
    log('run_id:', run_id, '— opening SSE');
    openStream(run_id, modelIds.length, _t0);
  } catch (e) {
    showBanner('Run failed to start: ' + e.message, true);
    document.getElementById('run-status').textContent = 'error';
    err('run start failed:', e.message);
  }
  updateRunButton();
}

function openStream(runId, total, _t0) {
  if (currentEventSource) currentEventSource.close();
  const es = new EventSource('/api/run/' + runId + '/stream');
  currentEventSource = es;

  es.onmessage = (ev) => {
    try {
      const { models: state } = JSON.parse(ev.data);
      let doneN = 0;
      for (const [mid, s] of Object.entries(state)) {
        // Only log status TRANSITIONS, not every poll
        if (_modelStatusSeen[mid] !== s.status) {
          _modelStatusSeen[mid] = s.status;
          const lat = s.latency_ms ? ' (' + (s.latency_ms/1000).toFixed(1) + 's)' : '';
          if (s.status === 'loading') log('  ↻', mid, 'loading…');
          else if (s.status === 'done')  logOk('  ✓', mid, 'done' + lat);
          else if (s.status === 'error') err('  ✗', mid, 'error' + lat, '—', s.error);
        }
        updateCard(mid, s);
        if (s.status === 'done' || s.status === 'error') doneN++;
      }
      document.getElementById('done-count').textContent = doneN;
      document.getElementById('progress-fill').style.width = ((doneN/total)*100).toFixed(0) + '%';
    } catch (e) { err('SSE parse error:', e.message); }
  };
  es.addEventListener('done', () => {
    const elapsed = _t0 ? ((performance.now() - _t0) / 1000).toFixed(1) : '?';
    document.getElementById('run-status').textContent = 'done';
    logOk('RUN DONE — total', elapsed + 's');
    es.close();
    currentEventSource = null;
    updateRunButton();
  });
  es.onerror = () => {
    document.getElementById('run-status').textContent = 'connection lost';
    warn('SSE connection lost');
    es.close();
    currentEventSource = null;
    updateRunButton();
  };
}

function makeCard(modelId, status) {
  const m = models.find(x => x.model_id === modelId);
  const card = document.createElement('div');
  card.className = 'result-card ' + status;
  card.id = 'card-' + modelId;
  card.innerHTML =
    '<div class="card-header">' +
      '<span class="status-icon">' + STATUS_ICON[status] + '</span>' +
      '<span class="label">' + esc(m?.label || modelId) + '</span>' +
      '<span class="kind-badge kind-' + (m?.kind || 'ocr') + '">' + (m?.kind || '?') + '</span>' +
      '<span class="latency"></span>' +
    '</div>' +
    '<div class="card-body"><div class="placeholder" style="color:#94a3b8;font-size:13px">waiting…</div></div>' +
    '<div class="card-footer"></div>';
  return card;
}

// Cache the latest result per model so we can re-render on view toggle
const _cardResults = {};   // modelId -> result dict
const _cardViews = {};     // modelId -> "json" | "markdown" | "raw"

function updateCard(modelId, state) {
  const card = document.getElementById('card-' + modelId);
  if (!card) return;
  card.classList.remove('pending','loading','done','error');
  card.classList.add(state.status);
  const icon = card.querySelector('.status-icon');
  icon.textContent = STATUS_ICON[state.status] || '◯';
  const lat = card.querySelector('.latency');
  lat.textContent = state.latency_ms ? (state.latency_ms/1000).toFixed(1) + 's' : '';

  const body = card.querySelector('.card-body');
  const footer = card.querySelector('.card-footer');

  if (state.status === 'pending') {
    body.innerHTML = '<div style="color:#94a3b8;font-size:13px">queued</div>';
    footer.innerHTML = '';
  } else if (state.status === 'loading') {
    body.innerHTML = '<div style="color:var(--accent);font-size:13px">running…</div>';
    footer.innerHTML = '';
  } else if (state.status === 'error') {
    body.innerHTML = '<div class="error-msg">' + esc(state.error || 'failed') + '</div>';
    footer.innerHTML = '<button class="retry-btn" onclick="retryOne(\\''+modelId+'\\')">↻ retry</button>';
  } else if (state.status === 'done') {
    const r = state.result || {};
    _cardResults[modelId] = r;
    // Pick a sensible default view based on what the model returned
    if (!_cardViews[modelId]) {
      _cardViews[modelId] = _defaultViewFor(modelId, r);
    }
    _renderCardOutput(modelId);
  }
}

// Heuristic: does this string contain HTML tags (e.g. <table>, <div>, <p>)?
function _hasHtmlTags(s) {
  return typeof s === 'string' && /<[a-zA-Z][^>]*>/.test(s);
}

// Pick the structured dict to render as receipt markdown:
// prefer the Haiku-refined receipt_json; fall back to the top-level result if
// it's already in receipt shape.
function _structuredForReceiptMd(r) {
  if (r && r.receipt_json && typeof r.receipt_json === 'object') return r.receipt_json;
  if (r && (r.store || r.items || r.total != null || r.date)) return r;
  return null;
}

function _availableViewsFor(modelId, r) {
  if (!r) return [{ id: 'json', label: 'JSON' }];
  const views = [];
  const hasStructured = (r.store || r.items || r.total != null || r.date);
  const hasMarkdown   = typeof r.markdown === 'string' && r.markdown.trim().length;
  const hasRawText    = typeof r.raw_text === 'string' && r.raw_text.trim().length;
  const hasHtml       = typeof r.html === 'string' && r.html.trim().length;
  const hasLayout     = r.layout_json !== undefined && r.layout_json !== null;
  const hasReceipt    = r.receipt_json && typeof r.receipt_json === 'object';
  const canRenderReceiptMd = _structuredForReceiptMd(r) !== null;
  const nativeMdHasHtml = hasMarkdown && _hasHtmlTags(r.markdown);

  if (hasLayout)   views.push({ id: 'layout', label: 'Layout' });
  if (hasReceipt)  views.push({ id: 'receipt', label: 'Receipt' });
  // Pure-markdown rendered from the receipt JSON via renderReceiptMarkdown.
  // This is the canonical "MD" view — clean, table-based, no embedded HTML.
  if (canRenderReceiptMd) views.push({ id: 'md-render', label: 'MD' });
  // The model's native markdown_texts output. If it contains HTML it's labeled
  // "MD (raw)" to flag that what renders is HTML-laced.
  if (hasMarkdown) views.push({ id: 'markdown', label: nativeMdHasHtml ? 'MD (raw)' : 'MD (native)' });
  if (hasHtml)     views.push({ id: 'html', label: 'HTML' });
  if (hasMarkdown) views.push({ id: 'md-source', label: 'MD src' });
  if (hasHtml)     views.push({ id: 'html-source', label: 'HTML src' });
  if (hasRawText && !hasMarkdown) views.push({ id: 'raw', label: 'Text' });

  if (!views.find(v => v.id === 'json')) views.push({ id: 'json', label: 'JSON' });
  return views;
}

function _defaultViewFor(modelId, r) {
  if (!r) return 'json';
  if (r.receipt_json) return 'receipt';
  if (r.store || r.items) return 'json';
  if (_structuredForReceiptMd(r)) return 'md-render';
  if (typeof r.markdown === 'string' && r.markdown.trim().length) return 'markdown';
  if (typeof r.html === 'string' && r.html.trim().length) return 'html';
  if (typeof r.layout_json !== 'undefined' && r.layout_json !== null) return 'layout';
  if (typeof r.raw_text === 'string' && r.raw_text.trim().length) return 'raw';
  return 'json';
}

// ── Minimal Markdown → HTML parser (handles the PaddleOCR-VL output shape) ──
// Supports headers, paragraphs, lists, tables (markdown + embedded HTML), bold,
// italic, inline code, code blocks. Embedded HTML is passed through (markdown
// spec allows this, and PaddleOCR-VL uses HTML <table> blocks inside its markdown).
function _markdownToHtml(text) {
  if (!text) return '';
  let s = String(text);
  // Protect code blocks (fenced)
  const codeBlocks = [];
  s = s.replace(/```([\\s\\S]*?)```/g, (_m, code) => {
    codeBlocks.push(code);
    return '\\u0000CB' + (codeBlocks.length - 1) + '\\u0000';
  });
  // Headers (must run before paragraph wrapping)
  s = s.replace(/^### (.+)$/gm, '<h3>$1</h3>');
  s = s.replace(/^## (.+)$/gm, '<h2>$1</h2>');
  s = s.replace(/^# (.+)$/gm, '<h1>$1</h1>');
  // Bold + italic + inline code
  s = s.replace(/\\*\\*([^*]+)\\*\\*/g, '<strong>$1</strong>');
  s = s.replace(/(^|[^*])\\*([^*\\n]+)\\*/g, '$1<em>$2</em>');
  s = s.replace(/`([^`]+)`/g, '<code>$1</code>');
  // Markdown tables — convert | a | b | / |---|---| sequences to <table>
  s = s.replace(/((?:^\\|.+\\|\\s*\\n)+)/gm, (block) => {
    const lines = block.trim().split('\\n').filter(l => l.includes('|'));
    if (lines.length < 2) return block;
    if (!/^\\|?[-:\\s|]+\\|?$/.test(lines[1].trim())) return block;
    const head = lines[0].split('|').filter(c => c.trim().length).map(c => '<th>' + c.trim() + '</th>').join('');
    const body = lines.slice(2).map(row => {
      return '<tr>' + row.split('|').filter((_, i, a) => i > 0 && i < a.length - 1).map(c => '<td>' + c.trim() + '</td>').join('') + '</tr>';
    }).join('');
    return '<table><thead><tr>' + head + '</tr></thead><tbody>' + body + '</tbody></table>';
  });
  // Bullet lists (consecutive lines starting with - or *)
  s = s.replace(/((?:^[-*] .+\\n?)+)/gm, (m) => {
    const items = m.trim().split('\\n').map(l => '<li>' + l.replace(/^[-*]\\s+/, '') + '</li>').join('');
    return '<ul>' + items + '</ul>';
  });
  // Paragraph wrapping
  s = s.split(/\\n\\n+/).map(block => {
    const t = block.trim();
    if (!t) return '';
    if (/^<(h\\d|ul|ol|table|pre|blockquote|p|div|figure|img|iframe)/i.test(t)) return t;
    return '<p>' + t.replace(/\\n/g, '<br>') + '</p>';
  }).join('\\n');
  // Restore code blocks
  s = s.replace(/\\u0000CB(\\d+)\\u0000/g, (_m, idx) => '<pre><code>' + codeBlocks[+idx] + '</code></pre>');
  return s;
}

const _IFRAME_CSS =
  '<style>' +
  'body{font:13px ui-sans-serif,system-ui,-apple-system;padding:14px;color:#1e293b;margin:0;line-height:1.5}' +
  'h1{font-size:18px;margin:8px 0 6px;color:#1e1b4b}' +
  'h2{font-size:15px;margin:10px 0 4px;color:#1e1b4b}' +
  'h3{font-size:13px;margin:8px 0 4px;color:#475569}' +
  'p{margin:6px 0}' +
  'table{border-collapse:collapse;width:100%;margin:8px 0;font-size:12px}' +
  'th{background:#f1f5f9;text-align:left;padding:5px 8px;border:1px solid #cbd5e1;font-weight:700}' +
  'td{padding:4px 8px;border:1px solid #e2e8f0}' +
  'tr:nth-child(even) td{background:#fafbfc}' +
  'img{max-width:100%;border:1px dashed #cbd5e1;display:inline-block;padding:6px 10px;color:#94a3b8;font-style:italic}' +
  'ul{padding-left:22px;margin:4px 0}' +
  'li{margin:2px 0}' +
  'code{background:#f1f5f9;padding:1px 4px;border-radius:3px;font-size:12px;font-family:ui-monospace,Menlo,monospace}' +
  'pre{background:#0f172a;color:#e2e8f0;padding:10px;border-radius:6px;overflow-x:auto;font-size:11.5px}' +
  '</style>';

function _renderInIframe(content, kind, modelId) {
  // kind = 'md' | 'html' — controls border tint
  const full = _IFRAME_CSS + content;
  // For srcdoc, encode & and "; leave < > raw (it's HTML content)
  const safe = full.replace(/&/g, '&amp;').replace(/"/g, '&quot;');
  const cls = 'render-frame' + (kind === 'html' ? ' html-frame' : '');
  return '<iframe class="' + cls + '" sandbox srcdoc="' + safe + '" title="' + kind + ' view"></iframe>';
}

function _renderCardOutput(modelId) {
  const card = document.getElementById('card-' + modelId);
  if (!card) return;
  const r = _cardResults[modelId];
  if (!r) return;
  const view = _cardViews[modelId];
  const body = card.querySelector('.card-body');
  const footer = card.querySelector('.card-footer');
  const views = _availableViewsFor(modelId, r);

  // Compute display content for the active view.
  // Returns { html: string, copyText: string }.
  let render;
  if (view === 'json') {
    const slim = {...r};
    if (slim.layout_json) slim.layout_json = '… see Layout view …';
    if (slim.html && slim.html.length > 200) slim.html = slim.html.slice(0, 200) + '… see HTML view …';
    const t = JSON.stringify(slim, null, 2);
    render = { html: '<pre id="pre-' + modelId + '">' + esc(t) + '</pre>', copyText: t };
  } else if (view === 'raw') {
    const t = r.raw_text || '';
    render = { html: '<pre id="pre-' + modelId + '">' + esc(t) + '</pre>', copyText: t };
  } else if (view === 'markdown') {
    // RENDERED markdown — wrap in sandboxed iframe with table-aware CSS
    const md = r.markdown || '';
    const rendered = _markdownToHtml(md);
    render = {
      html: _renderInIframe(rendered, 'md', modelId) +
            '<pre id="pre-' + modelId + '" style="display:none">' + esc(md) + '</pre>',
      copyText: md,
    };
  } else if (view === 'md-source') {
    const t = r.markdown || '';
    render = { html: '<pre id="pre-' + modelId + '" class="md-view">' + esc(t) + '</pre>', copyText: t };
  } else if (view === 'md-render') {
    // Prefer the Haiku-refined receipt_json so PaddleOCR-VL etc. get a clean MD.
    const struct = _structuredForReceiptMd(r);
    const md = struct ? renderReceiptMarkdown(struct) : '*(no structured fields available)*';
    const rendered = _markdownToHtml(md);
    render = {
      html: _renderInIframe(rendered, 'md', modelId) +
            '<pre id="pre-' + modelId + '" style="display:none">' + esc(md) + '</pre>',
      copyText: md,
    };
  } else if (view === 'layout') {
    const t = JSON.stringify(r.layout_json, null, 2);
    render = { html: '<pre id="pre-' + modelId + '" class="layout-view">' + esc(t) + '</pre>', copyText: t };
  } else if (view === 'receipt') {
    if (r.receipt_json) {
      const t = JSON.stringify(r.receipt_json, null, 2);
      render = { html: '<pre id="pre-' + modelId + '" class="receipt-view">' + esc(t) + '</pre>', copyText: t };
    } else if (r.receipt_json_error) {
      const t = '⚠️ Haiku refinement failed:\\n\\n' + r.receipt_json_error;
      render = { html: '<pre id="pre-' + modelId + '">' + esc(t) + '</pre>', copyText: t };
    } else {
      const t = '(no receipt JSON — refinement was not run for this model)';
      render = { html: '<pre id="pre-' + modelId + '">' + esc(t) + '</pre>', copyText: t };
    }
  } else if (view === 'html') {
    // RENDERED HTML — sandboxed iframe shows it as a webpage
    const h = r.html || '';
    render = {
      html: _renderInIframe(h, 'html', modelId) +
            '<pre id="pre-' + modelId + '" style="display:none">' + esc(h) + '</pre>',
      copyText: h,
    };
  } else if (view === 'html-source') {
    const t = r.html || '';
    render = { html: '<pre id="pre-' + modelId + '" class="html-view">' + esc(t) + '</pre>', copyText: t };
  } else {
    const t = JSON.stringify(r, null, 2);
    render = { html: '<pre id="pre-' + modelId + '">' + esc(t) + '</pre>', copyText: t };
  }

  body.innerHTML = render.html;

  // Footer: view toggle (only if >1 views), spacer, copy button
  const toggleHtml = views.length > 1
    ? '<div class="toggle-group">' +
      views.map(v => '<button data-view="' + v.id + '" class="' + (v.id === view ? 'active' : '') +
                     '" onclick="setCardView(\\''+modelId+'\\',\\''+v.id+'\\')">' + esc(v.label) + '</button>').join('') +
      '</div>'
    : '';
  footer.innerHTML = toggleHtml +
                     '<span class="spacer"></span>' +
                     '<button class="copy-btn" id="copy-' + modelId + '" onclick="copyCard(\\''+modelId+'\\')">📋 copy</button>';
}

function setCardView(modelId, view) {
  _cardViews[modelId] = view;
  log('view toggle:', modelId, '→', view);
  _renderCardOutput(modelId);
}

async function retryOne(modelId) {
  if (!activeImage) return;
  try {
    const r = await fetch('/api/run', {
      method: 'POST', headers: {'Content-Type':'application/json'},
      body: JSON.stringify({ image_src: activeImage.source, image_name: activeImage.name, model_ids: [modelId] }),
    });
    if (!r.ok) throw new Error((await r.json()).detail || 'retry failed');
    const { run_id } = await r.json();
    openStream(run_id, 1);
  } catch (e) { showBanner('Retry failed: ' + e.message, true); }
}

async function copyCard(modelId) {
  const pre = document.getElementById('pre-' + modelId);
  if (!pre) return;
  try {
    await navigator.clipboard.writeText(pre.textContent);
    logOk('copied:', modelId, '(' + (_cardViews[modelId] || '?') + ' view,', pre.textContent.length, 'chars)');
    const btn = document.getElementById('copy-' + modelId);
    if (btn) {
      btn.classList.add('copied');
      const orig = btn.innerHTML;
      btn.innerHTML = '✓ copied';
      setTimeout(() => { btn.classList.remove('copied'); btn.innerHTML = orig; }, 1200);
    }
  } catch (e) {
    showBanner('Copy failed: ' + e.message, true);
    err('copy failed:', modelId, e.message);
  }
}

// ── Markdown renderer (ported from annotator/app.py:renderReceiptMarkdown) ──
function _fmtNum(v) {
  if (v == null || v === '') return '';
  const n = typeof v === 'number' ? v : parseFloat(v);
  return isNaN(n) ? String(v) : n.toFixed(2);
}
function _mdEsc(s) { return String(s ?? '').replace(/[|]/g, '&#124;'); }

function renderReceiptMarkdown(ann) {
  if (!ann || !ann.store?.name) {
    return '*(no structured fields — toggle to JSON view)*';
  }
  const cur = ann.currency || 'GBP';
  const L = [];
  L.push('# 🧾 ' + ann.store.name);
  L.push('');
  if (ann.store.branch) {
    L.push('| | |');
    L.push('|---|---|');
    L.push('| **Branch** | ' + _mdEsc(ann.store.branch) + ' |');
    L.push('');
  }
  L.push('## Transaction');
  L.push('');
  L.push('| | |');
  L.push('|---|---|');
  L.push('| **Date** | ' + _mdEsc(ann.date || '—') + ' |');
  if (ann.time) L.push('| **Time** | ' + _mdEsc(ann.time) + ' |');
  if (ann.receipt_number) L.push('| **Receipt #** | ' + _mdEsc(ann.receipt_number) + ' |');
  L.push('| **Currency** | ' + _mdEsc(cur) + ' |');
  L.push('');
  if (ann.items && ann.items.length) {
    L.push('## Items');
    L.push('');
    L.push('| # | Item | Qty | Unit | Total |');
    L.push('|---|---|---:|:---|---:|');
    ann.items.forEach((it, i) => {
      L.push('| ' + (it.line_number ?? (i + 1)) +
             ' | ' + _mdEsc(it.name ?? '') +
             ' | ' + (it.quantity ?? '') +
             ' | ' + _mdEsc(it.unit ?? '') +
             ' | ' + _fmtNum(it.total) + ' |');
    });
    L.push('');
  }
  L.push('## Totals');
  L.push('');
  L.push('| | |');
  L.push('|---|---:|');
  if (ann.subtotal != null && ann.subtotal !== '') L.push('| Subtotal | ' + _fmtNum(ann.subtotal) + ' |');
  L.push('| **Total** | **' + cur + ' ' + _fmtNum(ann.total) + '** |');
  L.push('');
  if (ann.payment?.method) {
    L.push('## Payment');
    L.push('');
    L.push('| | |');
    L.push('|---|---|');
    L.push('| **Method** | ' + _mdEsc(ann.payment.method) + ' |');
    L.push('');
  }
  L.push('---');
  const n = (ann.items || []).length;
  L.push('*' + n + ' item' + (n !== 1 ? 's' : '') + '*');
  return L.join('\\n');
}

function showBanner(msg, isErr) {
  const b = document.getElementById('banner');
  b.textContent = msg;
  b.classList.toggle('show', !!msg);
  if (isErr) b.style.background = '#fef2f2'; else b.style.background = '#f0fdf4';
  if (isErr) b.style.color = '#b91c1c'; else b.style.color = '#166534';
  if (isErr) b.style.borderColor = '#fecaca'; else b.style.borderColor = '#bbf7d0';
}

function esc(s) {
  return String(s ?? '').replace(/&/g,'&amp;').replace(/</g,'&lt;').replace(/>/g,'&gt;').replace(/"/g,'&quot;');
}

init();
</script>
</body>
</html>"""


# ── Entry point ──────────────────────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser(description="Multi-model OCR comparator web app")
    parser.add_argument("--annotated-dir", required=True, help="Dir with already-annotated receipt images")
    parser.add_argument("--uploads-dir", default=None, help="Dir for ad-hoc uploads (default: <annotated>/../comparator-uploads)")
    parser.add_argument("--cord-dir", default=None, help="Optional CORD sample dir")
    parser.add_argument("--port", type=int, default=7861)
    parser.add_argument("--keep-loaded", action="store_true", help="Keep models in memory between runs (faster, more RAM)")
    parser.add_argument("--timeout", type=int, default=180, help="Per-model timeout in seconds")
    args = parser.parse_args()

    global ANNOTATED_DIR, UPLOADS_DIR, CORD_DIR, UNLOAD_AFTER_USE, PER_MODEL_TIMEOUT_S

    ANNOTATED_DIR = Path(args.annotated_dir).expanduser().resolve()
    if not ANNOTATED_DIR.is_dir():
        raise SystemExit(f"--annotated-dir not found: {ANNOTATED_DIR}")

    UPLOADS_DIR = (Path(args.uploads_dir).expanduser().resolve()
                   if args.uploads_dir
                   else ANNOTATED_DIR.parent / "comparator-uploads")
    UPLOADS_DIR.mkdir(parents=True, exist_ok=True)

    if args.cord_dir:
        CORD_DIR = Path(args.cord_dir).expanduser().resolve()
    else:
        # CORD layout: <root>/cord/ contains images/ subdir + annotations.jsonl
        for candidate in [
            Path("/Users/akazmi/Documents/arslan/arslan-projects/sandbox/datasets/receipts-grocery/public/cord/images"),
            Path("/Users/akazmi/Documents/arslan/arslan-projects/sandbox/datasets/receipts-grocery/public/cord"),
        ]:
            if candidate.is_dir() and any(p.suffix.lower() in (".jpg", ".jpeg", ".png") for p in candidate.iterdir()):
                CORD_DIR = candidate
                break
        else:
            CORD_DIR = None
    # If user passed a path that's actually the cord/ root, look one level deeper
    if CORD_DIR and not any(p.suffix.lower() in (".jpg", ".jpeg", ".png") for p in CORD_DIR.iterdir()):
        sub = CORD_DIR / "images"
        if sub.is_dir():
            CORD_DIR = sub

    UNLOAD_AFTER_USE = not args.keep_loaded
    PER_MODEL_TIMEOUT_S = args.timeout

    # Initialise the annotator module's state that the helpers depend on
    # (these globals are set in annotator/app.py:main() — but we never call it).
    _annotator_mod.CLAUDE_PATH = shutil.which("claude")
    if not _annotator_mod.CLAUDE_PATH:
        for candidate in [Path.home() / ".local/bin/claude", Path("/usr/local/bin/claude"), Path("/opt/homebrew/bin/claude")]:
            if candidate.exists():
                _annotator_mod.CLAUDE_PATH = str(candidate)
                break
    # Best-effort Ollama model auto-detect (used by EasyOCR → Ollama pipeline)
    try:
        detected = _annotator_mod._detect_ollama_model()
        if detected:
            _annotator_mod.OLLAMA_MODEL = detected
    except Exception:
        pass

    n_annotated = sum(1 for f in ANNOTATED_DIR.iterdir() if f.suffix.lower() in (".jpg", ".jpeg", ".png"))
    n_cord = sum(1 for f in CORD_DIR.iterdir() if f.suffix.lower() in (".jpg", ".jpeg", ".png")) if CORD_DIR else 0

    print("=" * 56)
    print("  🔬 OCR Comparator")
    print("=" * 56)
    print(f"  Annotated  : {ANNOTATED_DIR}  ({n_annotated} images)")
    print(f"  Uploads    : {UPLOADS_DIR}")
    print(f"  CORD       : {CORD_DIR or '(none)'}" + (f"  ({n_cord} images)" if CORD_DIR else ""))
    print(f"  Models     : {len(MODEL_META)} (default-on: {sum(1 for m in MODEL_META.values() if m['default_on'])})")
    print(f"  Claude CLI : {_annotator_mod.CLAUDE_PATH or '⚠ not found — Claude variants will fail'}")
    print(f"  Ollama     : {_annotator_mod.OLLAMA_MODEL}")
    print(f"  Unload     : {'after each run' if UNLOAD_AFTER_USE else 'kept loaded (--keep-loaded)'}")
    print(f"  Timeout    : {PER_MODEL_TIMEOUT_S}s per model")
    print(f"  URL        : http://127.0.0.1:{args.port}")
    print("=" * 56)

    Timer(1.2, lambda: webbrowser.open(f"http://127.0.0.1:{args.port}")).start()
    log.info("Comparator starting on port %d (logs → %s)", args.port, LOG_PATH)
    uvicorn.run(app, host="127.0.0.1", port=args.port, log_level="info")


if __name__ == "__main__":
    main()
