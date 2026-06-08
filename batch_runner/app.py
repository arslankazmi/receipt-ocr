"""Batch Runner — drag-drop receipts → run a pipeline → live results.

Single-file FastAPI app on port 7862. Re-uses pipeline/ (runner, registry,
storage). Designed as a *test front-end* for the production pipeline, NOT a
multi-user service: one local user, no auth, all data persists under
``data/batch_runs/`` and ``data/receipts.db`` so paperless-ngx or a future
expense tracker can read the same files later.

Run:
    uv run python batch_runner/app.py --port 7862

Endpoints:
    GET  /                       → HTML UI
    GET  /api/pipelines          → list of registered pipelines
    POST /api/batch              → multipart upload N images + pipeline_id
                                   returns {"batch_id": str}
    GET  /api/batch/{id}/stream  → SSE: per-image progress + final summary
    GET  /api/batch/{id}         → JSON of the batch (manifest + results)
    GET  /api/runs               → list of past batches (newest first)
    GET  /api/run/{name}         → load a past run by batch dir name
    GET  /api/batch/{id}/image/{filename} → serve an uploaded image
"""
from __future__ import annotations

import argparse
import asyncio
import json
import threading
import uuid
from dataclasses import asdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Optional

import uvicorn
from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.responses import HTMLResponse, JSONResponse, StreamingResponse, FileResponse

from pipeline.pipelines import PIPELINES, get as get_pipeline
from pipeline.runner import (
    PipelineRunner,
    RunError,
    RunResult,
    software_versions,
)
from pipeline.storage import (
    DEFAULT_BATCH_ROOT,
    DEFAULT_DB_PATH,
    _to_jsonable,
    init_db,
    index_result,
    new_batch_dir,
    sha256_of,
    write_batch,
)


# ---------------------------------------------------------------------------
# State
# ---------------------------------------------------------------------------

# Set in main(); the UI uploads land here, results too.
BATCH_ROOT: Path = DEFAULT_BATCH_ROOT
DB_PATH: Path = DEFAULT_DB_PATH

# Running batches keyed by batch_id. Each entry holds an asyncio.Queue that
# emits SSE events as the worker thread finishes images. Workers run on a
# threadpool so the FastAPI loop stays responsive.
_BATCH_STATE: dict[str, dict] = {}
_BATCH_LOCK = threading.Lock()


def _utcnow_iso() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


# ---------------------------------------------------------------------------
# FastAPI app
# ---------------------------------------------------------------------------

app = FastAPI(title="Receipt Batch Runner")


@app.get("/api/pipelines")
async def api_pipelines() -> JSONResponse:
    return JSONResponse({
        name: {
            "label": p.label,
            "produces": p.produces,
            "engine_version": p.engine_version,
        }
        for name, p in PIPELINES.items()
    })


@app.post("/api/batch")
async def api_batch_start(
    pipeline: str = Form(...),
    images: list[UploadFile] = File(...),
) -> JSONResponse:
    try:
        spec = get_pipeline(pipeline)
    except KeyError as exc:
        raise HTTPException(400, str(exc))
    if not images:
        raise HTTPException(400, "no images uploaded")

    batch_id = uuid.uuid4().hex[:12]
    batch_dir = new_batch_dir(BATCH_ROOT, pipeline)
    images_dir = batch_dir / "images"
    images_dir.mkdir(parents=True, exist_ok=True)

    saved: list[Path] = []
    for uf in images:
        # Defensive: strip path components from client-supplied filename.
        fname = Path(uf.filename or "upload").name
        dest = images_dir / fname
        # Avoid collisions if user uploads two files with the same name
        i = 1
        while dest.exists():
            dest = images_dir / f"{dest.stem}-{i}{dest.suffix}"
            i += 1
        with dest.open("wb") as f:
            f.write(await uf.read())
        saved.append(dest)

    started = _utcnow_iso()
    queue: asyncio.Queue = asyncio.Queue()
    loop = asyncio.get_running_loop()

    with _BATCH_LOCK:
        _BATCH_STATE[batch_id] = {
            "queue": queue,
            "loop": loop,
            "batch_dir": batch_dir,
            "pipeline": pipeline,
            "started_at": started,
            "images": saved,
            "results": [],
            "errors": [],
            "finished": False,
        }

    # Worker thread: runs the pipeline sequentially and pushes events.
    threading.Thread(
        target=_worker, args=(batch_id,), name=f"batch-{batch_id}", daemon=True
    ).start()

    return JSONResponse({
        "batch_id": batch_id,
        "batch_dir": batch_dir.name,
        "pipeline": pipeline,
        "n_images": len(saved),
        "started_at": started,
    })


@app.get("/api/batch/{batch_id}/stream")
async def api_batch_stream(batch_id: str) -> StreamingResponse:
    state = _BATCH_STATE.get(batch_id)
    if state is None:
        raise HTTPException(404, "no such batch")
    queue: asyncio.Queue = state["queue"]

    async def event_stream():
        while True:
            ev = await queue.get()
            if ev is None:
                break
            yield f"data: {json.dumps(ev, ensure_ascii=False)}\n\n"

    return StreamingResponse(event_stream(), media_type="text/event-stream", headers={
        "Cache-Control": "no-store",
        "X-Accel-Buffering": "no",
    })


@app.get("/api/batch/{batch_id}")
async def api_batch_get(batch_id: str) -> JSONResponse:
    state = _BATCH_STATE.get(batch_id)
    if state is None:
        raise HTTPException(404, "no such batch")
    return JSONResponse({
        "batch_id": batch_id,
        "batch_dir": state["batch_dir"].name,
        "pipeline": state["pipeline"],
        "started_at": state["started_at"],
        "n_images": len(state["images"]),
        "n_done": len(state["results"]) + len(state["errors"]),
        "results": [_to_jsonable(r) for r in state["results"]],
        "errors": [_to_jsonable(e) for e in state["errors"]],
        "finished": state["finished"],
    })


@app.get("/api/batch/{batch_id}/image/{filename}")
async def api_batch_image(batch_id: str, filename: str) -> FileResponse:
    state = _BATCH_STATE.get(batch_id)
    if state is not None:
        d = state["batch_dir"] / "images"
    else:
        # Fall back to historical batches by name
        d = BATCH_ROOT / batch_id / "images"
    f = d / Path(filename).name
    if not f.is_file():
        raise HTTPException(404, "image not found")
    return FileResponse(f)


@app.get("/api/runs")
async def api_runs() -> JSONResponse:
    if not BATCH_ROOT.is_dir():
        return JSONResponse([])
    runs = []
    for d in sorted(BATCH_ROOT.iterdir(), reverse=True):
        if not d.is_dir():
            continue
        m = d / "manifest.json"
        if not m.is_file():
            continue
        try:
            manifest = json.loads(m.read_text())
        except json.JSONDecodeError:
            continue
        runs.append({
            "name": d.name,
            "pipeline": manifest.get("pipeline", ""),
            "started_at": manifest.get("started_at", ""),
            "finished_at": manifest.get("finished_at", ""),
            "n_images": manifest.get("n_images", 0),
            "n_succeeded": manifest.get("n_succeeded", 0),
            "n_failed": manifest.get("n_failed", 0),
        })
    return JSONResponse(runs)


@app.get("/api/run/{name}")
async def api_run_load(name: str) -> JSONResponse:
    d = BATCH_ROOT / Path(name).name
    if not d.is_dir():
        raise HTTPException(404, "run not found")
    results = []
    errors = []
    if (d / "results.jsonl").is_file():
        for line in (d / "results.jsonl").read_text().splitlines():
            if line.strip():
                try:
                    results.append(json.loads(line))
                except json.JSONDecodeError:
                    pass
    if (d / "errors.jsonl").is_file():
        for line in (d / "errors.jsonl").read_text().splitlines():
            if line.strip():
                try:
                    errors.append(json.loads(line))
                except json.JSONDecodeError:
                    pass
    manifest = {}
    if (d / "manifest.json").is_file():
        try:
            manifest = json.loads((d / "manifest.json").read_text())
        except json.JSONDecodeError:
            pass
    return JSONResponse({
        "name": d.name,
        "manifest": manifest,
        "results": results,
        "errors": errors,
    })


# ---------------------------------------------------------------------------
# Worker
# ---------------------------------------------------------------------------

def _emit(batch_id: str, event: dict) -> None:
    """Push an SSE event from the worker thread into the asyncio queue."""
    state = _BATCH_STATE.get(batch_id)
    if state is None:
        return
    state["loop"].call_soon_threadsafe(state["queue"].put_nowait, event)


def _worker(batch_id: str) -> None:
    """Run the batch sequentially; emit SSE events; persist on completion."""
    state = _BATCH_STATE[batch_id]
    pipeline = state["pipeline"]
    images: list[Path] = state["images"]
    total = len(images)

    _emit(batch_id, {"type": "start", "n_images": total, "pipeline": pipeline})

    runner = PipelineRunner()
    for i, img in enumerate(images, 1):
        _emit(batch_id, {"type": "image_start", "i": i, "total": total, "image": img.name})
        out = runner.process(img, pipeline)
        if isinstance(out, RunError):
            state["errors"].append(out)
            _emit(batch_id, {
                "type": "image_error",
                "i": i, "total": total, "image": img.name,
                "error": out.error,
            })
        else:
            state["results"].append(out)
            store = ""
            if isinstance(out.receipt_json, dict):
                s = out.receipt_json.get("store")
                if isinstance(s, dict):
                    store = s.get("name", "")
            _emit(batch_id, {
                "type": "image_done",
                "i": i, "total": total, "image": img.name,
                "latency_ms": out.latency_ms,
                "store": store,
                "result": _to_jsonable(out),
            })

    finished = _utcnow_iso()
    write_batch(
        batch_dir=state["batch_dir"],
        pipeline_name=pipeline,
        started_at=state["started_at"],
        finished_at=finished,
        results=[_to_jsonable(r) for r in state["results"]],
        errors=[_to_jsonable(e) for e in state["errors"]],
        software_versions=software_versions(),
    )

    # Index into SQLite (best-effort; surface error but never fail batch)
    indexed = 0
    try:
        conn = init_db(DB_PATH)
        for r in state["results"]:
            r_dict = _to_jsonable(r)
            if index_result(conn, r_dict):
                indexed += 1
        conn.close()
    except Exception as exc:
        _emit(batch_id, {"type": "index_error", "error": str(exc)[:200]})

    state["finished"] = True
    _emit(batch_id, {
        "type": "done",
        "batch_dir": state["batch_dir"].name,
        "finished_at": finished,
        "n_ok": len(state["results"]),
        "n_failed": len(state["errors"]),
        "n_indexed": indexed,
    })
    # Sentinel to end the SSE stream
    state["loop"].call_soon_threadsafe(state["queue"].put_nowait, None)


# ---------------------------------------------------------------------------
# HTML
# ---------------------------------------------------------------------------

@app.get("/", response_class=HTMLResponse)
async def index() -> HTMLResponse:
    return HTMLResponse(_HTML)


_HTML = r"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8" />
<title>Receipt Batch Runner</title>
<meta name="viewport" content="width=device-width, initial-scale=1" />
<script src="https://cdn.tailwindcss.com"></script>
<style>
  body { font-family: 'Inter', system-ui, sans-serif; }
  .dropzone-active { background: rgba(45, 212, 191, 0.08); border-color: #2dd4bf; }
  pre { white-space: pre-wrap; word-break: break-all; }
  .status-badge { font-size: 10px; font-weight: 700; padding: 2px 8px; border-radius: 99px; text-transform: uppercase; letter-spacing: 0.5px; }
  .status-queued  { background: #1f2937; color: #9ca3af; }
  .status-running { background: #1e3a8a; color: #93c5fd; }
  .status-done    { background: #064e3b; color: #34d399; }
  .status-error   { background: #7f1d1d; color: #fca5a5; }
  .scroll::-webkit-scrollbar { width: 8px; }
  .scroll::-webkit-scrollbar-thumb { background: #374151; border-radius: 4px; }
</style>
</head>
<body class="bg-gray-950 text-gray-100 min-h-screen">

<header class="border-b border-gray-800 px-6 py-3 flex items-center gap-4 sticky top-0 bg-gray-950/95 backdrop-blur z-10">
  <h1 class="text-xl font-bold">🧾 Receipt Batch Runner</h1>
  <span class="text-xs text-gray-500" id="header-stats">— ready</span>
  <div class="flex-1"></div>
  <select id="pipeline-picker" class="bg-gray-900 border border-gray-700 rounded px-3 py-1.5 text-sm">
    <option>loading…</option>
  </select>
  <button id="run-btn" disabled class="bg-teal-600 hover:bg-teal-500 disabled:bg-gray-800 disabled:text-gray-500 px-4 py-1.5 rounded text-sm font-semibold">▶ Run</button>
</header>

<main class="grid grid-cols-12 gap-4 p-4">
  <!-- LEFT: queue / upload -->
  <section class="col-span-4 space-y-3">
    <div id="dropzone" class="border-2 border-dashed border-gray-700 rounded-xl p-8 text-center text-gray-400 text-sm cursor-pointer hover:bg-gray-900/50 transition">
      <div class="text-3xl mb-2">📥</div>
      <div class="font-medium text-gray-300">Drop receipt images here</div>
      <div class="text-xs text-gray-500 mt-1">or click to pick (jpg / png / webp)</div>
      <input id="file-input" type="file" multiple accept="image/*" class="hidden" />
    </div>
    <div id="queue" class="space-y-1.5 max-h-[calc(100vh-260px)] overflow-y-auto scroll"></div>
  </section>

  <!-- CENTER: active result -->
  <section class="col-span-5">
    <div id="active-card" class="rounded-xl border border-gray-800 bg-gray-900/40 p-4 min-h-[calc(100vh-110px)]">
      <div class="text-gray-500 text-sm" id="active-placeholder">
        Click a queue item to see its result here.
      </div>
      <div id="active-body" class="hidden">
        <div class="flex items-start gap-4 mb-4">
          <img id="active-img" class="rounded-lg max-w-[200px] max-h-[260px] border border-gray-800" alt=""/>
          <div class="flex-1 min-w-0">
            <h2 id="active-title" class="text-lg font-bold truncate"></h2>
            <p class="text-xs text-gray-500 mt-1"><span id="active-meta"></span></p>
            <p class="text-xs text-gray-500" id="active-pipeline"></p>
          </div>
        </div>
        <div class="flex gap-2 mb-2 text-xs">
          <button data-view="json" class="view-btn px-2.5 py-1 rounded bg-teal-700 text-white">Receipt JSON</button>
          <button data-view="markdown" class="view-btn px-2.5 py-1 rounded bg-gray-800 text-gray-300 hover:bg-gray-700">Markdown</button>
          <button data-view="raw" class="view-btn px-2.5 py-1 rounded bg-gray-800 text-gray-300 hover:bg-gray-700">Raw payload</button>
        </div>
        <pre id="active-view" class="bg-gray-950 border border-gray-800 rounded p-3 text-xs leading-snug max-h-[calc(100vh-410px)] overflow-y-auto scroll"></pre>
      </div>
    </div>
  </section>

  <!-- RIGHT: run history -->
  <section class="col-span-3 space-y-2">
    <div class="flex items-center justify-between px-2">
      <h2 class="text-sm font-bold uppercase tracking-wide text-gray-400">Past runs</h2>
      <button id="refresh-runs" class="text-xs text-teal-400 hover:text-teal-300">↻</button>
    </div>
    <div id="runs" class="space-y-1.5 max-h-[calc(100vh-140px)] overflow-y-auto scroll"></div>
  </section>
</main>

<script>
const dz = document.getElementById('dropzone');
const fileInput = document.getElementById('file-input');
const runBtn = document.getElementById('run-btn');
const picker = document.getElementById('pipeline-picker');
const queue = document.getElementById('queue');
const runs = document.getElementById('runs');
const headerStats = document.getElementById('header-stats');

let pending = [];          // File[] not yet sent
let currentBatchId = null;
let perImageResults = {};  // image filename → result/error
let activeKey = null;
let activeView = 'json';

// ───── pipelines ─────
async function loadPipelines() {
  const r = await fetch('/api/pipelines');
  const data = await r.json();
  picker.innerHTML = '';
  for (const [name, meta] of Object.entries(data)) {
    const opt = document.createElement('option');
    opt.value = name;
    opt.textContent = `${meta.label}`;
    picker.appendChild(opt);
  }
}
loadPipelines();

// ───── drop zone ─────
dz.addEventListener('click', () => fileInput.click());
['dragenter','dragover'].forEach(ev => dz.addEventListener(ev, e => { e.preventDefault(); dz.classList.add('dropzone-active'); }));
['dragleave','drop'].forEach(ev => dz.addEventListener(ev, e => { e.preventDefault(); dz.classList.remove('dropzone-active'); }));
dz.addEventListener('drop', e => addFiles(Array.from(e.dataTransfer.files)));
fileInput.addEventListener('change', e => addFiles(Array.from(e.target.files)));

function addFiles(files) {
  const imgs = files.filter(f => f.type.startsWith('image/'));
  pending = pending.concat(imgs);
  renderQueue();
  runBtn.disabled = pending.length === 0;
}

function renderQueue() {
  queue.innerHTML = '';
  // Pending uploads (not yet started)
  pending.forEach((f, i) => {
    const row = document.createElement('div');
    row.className = 'rounded border border-gray-800 bg-gray-900/40 px-3 py-2 text-sm flex items-center justify-between';
    row.innerHTML = `<span class="truncate flex-1 text-gray-300">${f.name}</span><span class="status-badge status-queued ml-2">queued</span>`;
    queue.appendChild(row);
  });
  // Past per-image results from the current batch
  for (const [name, info] of Object.entries(perImageResults)) {
    const row = document.createElement('div');
    const cls = info.kind === 'error' ? 'status-error' : 'status-done';
    const label = info.kind === 'error' ? 'error' : 'done';
    row.className = 'rounded border border-gray-800 bg-gray-900/40 px-3 py-2 text-sm flex items-center justify-between cursor-pointer hover:bg-gray-900/70';
    row.innerHTML = `<span class="truncate flex-1 text-gray-300">${name}</span><span class="status-badge ${cls} ml-2">${label}</span>`;
    row.addEventListener('click', () => showActive(name));
    queue.appendChild(row);
  }
}

// ───── run ─────
runBtn.addEventListener('click', startBatch);

async function startBatch() {
  if (!pending.length) return;
  const pipeline = picker.value;
  const fd = new FormData();
  fd.append('pipeline', pipeline);
  pending.forEach(f => fd.append('images', f));

  runBtn.disabled = true;
  headerStats.textContent = `Uploading ${pending.length} image(s)…`;
  const r = await fetch('/api/batch', { method: 'POST', body: fd });
  if (!r.ok) {
    const t = await r.text();
    headerStats.textContent = `Upload failed: ${t}`;
    runBtn.disabled = false;
    return;
  }
  const { batch_id } = await r.json();
  currentBatchId = batch_id;
  pending = [];
  perImageResults = {};
  renderQueue();
  streamBatch(batch_id);
}

function streamBatch(batchId) {
  const es = new EventSource(`/api/batch/${batchId}/stream`);
  let nDone = 0;
  let nTotal = 0;
  es.onmessage = (ev) => {
    const data = JSON.parse(ev.data);
    if (data.type === 'start') {
      nTotal = data.n_images;
      headerStats.textContent = `Running ${data.pipeline}: 0 / ${nTotal}`;
    } else if (data.type === 'image_start') {
      // mark in queue as running
      addRowState(data.image, 'running');
    } else if (data.type === 'image_done') {
      perImageResults[data.image] = { kind: 'ok', result: data.result };
      nDone += 1;
      headerStats.textContent = `Running: ${nDone} / ${nTotal} · last: ${data.image} (${data.latency_ms} ms)`;
      renderQueue();
      // Auto-show first result
      if (activeKey === null) showActive(data.image);
    } else if (data.type === 'image_error') {
      perImageResults[data.image] = { kind: 'error', error: data.error };
      nDone += 1;
      headerStats.textContent = `Running: ${nDone} / ${nTotal} · err: ${data.image}`;
      renderQueue();
    } else if (data.type === 'done') {
      headerStats.textContent = `Done — ${data.n_ok} ok, ${data.n_failed} failed · indexed ${data.n_indexed}`;
      runBtn.disabled = false;
      es.close();
      loadRuns();
    }
  };
  es.onerror = () => {
    headerStats.textContent = `Stream lost — check server logs`;
    runBtn.disabled = false;
    es.close();
  };
}

function addRowState(name, state) {
  // Just trigger a re-render; perImageResults doesn't track running explicitly.
  // We could append a transient row, but the queued→done transition is fast enough.
}

// ───── active card ─────
function showActive(name) {
  activeKey = name;
  const info = perImageResults[name];
  document.getElementById('active-placeholder').classList.add('hidden');
  document.getElementById('active-body').classList.remove('hidden');
  document.getElementById('active-title').textContent = name;
  if (currentBatchId) {
    document.getElementById('active-img').src = `/api/batch/${currentBatchId}/image/${encodeURIComponent(name)}`;
  }
  if (info.kind === 'error') {
    document.getElementById('active-meta').textContent = `ERROR`;
    document.getElementById('active-view').textContent = info.error;
    return;
  }
  const r = info.result;
  document.getElementById('active-meta').textContent = `${r.latency_ms} ms · sha ${(r.image_sha256||'').slice(0,12)}`;
  document.getElementById('active-pipeline').textContent = `Pipeline: ${r.pipeline}`;
  renderView();
}

function renderView() {
  const info = perImageResults[activeKey];
  if (!info || info.kind === 'error') return;
  const r = info.result;
  let content = '';
  if (activeView === 'json') {
    content = r.receipt_json ? JSON.stringify(r.receipt_json, null, 2) : '(no receipt_json)';
  } else if (activeView === 'markdown') {
    content = r.markdown || '(no markdown)';
  } else {
    content = JSON.stringify(r, null, 2);
  }
  document.getElementById('active-view').textContent = content;
}

document.querySelectorAll('.view-btn').forEach(btn => {
  btn.addEventListener('click', () => {
    activeView = btn.dataset.view;
    document.querySelectorAll('.view-btn').forEach(b => {
      b.className = b === btn
        ? 'view-btn px-2.5 py-1 rounded bg-teal-700 text-white'
        : 'view-btn px-2.5 py-1 rounded bg-gray-800 text-gray-300 hover:bg-gray-700';
    });
    renderView();
  });
});

// ───── past runs ─────
async function loadRuns() {
  const r = await fetch('/api/runs');
  const data = await r.json();
  runs.innerHTML = '';
  data.forEach(run => {
    const row = document.createElement('div');
    row.className = 'rounded border border-gray-800 bg-gray-900/40 px-3 py-2 text-xs hover:bg-gray-900/70 cursor-pointer';
    row.innerHTML = `
      <div class="font-medium text-gray-200 truncate" title="${run.name}">${run.pipeline}</div>
      <div class="text-gray-500 mt-0.5">${run.started_at?.slice(0,16) || ''}</div>
      <div class="text-gray-400 mt-0.5">${run.n_succeeded} ok · ${run.n_failed} err · ${run.n_images} total</div>
    `;
    row.addEventListener('click', () => loadRun(run.name));
    runs.appendChild(row);
  });
}
loadRuns();
document.getElementById('refresh-runs').addEventListener('click', loadRuns);

async function loadRun(name) {
  const r = await fetch(`/api/run/${encodeURIComponent(name)}`);
  const data = await r.json();
  perImageResults = {};
  pending = [];
  currentBatchId = name;  // for image fetching
  for (const res of data.results) {
    perImageResults[Path_basename(res.image)] = { kind: 'ok', result: res };
  }
  for (const e of data.errors) {
    perImageResults[Path_basename(e.image)] = { kind: 'error', error: e.error };
  }
  renderQueue();
  headerStats.textContent = `Viewing ${name} — ${data.results.length} ok, ${data.errors.length} failed`;
  // Show first
  const first = Object.keys(perImageResults)[0];
  if (first) showActive(first);
}

function Path_basename(p) {
  return (p || '').split('/').pop();
}
</script>

</body>
</html>"""


# ---------------------------------------------------------------------------
# Entrypoint
# ---------------------------------------------------------------------------

def main() -> None:
    p = argparse.ArgumentParser(description="Receipt Batch Runner")
    p.add_argument("--port", type=int, default=7862)
    p.add_argument("--host", default="127.0.0.1")
    p.add_argument("--batch-root", default=str(DEFAULT_BATCH_ROOT))
    p.add_argument("--db", default=str(DEFAULT_DB_PATH))
    args = p.parse_args()

    global BATCH_ROOT, DB_PATH
    BATCH_ROOT = Path(args.batch_root).expanduser().resolve()
    BATCH_ROOT.mkdir(parents=True, exist_ok=True)
    DB_PATH = Path(args.db).expanduser().resolve()
    DB_PATH.parent.mkdir(parents=True, exist_ok=True)

    print("=" * 56)
    print("  🧾 Receipt Batch Runner")
    print("=" * 56)
    print(f"  Batch root : {BATCH_ROOT}")
    print(f"  SQLite db  : {DB_PATH}")
    print(f"  Pipelines  : {len(PIPELINES)}")
    print(f"  URL        : http://{args.host}:{args.port}")
    print("=" * 56)

    uvicorn.run(app, host=args.host, port=args.port, log_level="info")


if __name__ == "__main__":
    main()
