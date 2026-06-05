"""Pipeline runner — one image × one pipeline = one ``RunResult``.

This module is the *only* place that knows how to:

  • Convert ``(image, pipeline_name)`` → a structured result by dispatching
    through ``comparator.app._run_one_model()``.
  • Hash images for SQLite dedup.
  • Iterate a folder of images and produce a batch's worth of results.

It does NOT know about FastAPI, SSE, the CLI, or the UI — those live one layer
up. The runner is the universal interface paperless-ngx, the future expense
tracker, ad-hoc scripts, and the batch_runner web app all share.
"""
from __future__ import annotations

import os
import sys
import time
import traceback
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Callable, Iterable, Iterator

from pipeline.pipelines import PIPELINES, PipelineSpec, get as get_pipeline
from pipeline.storage import sha256_of


IMAGE_SUFFIXES = {".jpg", ".jpeg", ".png", ".webp", ".bmp", ".tif", ".tiff", ".pdf"}


def _utcnow_iso() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


# ---------------------------------------------------------------------------
# Result types
# ---------------------------------------------------------------------------

@dataclass
class RunResult:
    """One image processed by one pipeline. Serializable to JSONL via storage._to_jsonable."""
    image: str
    image_sha256: str
    pipeline: str
    extracted_at: str
    latency_ms: int
    markdown: str | None = None
    receipt_json: dict | None = None
    extras: dict = field(default_factory=dict)

    @property
    def ok(self) -> bool:
        return self.receipt_json is not None or bool(self.markdown)


@dataclass
class RunError:
    """One image that failed to process. The runner never raises; failures land here."""
    image: str
    image_sha256: str | None
    pipeline: str
    extracted_at: str
    error: str
    traceback: str | None = None


# ---------------------------------------------------------------------------
# Single-image runner
# ---------------------------------------------------------------------------

class PipelineRunner:
    """Stateless adapter over comparator.app._run_one_model().

    Re-imports the comparator on construction so the model dispatcher and all
    its wired engines are available. We never call comparator's CLI / FastAPI
    layers — just the pure ``_run_one_model`` function.
    """

    def __init__(self) -> None:
        # Lazy import to avoid pulling FastAPI when only the storage layer is used.
        from comparator import app as comparator_app
        self._comparator = comparator_app
        # Same nuance as eval/benchmark.py: keep models warm across consecutive calls.
        # Caller is responsible for resetting if they want a clean slate.
        comparator_app.UNLOAD_AFTER_USE = False
        # The annotator module is what holds CLAUDE_PATH etc. — boot it the same
        # way the comparator main() does. Safe to call once per process.
        self._ensure_annotator_state()

    @staticmethod
    def _ensure_annotator_state() -> None:
        """Initialise the annotator-module globals that comparator imports from.

        Mirrors the logic in comparator/app.py:main() so we don't need to actually
        run uvicorn to get CLAUDE_PATH / OCR_ENABLED etc populated.
        """
        import shutil
        from annotator import app as annotator_mod
        if getattr(annotator_mod, "CLAUDE_PATH", None) is None:
            annotator_mod.CLAUDE_PATH = shutil.which("claude")

    def process(self, image_path: Path, pipeline_name: str) -> RunResult | RunError:
        """Process one image. Never raises — failures return a ``RunError``."""
        spec = get_pipeline(pipeline_name)
        started = _utcnow_iso()
        t0 = time.monotonic()
        try:
            sha = sha256_of(image_path)
        except OSError as exc:
            return RunError(
                image=str(image_path),
                image_sha256=None,
                pipeline=pipeline_name,
                extracted_at=started,
                error=f"cannot read image: {exc}",
            )
        try:
            raw = self._comparator._run_one_model(image_path, spec.model_id)
        except Exception as exc:
            return RunError(
                image=str(image_path),
                image_sha256=sha,
                pipeline=pipeline_name,
                extracted_at=started,
                error=str(exc)[:500],
                traceback=traceback.format_exc()[-2000:],
            )
        latency_ms = int((time.monotonic() - t0) * 1000)

        if not isinstance(raw, dict):
            return RunError(
                image=str(image_path),
                image_sha256=sha,
                pipeline=pipeline_name,
                extracted_at=started,
                error=f"runner returned non-dict: {type(raw).__name__}",
            )

        # The comparator's _run_one_model returns {"ok": bool, "result": {...}, ...}
        # or sometimes a direct result dict. Normalise.
        payload = raw.get("result") if isinstance(raw.get("result"), dict) else raw

        markdown = (payload.get("markdown")
                    or payload.get("raw_text")
                    or payload.get("text"))
        receipt_json = payload.get("receipt_json") if isinstance(payload.get("receipt_json"), dict) else None
        # Fall back: if the model itself is a direct schema-emitter, the whole
        # payload IS the receipt_json (e.g. claude-haiku image→JSON).
        if receipt_json is None and spec.produces == "schema_json":
            # Heuristic: looks like a receipt dict if it has store/items/total
            if any(k in payload for k in ("store", "items", "total")):
                receipt_json = payload

        # Surface model-level errors that didn't raise.
        if raw.get("ok") is False:
            return RunError(
                image=str(image_path),
                image_sha256=sha,
                pipeline=pipeline_name,
                extracted_at=started,
                error=str(raw.get("error") or "unknown model error")[:500],
            )

        return RunResult(
            image=str(image_path),
            image_sha256=sha,
            pipeline=pipeline_name,
            extracted_at=started,
            latency_ms=latency_ms,
            markdown=markdown,
            receipt_json=receipt_json,
            extras={
                "receipt_json_error": payload.get("receipt_json_error"),
                "engine": payload.get("engine"),
            },
        )


# ---------------------------------------------------------------------------
# Folder / batch iteration
# ---------------------------------------------------------------------------

def discover_images(path: Path) -> list[Path]:
    """Find image files at ``path`` (single file or directory, non-recursive)."""
    if path.is_file():
        return [path] if path.suffix.lower() in IMAGE_SUFFIXES else []
    if path.is_dir():
        return sorted(
            p for p in path.iterdir()
            if p.is_file() and p.suffix.lower() in IMAGE_SUFFIXES and not p.name.startswith(".")
        )
    return []


def run_batch(
    images: Iterable[Path],
    pipeline_name: str,
    *,
    on_progress: Callable[[int, int, RunResult | RunError], None] | None = None,
) -> tuple[list[RunResult], list[RunError]]:
    """Run a pipeline over a sequence of images.

    Sequential by design — many of the wired engines (PaddleOCR-VL, Claude APIs,
    Ollama) are not concurrency-safe at the model level and would just queue up
    or rate-limit. The batch_runner web layer can run independent batches in
    parallel; within one batch we go in order.

    Calls ``on_progress(i, total, result)`` after each image so a caller can stream.
    Returns ``(results, errors)``.
    """
    runner = PipelineRunner()
    images = list(images)
    total = len(images)
    results: list[RunResult] = []
    errors: list[RunError] = []
    for i, img in enumerate(images, 1):
        out = runner.process(img, pipeline_name)
        if isinstance(out, RunError):
            errors.append(out)
        else:
            results.append(out)
        if on_progress is not None:
            on_progress(i, total, out)
    return results, errors


def software_versions() -> dict:
    """Capture the versions of the inference-relevant packages, for the manifest."""
    versions: dict = {}
    try:
        import paddleocr
        versions["paddleocr"] = getattr(paddleocr, "__version__", "unknown")
    except Exception:
        versions["paddleocr"] = "not installed"
    try:
        import anthropic
        versions["anthropic"] = getattr(anthropic, "__version__", "unknown")
    except Exception:
        versions["anthropic"] = "not installed"
    try:
        import easyocr
        versions["easyocr"] = getattr(easyocr, "__version__", "unknown")
    except Exception:
        versions["easyocr"] = "not installed"
    try:
        import subprocess
        sha = subprocess.check_output(
            ["git", "rev-parse", "--short", "HEAD"],
            stderr=subprocess.DEVNULL,
            text=True,
        ).strip()
        versions["git_sha"] = sha
    except Exception:
        pass
    versions["python"] = f"{sys.version_info.major}.{sys.version_info.minor}.{sys.version_info.micro}"
    versions["paddleocr_vl_version"] = os.environ.get("PADDLEOCR_VL_VERSION", "v1.6")
    return versions
