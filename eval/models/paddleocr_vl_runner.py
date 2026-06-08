"""
PaddleOCRVLRunner — uses paddleocr.PaddleOCRVL for end-to-end OCR→markdown.

PaddleOCR-VL is a 0.9B VLM (ERNIE-4.5-VL backbone) that processes documents
and returns structured markdown output. Ships in paddleocr 3.x.

3.x API: PaddleOCRVL() then pipeline.predict(path) → list of results.
Each result is dict-like with key "markdown_texts" containing the markdown string.

Returns:
    {
        "raw_text": <markdown_text>,
        "markdown": <markdown_text>,
        "engine": "paddleocr-vl",
    }
"""
from __future__ import annotations

import gc
import tempfile
from pathlib import Path

from PIL import Image

from eval.models.base import ModelRunner


def _free_mps() -> None:
    gc.collect()
    try:
        import torch
        if torch.backends.mps.is_available():
            torch.mps.empty_cache()
        elif torch.cuda.is_available():
            torch.cuda.empty_cache()
    except Exception:
        pass


def _to_jsonable(obj, _depth: int = 0):
    """Recursively convert PaddleOCR result objects to JSON-serialisable primitives.

    Strips PIL images, numpy arrays (preserves shape only), and other non-serialisable
    leaves. Limits recursion to 8 levels to avoid runaway nesting.
    """
    if _depth > 8:
        return f"<truncated at depth {_depth}>"
    if obj is None or isinstance(obj, (bool, int, float, str)):
        return obj
    # PIL Image
    try:
        from PIL.Image import Image as _PILImage
        if isinstance(obj, _PILImage):
            return f"<PIL.Image {obj.mode} {obj.size[0]}x{obj.size[1]}>"
    except Exception:
        pass
    # numpy array
    try:
        import numpy as _np
        if isinstance(obj, _np.ndarray):
            return {"__ndarray__": True, "shape": list(obj.shape), "dtype": str(obj.dtype)}
        if isinstance(obj, (_np.floating, _np.integer)):
            return obj.item()
    except Exception:
        pass
    if isinstance(obj, dict):
        return {str(k): _to_jsonable(v, _depth + 1) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_to_jsonable(v, _depth + 1) for v in obj]
    # Last resort: stringify
    try:
        return str(obj)[:500]
    except Exception:
        return f"<{type(obj).__name__}>"


class PaddleOCRVLRunner(ModelRunner):
    model_id = "paddleocr-vl"

    def __init__(self) -> None:
        self._pipeline = None

    def _load(self) -> None:
        if self._pipeline is not None:
            return
        from paddleocr import PaddleOCRVL
        import os
        version = os.environ.get("PADDLEOCR_VL_VERSION", "v1.6")
        try:
            self._pipeline = PaddleOCRVL(pipeline_version=version)
        except Exception as exc:
            raise RuntimeError(f"PaddleOCRVL(pipeline_version={version!r}) instantiation failed: {exc}") from exc
        if self._pipeline is None:
            raise RuntimeError("PaddleOCRVL instantiation returned None")

    def extract(self, image: Image.Image) -> dict:
        self._load()

        # Save image to a temp jpg
        with tempfile.NamedTemporaryFile(suffix=".jpg", delete=False) as tmp:
            tmp_path = tmp.name
        try:
            image.convert("RGB").save(tmp_path, format="JPEG")
            results = list(self._pipeline.predict(tmp_path))
        finally:
            Path(tmp_path).unlink(missing_ok=True)

        # PaddleOCRVL result objects expose .markdown (dict), .json (dict), .html (str)
        markdown_text = ""
        html_text = ""
        layout_chunks: list = []
        for res in results:
            md_attr = getattr(res, "markdown", None)
            chunk = ""
            if isinstance(md_attr, dict):
                chunk = md_attr.get("markdown_texts", "") or ""
            elif isinstance(md_attr, str):
                chunk = md_attr
            if chunk:
                markdown_text = (markdown_text + "\n\n" + chunk).strip() if markdown_text else chunk

            html_attr = getattr(res, "html", None)
            if isinstance(html_attr, str) and html_attr.strip():
                html_text = (html_text + "\n\n" + html_attr).strip() if html_text else html_attr

            json_attr = getattr(res, "json", None)
            if isinstance(json_attr, dict):
                # PaddleOCR wraps as {"res": {...}}
                inner = json_attr.get("res", json_attr) if "res" in json_attr else json_attr
                layout_chunks.append(_to_jsonable(inner))

        layout_json = layout_chunks[0] if len(layout_chunks) == 1 else (layout_chunks or None)

        return {
            "raw_text": markdown_text,
            "markdown": markdown_text,
            "html": html_text,
            "layout_json": layout_json,
            "engine": "paddleocr-vl",
        }

    def unload(self) -> None:
        del self._pipeline
        self._pipeline = None
        _free_mps()
