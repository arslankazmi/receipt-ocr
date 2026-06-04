"""
EasyOCRRunner — uses easyocr.Reader(['en']) for raw OCR extraction.

Returns normalized bboxes on 0-1000 scale plus raw_text joined by newlines.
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


class EasyOCRRunner(ModelRunner):
    model_id = "easyocr"

    def __init__(self) -> None:
        self._reader = None

    def _load(self) -> None:
        if self._reader is not None:
            return
        import easyocr
        self._reader = easyocr.Reader(['en'], gpu=False, verbose=False)

    def extract(self, image: Image.Image) -> dict:
        self._load()

        W, H = image.size

        # Save to a temp file — EasyOCR's readtext works best with a path
        with tempfile.NamedTemporaryFile(suffix=".jpg", delete=False) as tmp:
            tmp_path = tmp.name
        try:
            image.convert("RGB").save(tmp_path, format="JPEG")
            results = self._reader.readtext(tmp_path)
        finally:
            Path(tmp_path).unlink(missing_ok=True)

        words: list[str] = []
        boxes: list[list[int]] = []

        for (bbox, text, conf) in results:
            if conf < 0.4:
                continue
            xs = [p[0] for p in bbox]
            ys = [p[1] for p in bbox]
            x0, y0, x1, y1 = min(xs), min(ys), max(xs), max(ys)
            boxes.append([
                max(0, min(1000, int(x0 / W * 1000))),
                max(0, min(1000, int(y0 / H * 1000))),
                max(0, min(1000, int(x1 / W * 1000))),
                max(0, min(1000, int(y1 / H * 1000))),
            ])
            words.append(text)

        return {
            "raw_text": "\n".join(words),
            "words": words,
            "boxes": boxes,
            "engine": "easyocr",
        }

    def unload(self) -> None:
        del self._reader
        self._reader = None
        _free_mps()
