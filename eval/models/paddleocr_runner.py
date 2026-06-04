"""
PaddleOCRRunner — uses paddleocr.PaddleOCR for raw OCR extraction.

Updated for paddleocr 3.x (PP-OCRv5 default).
3.x API: PaddleOCR(lang='en') then ocr.predict(path) → list of OCRResult.
OCRResult is dict-like with keys: dt_polys, rec_texts, rec_scores, rec_boxes.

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


class PaddleOCRRunner(ModelRunner):
    model_id = "paddleocr"

    def __init__(self) -> None:
        self._ocr = None

    def _load(self) -> None:
        if self._ocr is not None:
            return
        from paddleocr import PaddleOCR
        try:
            # 3.x: show_log removed; use_angle_cls removed (handled internally)
            self._ocr = PaddleOCR(lang='en')
        except TypeError:
            # Fallback: older signature
            self._ocr = PaddleOCR(use_angle_cls=True, lang='en', show_log=False)
        if self._ocr is None:
            raise RuntimeError("PaddleOCR instantiation returned None")

    def extract(self, image: Image.Image) -> dict:
        self._load()

        W, H = image.size

        # Save to a temp file
        with tempfile.NamedTemporaryFile(suffix=".jpg", delete=False) as tmp:
            tmp_path = tmp.name
        try:
            image.convert("RGB").save(tmp_path, format="JPEG")
            # 3.x: predict() returns list[OCRResult]; each result is dict-like
            results = self._ocr.predict(tmp_path)
        finally:
            Path(tmp_path).unlink(missing_ok=True)

        words: list[str] = []
        boxes: list[list[int]] = []

        if results:
            for res in results:
                # OCRResult keys: dt_polys, rec_texts, rec_scores, rec_boxes
                rec_texts = res.get("rec_texts") if hasattr(res, "get") else getattr(res, "rec_texts", None)
                rec_scores = res.get("rec_scores") if hasattr(res, "get") else getattr(res, "rec_scores", None)
                rec_boxes = res.get("rec_boxes") if hasattr(res, "get") else getattr(res, "rec_boxes", None)
                dt_polys = res.get("dt_polys") if hasattr(res, "get") else getattr(res, "dt_polys", None)

                if not rec_texts:
                    continue

                for i, text in enumerate(rec_texts):
                    score = rec_scores[i] if rec_scores is not None and i < len(rec_scores) else 1.0
                    if score < 0.4:
                        continue

                    # Prefer rec_boxes (flat [x0,y0,x1,y1]); fall back to dt_polys
                    if rec_boxes is not None and i < len(rec_boxes):
                        b = rec_boxes[i]
                        try:
                            x0, y0, x1, y1 = float(b[0]), float(b[1]), float(b[2]), float(b[3])
                        except (IndexError, TypeError):
                            x0 = y0 = x1 = y1 = 0
                    elif dt_polys is not None and i < len(dt_polys):
                        poly = dt_polys[i]
                        xs = [p[0] for p in poly]
                        ys = [p[1] for p in poly]
                        x0, y0, x1, y1 = min(xs), min(ys), max(xs), max(ys)
                    else:
                        x0 = y0 = x1 = y1 = 0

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
            "engine": "paddleocr-ppocrv5",
        }

    def unload(self) -> None:
        del self._ocr
        self._ocr = None
        _free_mps()
