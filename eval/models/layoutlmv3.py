"""
LayoutLMv3Runner — uses jinhybr/OCR-LayoutLMv3 for receipt field extraction.

Pipeline:
  1. EasyOCR extracts words + bounding boxes from the image.
  2. LayoutLMv3 (token classification) predicts a label per token.
  3. Heuristics map predicted labels + text patterns to GroceryReceipt schema.
"""
from __future__ import annotations

import gc
import re
from pathlib import Path
from typing import TYPE_CHECKING

from PIL import Image

from eval.models.base import ModelRunner

if TYPE_CHECKING:
    pass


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


_HF_MODEL = "jinhybr/OCR-LayoutLMv3"

# Module-level EasyOCR reader (shared across instances, lazily initialised)
_easyocr_reader = None


def _get_easyocr_reader():
    global _easyocr_reader
    if _easyocr_reader is None:
        import easyocr
        _easyocr_reader = easyocr.Reader(["en"], gpu=False, verbose=False)
    return _easyocr_reader


def _normalize_bbox(box, img_width: int, img_height: int) -> list[int]:
    """Convert EasyOCR quad [[x0,y0],[x1,y1],[x2,y2],[x3,y3]] to LayoutLM [x0,y0,x1,y1] in 0-1000."""
    xs = [pt[0] for pt in box]
    ys = [pt[1] for pt in box]
    x0 = int(min(xs) / img_width * 1000)
    y0 = int(min(ys) / img_height * 1000)
    x1 = int(max(xs) / img_width * 1000)
    y1 = int(max(ys) / img_height * 1000)
    # Clamp to [0, 1000]
    x0, y0, x1, y1 = (max(0, min(1000, v)) for v in (x0, y0, x1, y1))
    # Ensure x1 >= x0, y1 >= y0
    x1 = max(x0, x1)
    y1 = max(y0, y1)
    return [x0, y0, x1, y1]


_MONEY_RE = re.compile(r"\d+[\.,]\d{2}")
_DATE_RE = re.compile(r"\d{4}-\d{2}-\d{2}|\d{1,2}[/\-]\d{1,2}[/\-]\d{2,4}")


def _to_float(text: str) -> float | None:
    cleaned = text.replace(",", ".")
    cleaned = re.sub(r"[^\d.]", "", cleaned)
    try:
        return float(cleaned)
    except (ValueError, TypeError):
        return None


class LayoutLMv3Runner(ModelRunner):
    model_id = "layoutlmv3-funsd"

    def __init__(self) -> None:
        self._processor = None
        self._model = None

    def _load(self) -> None:
        if self._model is not None:
            return
        from transformers import AutoModelForTokenClassification, AutoProcessor

        self._processor = AutoProcessor.from_pretrained(_HF_MODEL, apply_ocr=False)
        self._model = AutoModelForTokenClassification.from_pretrained(_HF_MODEL)
        self._model.eval()

    def extract(self, image: Image.Image) -> dict:
        """Run LayoutLMv3 token classification and map to receipt schema."""
        import torch

        self._load()

        empty: dict = {
            "store": {"name": ""},
            "date": "",
            "items": [],
            "total": 0.0,
            "currency": "GBP",
        }

        try:
            image_rgb = image.convert("RGB")
            img_width, img_height = image_rgb.size

            reader = _get_easyocr_reader()
            ocr_results = reader.readtext(
                image_rgb,
                detail=1,
                paragraph=False,
            )

            # Filter low-confidence results and build words + boxes
            words: list[str] = []
            boxes: list[list[int]] = []
            raw_boxes: list[list[int]] = []  # for heuristic line-grouping

            for (box, text, conf) in ocr_results:
                if conf < 0.4:
                    continue
                if not text.strip():
                    continue
                norm = _normalize_bbox(box, img_width, img_height)
                words.append(text)
                boxes.append(norm)
                raw_boxes.append(norm)

            if not words:
                return empty

            # Run LayoutLMv3
            encoding = self._processor(
                image_rgb,
                words,
                boxes=boxes,
                return_tensors="pt",
                truncation=True,
                padding="max_length",
            )

            with torch.no_grad():
                outputs = self._model(**encoding)

            predictions = outputs.logits.argmax(-1).squeeze().tolist()
            if isinstance(predictions, int):
                predictions = [predictions]

            id2label: dict[int, str] = self._model.config.id2label

            # Map subword predictions back to words using word_ids
            word_ids = encoding.word_ids(batch_index=0)
            word_labels: dict[int, str] = {}
            for token_idx, word_idx in enumerate(word_ids):
                if word_idx is None:
                    continue
                if word_idx not in word_labels:
                    label_id = predictions[token_idx] if token_idx < len(predictions) else 0
                    raw_label = id2label.get(label_id, "OTHER")
                    # Strip B-/I- prefixes (FUNSD uses B-HEADER, I-QUESTION, etc.)
                    label = raw_label.replace("B-", "").replace("I-", "").upper()
                    word_labels[word_idx] = label

            # ----------------------------------------------------------------
            # Heuristic extraction
            # ----------------------------------------------------------------
            store_name_parts: list[str] = []
            date_str: str = ""
            money_candidates: list[tuple[float, int]] = []  # (value, word_idx)

            for i, word in enumerate(words):
                label = word_labels.get(i, "OTHER")

                # Store name from HEADER-labelled tokens
                if label == "HEADER":
                    store_name_parts.append(word)

                # Date detection
                if not date_str and _DATE_RE.search(word):
                    date_str = word

                # Money detection
                if _MONEY_RE.search(word):
                    val = _to_float(word)
                    if val is not None:
                        money_candidates.append((val, i))

            store_name = " ".join(store_name_parts).strip()

            # Largest money value → total
            total_val = 0.0
            if money_candidates:
                total_val = max(v for v, _ in money_candidates)

            # Build line items: money values that are NOT the total,
            # paired with the nearest preceding non-money word on roughly the same line.
            items: list[dict] = []
            line_number = 1
            for val, idx in money_candidates:
                if val == total_val:
                    continue
                box_y_center = (raw_boxes[idx][1] + raw_boxes[idx][3]) / 2

                # Find nearest preceding non-money word on same line
                item_name = ""
                for j in range(idx - 1, -1, -1):
                    if _MONEY_RE.search(words[j]):
                        continue
                    prev_y = (raw_boxes[j][1] + raw_boxes[j][3]) / 2
                    if abs(prev_y - box_y_center) < 20:
                        item_name = words[j]
                        break

                items.append({
                    "line_number": line_number,
                    "name": item_name,
                    "quantity": 1.0,
                    "unit": "each",
                    "unit_price": val,
                    "total": val,
                })
                line_number += 1

            return {
                "store": {"name": store_name},
                "date": date_str,
                "items": items,
                "total": total_val,
                "currency": "GBP",
            }

        except Exception:
            return empty

    def unload(self) -> None:
        del self._model, self._processor
        self._model = self._processor = None
        _free_mps()
