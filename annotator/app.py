#!/usr/bin/env python3
"""Manual receipt annotation tool — FastAPI + embedded single-page UI.

Usage:
    python receipt-ocr/annotator/app.py \
        --raw-dir  /path/to/my-receipts/raw/ \
        --out-dir  /path/to/my-receipts/annotated/ \
        --schema   receipt-ocr/schema.json
"""

import argparse
import asyncio
import base64
import concurrent.futures
import json
import os
import re
import shutil
import subprocess
import threading
import time
import webbrowser
from datetime import datetime, timezone
from pathlib import Path
from threading import Timer
from typing import Optional

import jsonschema
import uvicorn
from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse, HTMLResponse, JSONResponse, Response
from pydantic import BaseModel

# ── Module-level state (populated at startup) ────────────────────────────────
RAW_DIR: Optional[Path] = None
OUT_DIR: Optional[Path] = None
SCHEMA: Optional[dict] = None
SCHEMA_JSON: str = ""
VALIDATOR: Optional[jsonschema.protocols.Validator] = None
CLAUDE_PATH: Optional[str] = None

annotated: dict[str, str] = {}       # original_filename -> new_filename
skipped: set[str] = set()
suggest_cache: dict[str, dict] = {}  # original_filename -> suggested annotation

OCR_ENABLED: bool = True
OCR_ENGINE: str = "easyocr"  # "easyocr" or "paddleocr"
_ocr_cache: dict[str, dict] = {}  # filename -> {words, boxes, text}
_ocr_reader = None
_paddle_ocr = None
_layoutlmv3_processor = None
_layoutlmv3_model = None

# HuggingFace runner cache for the unified /api/suggest-hf endpoint
_hf_runner_cache: dict[str, object] = {}

# Refiner LLM — small fast model that cleans a structured extractor's raw output
LLM_REFINER_DEFAULT: str = "none"  # "none" | "haiku" | "ollama"
OLLAMA_HOST: str = os.environ.get("OLLAMA_HOST", "http://127.0.0.1:11434")
OLLAMA_MODEL: str = os.environ.get("OLLAMA_MODEL", "llama3.2:latest")
HAIKU_MODEL: str = os.environ.get("HAIKU_MODEL", "claude-haiku-4-5")

# ── Warmup state ─────────────────────────────────────────────────────────────
WARMUP_PROFILE: str = "fast"  # "fast" | "full" | "none"
_warmup_state: dict[str, dict] = {}  # task_id -> {status, label, started, elapsed, error, size_mb}
_warmup_lock = threading.Lock()

# Allow-list mapping UI model_id -> dotted class path
_HF_MODEL_CLASSES: dict[str, str] = {
    "donut-cord":  "eval.models.donut_cord.DonutCordRunner",
    "qwen2vl":     "eval.models.qwen2vl.Qwen2VLRunner",
    "trocr":       "eval.models.trocr.TrOCRRunner",
    "layoutlmv3":  "eval.models.layoutlmv3.LayoutLMv3Runner",
}


# ── Helpers ──────────────────────────────────────────────────────────────────

def slugify(name: str) -> str:
    return re.sub(r"[^a-z0-9]+", "-", name.lower())[:20].strip("-")


def make_filename(date: str, store_name: str, total: float, existing: set[str]) -> str:
    total_str = f"{total:.2f}".replace(".", "-")
    base = f"{date}_{slugify(store_name)}_{total_str}.jpeg"
    if base not in existing:
        return base
    i = 2
    while True:
        candidate = f"{date}_{slugify(store_name)}_{total_str}-{i}.jpeg"
        if candidate not in existing:
            return candidate
        i += 1


def get_raw_images() -> list[str]:
    return sorted(
        f.name
        for f in RAW_DIR.iterdir()
        if f.is_file() and f.suffix.lower() in (".jpg", ".jpeg", ".png")
    )


def get_all_images() -> list[str]:
    raw = set(get_raw_images())
    result = list(get_raw_images())
    for orig in annotated:
        if orig not in raw:
            result.append(orig)
    return result


def load_existing() -> None:
    jsonl = OUT_DIR / "annotations.jsonl"
    if not jsonl.exists():
        return
    with jsonl.open() as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            try:
                rec = json.loads(line)
                orig = rec.get("_original_filename")
                img_path = rec.get("metadata", {}).get("image_path")
                if orig and img_path:
                    annotated[orig] = img_path
                if orig and rec.get("_auto_annotation"):
                    suggest_cache[orig] = rec["_auto_annotation"]
            except json.JSONDecodeError:
                pass


def get_store_names() -> list[str]:
    """Return unique store names from existing annotations (for autocomplete)."""
    names = set()
    jsonl = OUT_DIR / "annotations.jsonl"
    if not jsonl.exists():
        return list(COMMON_STORES)
    with jsonl.open() as f:
        for line in f:
            try:
                rec = json.loads(line.strip())
                name = rec.get("store", {}).get("name")
                if name:
                    names.add(name)
            except json.JSONDecodeError:
                pass
    return sorted(names | COMMON_STORES)


def get_item_names() -> list[str]:
    """Return unique item names from existing annotations (for autocomplete)."""
    names: set[str] = set()
    jsonl = OUT_DIR / "annotations.jsonl"
    if not jsonl.exists():
        return []
    with jsonl.open() as f:
        for line in f:
            try:
                rec = json.loads(line.strip())
                for item in rec.get("items", []):
                    n = item.get("name", "").strip()
                    if n:
                        names.add(n)
            except json.JSONDecodeError:
                pass
    return sorted(names)


COMMON_STORES = {
    "Tesco", "Sainsbury's", "Morrisons", "Asda", "Lidl", "Aldi",
    "Waitrose", "Co-op", "M&S Food", "Iceland", "Costco",
}


def parse_json_from_text(text: str) -> dict:
    text = text.strip()
    try:
        return json.loads(text)
    except json.JSONDecodeError:
        pass
    match = re.search(r"```(?:json)?\s*(\{.*?\})\s*```", text, re.DOTALL)
    if match:
        try:
            return json.loads(match.group(1))
        except json.JSONDecodeError:
            pass
    start, end = text.find("{"), text.rfind("}")
    if start >= 0 and end > start:
        try:
            return json.loads(text[start : end + 1])
        except json.JSONDecodeError:
            pass
    raise ValueError(f"No valid JSON found in response: {text[:300]}")


_thread_pool = concurrent.futures.ThreadPoolExecutor(max_workers=4)


def _get_ocr_reader():
    global _ocr_reader
    if _ocr_reader is None:
        import easyocr
        _ocr_reader = easyocr.Reader(['en'], gpu=False, verbose=False)
    return _ocr_reader


def _get_paddle_ocr():
    global _paddle_ocr
    if _paddle_ocr is None:
        from paddleocr import PaddleOCR
        # use_angle_cls=True handles rotated text; lang="en" works for English+digits
        _paddle_ocr = PaddleOCR(use_angle_cls=True, lang="en", show_log=False)
    return _paddle_ocr


def _extract_ocr_paddle(image_path: Path) -> dict:
    from PIL import Image
    ocr = _get_paddle_ocr()
    # PaddleOCR returns: [[ [bbox_points, (text, conf)], ... ]]
    results = ocr.ocr(str(image_path), cls=True)
    with Image.open(image_path) as img:
        W, H = img.size
    words, boxes, lines = [], [], []
    if results and results[0]:
        for line in results[0]:
            bbox, (text, conf) = line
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
            lines.append(text)
    return {"words": words, "boxes": boxes, "text": "\n".join(lines)}


def _extract_ocr_data(image_path: Path) -> dict:
    if OCR_ENGINE == "paddleocr":
        return _extract_ocr_paddle(image_path)
    # default: easyocr
    from PIL import Image
    reader = _get_ocr_reader()
    results = reader.readtext(str(image_path))
    with Image.open(image_path) as img:
        W, H = img.size
    words, boxes, lines = [], [], []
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
        lines.append(text)
    return {"words": words, "boxes": boxes, "text": "\n".join(lines)}


def _get_ocr_cached(image_path: Path) -> dict:
    name = image_path.name
    cached = _ocr_cache.get(name)
    if cached and cached.get("engine") == OCR_ENGINE:
        return cached
    data = _extract_ocr_data(image_path)
    data["engine"] = OCR_ENGINE
    _ocr_cache[name] = data
    return data


def _get_layoutlmv3():
    global _layoutlmv3_processor, _layoutlmv3_model
    if _layoutlmv3_model is None:
        from transformers import AutoProcessor, AutoModelForTokenClassification
        _layoutlmv3_processor = AutoProcessor.from_pretrained("jinhybr/OCR-LayoutLMv3", apply_ocr=False)
        _layoutlmv3_model = AutoModelForTokenClassification.from_pretrained("jinhybr/OCR-LayoutLMv3")
        _layoutlmv3_model.eval()
    return _layoutlmv3_processor, _layoutlmv3_model


def _sync_layoutlmv3_suggest(image_path: Path) -> dict:
    """Run LayoutLMv3 inference and build a heuristic receipt dict."""
    import re as _re
    try:
        from PIL import Image as _Image
        ocr_data = _get_ocr_cached(image_path)
        words = ocr_data["words"]
        boxes = ocr_data["boxes"]

        if not words:
            raise ValueError("No OCR words found")

        processor, model = _get_layoutlmv3()

        with _Image.open(image_path) as pil_img:
            pil_img = pil_img.convert("RGB")
            encoding = processor(
                pil_img, words, boxes=boxes,
                return_tensors="pt", truncation=True
            )

        import torch
        with torch.no_grad():
            outputs = model(**encoding)
        predictions = outputs.logits.argmax(-1).squeeze().tolist()
        if isinstance(predictions, int):
            predictions = [predictions]

        id2label = model.config.id2label

        # Map subword token predictions back to words
        token_ids = encoding["input_ids"].squeeze().tolist()
        word_ids = encoding.word_ids(batch_index=0)
        word_labels: dict[int, list[str]] = {}
        for token_idx, (word_id, pred) in enumerate(zip(word_ids, predictions)):
            if word_id is None:
                continue
            label = id2label.get(pred, "O")
            word_labels.setdefault(word_id, []).append(label)

        # Pick majority label per word (first occurrence wins ties)
        final_labels = []
        for i in range(len(words)):
            lbls = word_labels.get(i, ["O"])
            majority = max(set(lbls), key=lbls.count)
            final_labels.append(majority)

        # --- Heuristic extraction ---
        store_name = ""
        date_str = ""
        money_candidates: list[tuple[float, int]] = []  # (value, word_idx)
        items: list[tuple[str, float]] = []

        # Store name: first consecutive HEADER words
        header_words = []
        for i, (w, lbl) in enumerate(zip(words, final_labels)):
            if "HEADER" in lbl:
                header_words.append(w)
            elif header_words:
                break
        if header_words:
            store_name = " ".join(header_words)

        # Date and money from ANSWER-tagged words (and all words as fallback)
        date_pat = _re.compile(r'\d{1,2}[/\-]\d{1,2}[/\-]\d{2,4}|\d{4}-\d{2}-\d{2}')
        money_pat = _re.compile(r'\d+\.\d{2}')

        for i, (w, lbl) in enumerate(zip(words, final_labels)):
            if not date_str:
                m = date_pat.search(w)
                if m:
                    raw = m.group()
                    # Normalise to YYYY-MM-DD if possible
                    parts = _re.split(r'[/\-]', raw)
                    if len(parts) == 3:
                        if len(parts[0]) == 4:
                            date_str = f"{parts[0]}-{parts[1].zfill(2)}-{parts[2].zfill(2)}"
                        else:
                            date_str = f"{parts[2].zfill(4)}-{parts[1].zfill(2)}-{parts[0].zfill(2)}"
                    else:
                        date_str = raw
            m2 = money_pat.search(w)
            if m2:
                money_candidates.append((float(m2.group()), i))

        # Largest money value = total
        total_val = 0.0
        total_idx = -1
        if money_candidates:
            total_val, total_idx = max(money_candidates, key=lambda x: x[0])

        # Build items: pair each non-total money value with nearest preceding non-money word
        for val, idx in money_candidates:
            if idx == total_idx:
                continue
            # Find nearest preceding word that doesn't look like a price
            item_name = ""
            for j in range(idx - 1, -1, -1):
                if not money_pat.search(words[j]):
                    # Check if on the same "line" (y-center within 20/1000)
                    if boxes and idx < len(boxes) and j < len(boxes):
                        box_j = boxes[j]
                        box_i = boxes[idx]
                        y_j = (box_j[1] + box_j[3]) / 2
                        y_i = (box_i[1] + box_i[3]) / 2
                        if abs(y_j - y_i) <= 20:
                            item_name = words[j]
                    else:
                        item_name = words[j]
                    break
            if item_name:
                items.append((item_name, val))

        return {
            "store": {"name": store_name},
            "date": date_str or datetime.now(timezone.utc).strftime("%Y-%m-%d"),
            "items": [
                {"line_number": i + 1, "name": n, "quantity": 1, "unit": "each", "total": t}
                for i, (n, t) in enumerate(items)
            ] or [{"line_number": 1, "name": "Item", "quantity": 1, "unit": "each", "total": 0.0}],
            "total": total_val,
            "currency": "GBP",
        }
    except Exception:
        return {
            "store": {"name": ""},
            "date": datetime.now(timezone.utc).strftime("%Y-%m-%d"),
            "items": [{"line_number": 1, "name": "Item", "quantity": 1, "unit": "each", "total": 0.0}],
            "total": 0.0,
            "currency": "GBP",
        }


async def _run_layoutlmv3_suggest(image_path: Path) -> dict:
    loop = asyncio.get_event_loop()
    return await loop.run_in_executor(_thread_pool, _sync_layoutlmv3_suggest, image_path)


_CLAUDE_VARIANTS = {
    "sonnet": "claude-sonnet-4-5",
    "haiku": HAIKU_MODEL,  # claude-haiku-4-5 by default, overridable via env
}


def _sync_claude_suggest(image_path: Path, variant: str = "sonnet") -> dict:
    """Run claude CLI in a thread (mirrors the proven annotate_my_receipts.py approach)."""
    from io import BytesIO
    from PIL import Image

    if CLAUDE_PATH is None:
        raise RuntimeError("claude CLI not found on PATH — ensure 'claude' is in your PATH")

    claude_model = _CLAUDE_VARIANTS.get(variant, _CLAUDE_VARIANTS["sonnet"])

    # Resize image to max 1568px on longest side to avoid token limits
    with Image.open(image_path) as pil_img:
        pil_img = pil_img.convert("RGB")
        max_px = 800
        if max(pil_img.size) > max_px:
            ratio = max_px / max(pil_img.size)
            new_size = (int(pil_img.width * ratio), int(pil_img.height * ratio))
            pil_img = pil_img.resize(new_size, Image.LANCZOS)
        buf = BytesIO()
        pil_img.save(buf, format="JPEG", quality=85)
        img_b64 = base64.b64encode(buf.getvalue()).decode()
        media_type = "image/jpeg"

    compact_schema = (
        "Return JSON with these fields:\n"
        "- store.name (string, required)\n"
        "- store.branch (string or null)\n"
        "- date (YYYY-MM-DD, required)\n"
        "- time (HH:MM or null)\n"
        "- currency (3-letter ISO code, default GBP)\n"
        "- total (number, required)\n"
        "- subtotal (number or null)\n"
        "- items (array, required, min 1): each item has line_number (int), name (string), "
        "quantity (number), unit (one of: each/kg/lb/oz/g/L/mL/fl_oz/pack/bunch/other), "
        "total (number), unit_price (number or null)\n"
        "- payment.method (one of: card/cash/contactless/mobile_wallet/gift_card/other, or omit)"
    )
    prompt = (
        "Extract this receipt as JSON. "
        "Return JSON only — no markdown fences, no explanation.\n"
        "Rules:\n"
        "- date: YYYY-MM-DD (use today if not visible)\n"
        "- currency: GBP for UK receipts\n"
        "- quantity: default 1 if not shown\n"
        "- unit: default 'each' unless clearly weighted\n"
        "- items: include every line item with a price\n"
        f"{compact_schema}"
    )
    ocr_text = ""
    if OCR_ENABLED:
        try:
            ocr_text = _get_ocr_cached(image_path)["text"]
        except Exception:
            pass
    if ocr_text:
        prompt += f"\n\nRaw OCR text from this receipt (use as grounding — correct any misreads, especially for prices and numbers):\n{ocr_text[:2000]}"
    message = json.dumps({
        "role": "user",
        "content": [
            {"type": "image", "source": {"type": "base64", "media_type": media_type, "data": img_b64}},
            {"type": "text", "text": prompt},
        ],
    })

    result = subprocess.run(
        [CLAUDE_PATH, "--print", f"--model={claude_model}"],
        input=message,
        capture_output=True,
        text=True,
        timeout=120,
        env=os.environ.copy(),
    )

    if result.returncode != 0:
        err = (result.stderr.strip() or result.stdout.strip())[:400]
        raise RuntimeError(err or f"claude exited with code {result.returncode}")

    return parse_json_from_text(result.stdout)


async def _run_claude_suggest(image_path: Path, variant: str = "sonnet") -> dict:
    loop = asyncio.get_event_loop()
    return await loop.run_in_executor(_thread_pool, _sync_claude_suggest, image_path, variant)


# ── HuggingFace unified runner helpers ────────────────────────────────────────

def _get_hf_runner(model_id: str):
    """Lazy-load and cache a HuggingFace ModelRunner by model_id."""
    import importlib
    import sys as _sys
    from pathlib import Path as _Path

    if model_id not in _HF_MODEL_CLASSES:
        raise ValueError(f"Unknown HF model_id: {model_id!r}. Valid: {list(_HF_MODEL_CLASSES)}")

    if model_id in _hf_runner_cache:
        return _hf_runner_cache[model_id]

    # Ensure project root is on sys.path so eval.models.* resolves
    project_root = str(_Path(__file__).resolve().parent.parent)
    if project_root not in _sys.path:
        _sys.path.insert(0, project_root)

    dotpath = _HF_MODEL_CLASSES[model_id]
    module_path, class_name = dotpath.rsplit(".", 1)
    module = importlib.import_module(module_path)
    cls = getattr(module, class_name)
    runner = cls()
    _hf_runner_cache[model_id] = runner
    return runner


def _normalize_runner_output(raw: dict) -> dict:
    """Coerce any ModelRunner output dict to the annotator's GroceryReceipt shape."""
    import sys as _sys

    empty = {
        "store": {"name": ""},
        "date": "",
        "items": [],
        "total": 0.0,
        "currency": "GBP",
    }

    if not isinstance(raw, dict):
        return empty

    # --- store ---
    store_block = raw.get("store")
    if isinstance(store_block, dict):
        store_name = store_block.get("name") or ""
    else:
        # Flat key fallbacks (e.g. {"store_name": "X"})
        store_name = (
            raw.get("store_name")
            or raw.get("storename")
            or raw.get("merchant")
            or ""
        )
    store_name = str(store_name).strip() if store_name else ""

    # --- date ---
    date_val = raw.get("date") or ""
    if date_val == "1970-01-01":
        date_val = ""

    # --- currency ---
    currency = raw.get("currency") or "GBP"

    # --- total ---
    total_raw = raw.get("total")
    try:
        total = float(total_raw) if total_raw is not None else 0.0
    except (TypeError, ValueError):
        total = 0.0

    # --- items ---
    items_raw = raw.get("items") or []
    items = []
    for i, item in enumerate(items_raw):
        if not isinstance(item, dict):
            continue
        try:
            item_total = float(item.get("total") or item.get("price") or 0.0)
        except (TypeError, ValueError):
            item_total = 0.0
        try:
            qty = float(item.get("quantity") or item.get("qty") or item.get("count") or 1.0)
        except (TypeError, ValueError):
            qty = 1.0
        items.append({
            "line_number": item.get("line_number") or (i + 1),
            "name": str(item.get("name") or item.get("nm") or "").strip(),
            "quantity": qty,
            "unit": item.get("unit") or "each",
            "total": item_total,
        })

    return {
        "store": {"name": store_name},
        "date": str(date_val),
        "currency": str(currency),
        "total": total,
        "items": items,
    }


_REFINER_FEW_SHOT = (
    "EXAMPLE 1 — UK receipt (study the shape and rules — do NOT copy these values):\n"
    "RAW OCR TEXT:\n"
    "TESCO METRO\n47 King St, London W6\nVAT NO 220430231\n"
    "MILK 2PT          1.45\nSOURDOUGH         2.79\nBANANAS LOOSE     0.62\n"
    "SUBTOTAL          4.86\nTOTAL  GBP        4.86\n"
    "VISA 8429 *** APPROVED\n14/05/2026  18:42\n\n"
    "PARTIAL JSON:\n"
    '{"store":{"name":""},"date":"1970-01-01","items":'
    '[{"name":"MILK 2PT","total":1.45},{"name":"SOURDOUGH","total":2.79},'
    '{"name":"BANANAS LOOSE","total":0.62},{"name":"SUBTOTAL","total":4.86}],"total":4.86}\n\n'
    "CORRECT REFINED JSON:\n"
    '{"store":{"name":"Tesco Metro","branch":"47 King St, London W6"},'
    '"date":"2026-05-14","currency":"GBP","total":4.86,'
    '"items":[{"line_number":1,"name":"Milk 2pt","quantity":1,"unit":"each","total":1.45},'
    '{"line_number":2,"name":"Sourdough","quantity":1,"unit":"each","total":2.79},'
    '{"line_number":3,"name":"Bananas Loose","quantity":1,"unit":"each","total":0.62}]}\n'
    "Notes on Example 1: SUBTOTAL was DROPPED from items (it's not a product). "
    "Date 14/05/2026 was parsed as DD/MM/YYYY (UK store). "
    'Currency: OCR said "GBP" + £ context → output "GBP" (the ISO code, never the symbol).\n\n'
    "EXAMPLE 2 — Pakistani receipt (note the currency conversion):\n"
    "RAW OCR TEXT:\n"
    "IMTIAZ SUPER MARKET\nBahadurabad, Karachi\nNTN: 1234567\n"
    "PARLE-G BISCUITS    Rs 50.00\nTAPAL DANEDAR        Rs 380.00\n"
    "TOTAL                Rs 430.00\n02/06/2026  14:23\n\n"
    "PARTIAL JSON:\n"
    '{"store":{"name":""},"date":"","items":'
    '[{"name":"PARLE-G","total":50.0},{"name":"TAPAL DANEDAR","total":380.0}],"total":430.0}\n\n'
    "CORRECT REFINED JSON:\n"
    '{"store":{"name":"Imtiaz Super Market","branch":"Bahadurabad, Karachi"},'
    '"date":"2026-06-02","currency":"PKR","total":430.0,'
    '"items":[{"line_number":1,"name":"Parle-G Biscuits","quantity":1,"unit":"each","total":50.0},'
    '{"line_number":2,"name":"Tapal Danedar","quantity":1,"unit":"each","total":380.0}]}\n'
    "Notes on Example 2: OCR shows \"Rs\" — that is a SYMBOL, not the currency value. "
    'Output must be the ISO code "PKR" (Karachi → Pakistan → PKR; if it had been an Indian store it would be "INR"). '
    'NEVER write currency:"Rs" — that would be REJECTED. '
    "Date 02/06/2026 → DD/MM/YYYY → 2026-06-02 (PK uses DD/MM). NTN line was excluded from store.name.\n"
)

_CURRENCY_HINTS = (
    "currency MUST be a 3-letter ISO 4217 code in UPPERCASE (e.g. GBP, USD, EUR, PKR, MYR, INR, KRW). "
    "NEVER output the raw symbol or abbreviation you saw in OCR.\n"
    "    ✗ WRONG: \"Rs\", \"Rp\", \"RM\", \"$\", \"£\", \"€\", \"₨\", \"₩\", \"Dhs\"\n"
    "    ✓ RIGHT: \"PKR\", \"IDR\", \"MYR\", \"USD\", \"GBP\", \"EUR\", \"PKR\", \"KRW\", \"AED\"\n"
    "  Conversion table — if OCR shows symbol on the LEFT, you MUST output the ISO code on the RIGHT:\n"
    "      £ → GBP        $ → USD        € → EUR        ¥ (Japanese receipt) → JPY\n"
    "      ¥ (Chinese receipt) → CNY    ₩ → KRW        ₹ → INR        Rp → IDR\n"
    "      RM → MYR       ₨ → PKR or INR (see disambiguation)\n"
    "      د.إ or AED or Dhs → AED      ﷼ or SAR → SAR\n"
    "      C$ → CAD       A$ → AUD\n"
    "  Disambiguating ambiguous Rs / ₨ (could be PKR or INR):\n"
    "      • Store in Pakistan (Karachi, Lahore, Islamabad, Imtiaz, Metro Cash & Carry PK) → PKR\n"
    "      • Store in India (Mumbai, Delhi, Reliance, BigBasket, DMart) → INR\n"
    "  If NO currency hint is visible in OCR: infer from store header:\n"
    "      Tesco / Sainsbury's / Asda / Morrisons / Waitrose / M&S → GBP\n"
    "      Walmart / Target / Trader Joe's / Whole Foods → USD\n"
    "      Aldi (depends on country, default EUR unless UK/US store clearly)\n"
    "  If still unsure: default to \"GBP\"."
)


def _build_refiner_prompt(raw_extraction: dict, ocr_data, today_iso: str) -> str:
    if isinstance(ocr_data, dict):
        ocr_text = ocr_data.get("text", "")
        engine = ocr_data.get("engine", "?")
    else:
        ocr_text = str(ocr_data or "")
        engine = "?"
    header_hint = ""
    first_lines = [l for l in ocr_text.split("\n")[:5] if l.strip()]
    if first_lines:
        header_hint = "Header lines (likely store / address):\n" + "\n".join(f"  > {l}" for l in first_lines) + "\n\n"

    return (
        f"You are a receipt-JSON refiner. Today's date is {today_iso}.\n"
        "A structure-extraction model produced the PARTIAL JSON below. The OCR TEXT was extracted "
        f"by {engine} and is the AUTHORITATIVE GROUND TRUTH for store name, date, currency, prices, "
        "and item names. Trust OCR over the partial JSON whenever they disagree.\n\n"
        "RULES:\n"
        "  - store.name: read from the FIRST 1-3 OCR header lines. Title-case it. Don't include "
        "addresses, VAT numbers, or 'BRANCH:' prefixes in the name itself.\n"
        "  - store.branch: address or location if visible ('Bayswater', '47 King St'); else omit/null.\n"
        "  - date: convert to STRICT YYYY-MM-DD. OCR may show:\n"
        "      DD/MM/YYYY (UK/EU/PK default), DD-MM-YYYY, DD MMM YYYY ('14 May 2026'), MM/DD/YYYY (US).\n"
        "      Disambiguate UK vs US by store context (UK store → DD/MM; US store → MM/DD).\n"
        "      If partial JSON has '1970-01-01' or another sentinel, IGNORE it and re-read from OCR.\n"
        f"      If no date is visible in OCR, use today: {today_iso}.\n"
        f"  - currency: {_CURRENCY_HINTS}\n"
        "  - total: prefer the value next to 'TOTAL'/'GRAND TOTAL'/'AMOUNT DUE' in OCR. "
        "If OCR's total matches partial JSON's total, keep partial's value.\n"
        "  - items: keep partial JSON's items as your starting list. Fix OCR digit errors (O↔0, l↔1, "
        "S↔5, B↔8) by cross-checking each item's name and total against the OCR text.\n"
        "    Every item must have: line_number (1-indexed), name (title-case), quantity (default 1), "
        "unit (default 'each', or 'kg'/'g'/'L'/'mL'/'lb'/'oz' if a weight is shown), total (number).\n"
        "  - DROP non-product rows from items: subtotal, tax, VAT, service charge, tip, discount, "
        "change, total — these are not items.\n\n"
        "Return ONLY valid JSON in this exact shape — no markdown fences, no explanation, no preamble:\n"
        '{"store":{"name":"...","branch":"..."},"date":"YYYY-MM-DD","currency":"XXX",'
        '"total":0.0,"items":[{"line_number":1,"name":"...","quantity":1,"unit":"each","total":0.0}]}\n\n'
        + _REFINER_FEW_SHOT +
        "\n=== NOW REFINE THIS REAL RECEIPT ===\n\n"
        f"{header_hint}"
        f"FULL OCR TEXT (from {engine}):\n{ocr_text[:2500]}\n\n"
        f"PARTIAL JSON FROM MODEL:\n{json.dumps(raw_extraction, ensure_ascii=False)[:1800]}\n"
    )


def _refine_haiku(prompt: str) -> dict:
    if CLAUDE_PATH is None:
        raise RuntimeError("claude CLI not found on PATH")
    result = subprocess.run(
        [CLAUDE_PATH, "--print", f"--model={HAIKU_MODEL}"],
        input=prompt, capture_output=True, text=True, timeout=60,
        env=os.environ.copy(),
    )
    if result.returncode != 0:
        err = (result.stderr.strip() or result.stdout.strip())[:400]
        raise RuntimeError(err or f"haiku exited {result.returncode}")
    return parse_json_from_text(result.stdout)


_THINK_TAG_RE = re.compile(r"<think>.*?</think>\s*", re.DOTALL | re.IGNORECASE)
_THINKING_FAMILIES = ("qwen3", "deepseek-r1", "marco-o1", "qwq")


def _is_thinking_model(model_name: str) -> bool:
    name = model_name.lower()
    return any(fam in name for fam in _THINKING_FAMILIES)


def _ollama_call(prompt: str, force_json: bool, num_predict: int = 2048) -> str:
    """Single call to Ollama via /api/chat. Returns the assistant message string.

    Uses /api/chat (not /api/generate) so we can pass `think: false` at the top
    level — the documented way to disable reasoning for qwen3 / deepseek-r1 families.
    A larger num_ctx is also set so longer few-shot prompts don't truncate."""
    import urllib.request
    import urllib.error
    is_thinking = _is_thinking_model(OLLAMA_MODEL)
    body_dict = {
        "model": OLLAMA_MODEL,
        "messages": [
            {"role": "system", "content": "You output only valid JSON conforming to the user's schema. No prose, no markdown fences."},
            {"role": "user", "content": prompt},
        ],
        "stream": False,
        "keep_alive": "10m",
        "options": {
            "temperature": 0.1,
            "num_predict": num_predict,
            "num_ctx": 8192,  # ensure prompt + a generous reply fit
        },
    }
    if is_thinking:
        body_dict["think"] = False  # qwen3 / deepseek-r1 / qwq honour this
    if force_json:
        body_dict["format"] = "json"
    payload = json.dumps(body_dict).encode("utf-8")
    req = urllib.request.Request(
        f"{OLLAMA_HOST}/api/chat",
        data=payload,
        headers={"Content-Type": "application/json"},
    )
    try:
        with urllib.request.urlopen(req, timeout=240) as resp:
            body = json.loads(resp.read().decode("utf-8"))
    except urllib.error.URLError as e:
        raise RuntimeError(
            f"ollama unreachable at {OLLAMA_HOST} ({getattr(e, 'reason', e)}). "
            f"Start it: `ollama serve` and `ollama pull {OLLAMA_MODEL}`."
        )
    if body.get("error"):
        raise RuntimeError(f"ollama error: {body['error']}")
    return (body.get("message") or {}).get("content", "") or ""


def _compact_prompt(prompt: str) -> str:
    """Strip the second few-shot example and trim verbose currency hints so a small
    model has room to actually produce JSON. Use this as a fallback if the full
    prompt returned empty."""
    # Remove EXAMPLE 2 block (between 'EXAMPLE 2' and the next '===' divider)
    prompt = re.sub(r"\nEXAMPLE 2 —.*?(?=\n=== NOW)", "\n", prompt, flags=re.DOTALL)
    # Drop the ✗/✓ block and the disambiguation block from currency hints
    prompt = re.sub(r"    ✗ WRONG:.*?\n    ✓ RIGHT:.*?\n", "", prompt, flags=re.DOTALL)
    prompt = re.sub(r"  Disambiguating ambiguous Rs.*?(?=\n  )", "", prompt, flags=re.DOTALL)
    return prompt


def _refine_ollama(prompt: str) -> dict:
    """Robust Ollama refiner. Tries up to 4 strategies before giving up:
       1. Full prompt + format=json + think=false
       2. Full prompt without format=json (some thinking models hang under strict JSON)
       3. Compact prompt (drop Example 2 + condensed currency hints) + format=json
       4. Compact prompt without format=json
       Strips <think>...</think> tags from any response before parsing.
       Returns the first attempt that yields valid JSON."""
    attempts: list[tuple[str, bool, str]] = []  # (prompt, force_json, label)
    attempts.append((prompt, True, "full+json"))
    attempts.append((prompt, False, "full"))
    compact = _compact_prompt(prompt)
    if compact != prompt:
        attempts.append((compact, True, "compact+json"))
        attempts.append((compact, False, "compact"))

    last_raw = ""
    last_label = ""
    for p, force_json, label in attempts:
        try:
            raw = _ollama_call(p, force_json=force_json)
        except RuntimeError:
            continue
        cleaned = _THINK_TAG_RE.sub("", raw or "").strip()
        last_raw, last_label = cleaned, label
        if not cleaned:
            continue
        try:
            return parse_json_from_text(cleaned)
        except ValueError:
            continue

    snippet = (last_raw[:200] + "…") if last_raw else "(empty)"
    raise RuntimeError(
        f"ollama ({OLLAMA_MODEL}) returned no parseable JSON across "
        f"{len(attempts)} strategies. Last [{last_label}]: {snippet!r}. "
        f"Try `ollama pull qwen2.5:3b` or `ollama pull llama3.2:3b` for a non-thinking alternative."
    )


def _refine_with_llm(raw_extraction: dict, image_path: Path, refiner: str) -> dict:
    """Pipe a runner's raw output through a small LLM to fill gaps + clean."""
    refiner = (refiner or "none").lower()
    if refiner == "none":
        return raw_extraction
    ocr_data: dict = {"text": "", "words": [], "engine": "?"}
    try:
        if OCR_ENABLED:
            ocr_data = _get_ocr_cached(image_path) or ocr_data
    except Exception:
        pass
    today_iso = datetime.now(timezone.utc).date().isoformat()
    prompt = _build_refiner_prompt(raw_extraction, ocr_data, today_iso)
    try:
        if refiner == "haiku":
            return _refine_haiku(prompt)
        if refiner == "ollama":
            return _refine_ollama(prompt)
    except Exception as exc:
        import sys as _sys
        print(f"[refiner:{refiner}] failed: {exc}", file=_sys.stderr)
        # Tag the raw output so the UI can surface the failure
        raw_extraction.setdefault("_refiner_error", str(exc)[:200])
    return raw_extraction


def _sync_hf_suggest(model_id: str, image_path: Path, refiner: str = "none") -> dict:
    """Synchronous: load runner, run extract(), optionally refine via LLM, normalize output."""
    import sys as _sys

    try:
        from PIL import Image
        runner = _get_hf_runner(model_id)
        with Image.open(image_path) as img:
            img = img.convert("RGB")
            raw = runner.extract(img)
        if refiner and refiner != "none":
            raw = _refine_with_llm(raw, image_path, refiner)
        return _normalize_runner_output(raw)
    except Exception as exc:
        print(f"[suggest-hf] {model_id} (refiner={refiner}) failed: {exc}", file=_sys.stderr)
        return {
            "store": {"name": ""},
            "date": "",
            "items": [],
            "total": 0.0,
            "currency": "GBP",
        }


async def _run_hf_suggest(model_id: str, image_path: Path, refiner: str = "none") -> dict:
    loop = asyncio.get_event_loop()
    return await loop.run_in_executor(_thread_pool, _sync_hf_suggest, model_id, image_path, refiner)


# ── OCR → LLM direct extraction (no HF model in the middle) ──────────────────

def _build_ocr_extraction_prompt(ocr_data, today_iso: str) -> str:
    """Prompt for going straight from OCR text to GroceryReceipt JSON — no partial JSON to refine."""
    if isinstance(ocr_data, dict):
        ocr_text = ocr_data.get("text", "")
        engine = ocr_data.get("engine", "?")
    else:
        ocr_text = str(ocr_data or "")
        engine = "?"
    first_lines = [l for l in ocr_text.split("\n")[:5] if l.strip()]
    header_hint = ""
    if first_lines:
        header_hint = "Header lines (likely store / address):\n" + "\n".join(f"  > {l}" for l in first_lines) + "\n\n"
    return (
        f"You are a receipt-JSON extractor. Today's date is {today_iso}.\n"
        f"You will be given OCR TEXT extracted by {engine} from a grocery / retail receipt. "
        "Produce a clean JSON record describing what's on the receipt.\n\n"
        "RULES:\n"
        "  - store.name: read from the FIRST 1-3 OCR header lines. Title-case it. Don't include "
        "addresses, VAT numbers, or 'BRANCH:' prefixes in the name itself.\n"
        "  - store.branch: address or location if visible ('Bayswater', '47 King St'); else omit.\n"
        "  - date: STRICT YYYY-MM-DD. OCR may show:\n"
        "      DD/MM/YYYY (UK/EU/PK default), DD-MM-YYYY, DD MMM YYYY ('14 May 2026'), MM/DD/YYYY (US).\n"
        "      Disambiguate UK vs US by store context (UK store → DD/MM; US store → MM/DD).\n"
        f"      If no date is visible in OCR, use today: {today_iso}.\n"
        f"  - currency: {_CURRENCY_HINTS}\n"
        "  - total: the value next to 'TOTAL'/'GRAND TOTAL'/'AMOUNT DUE'.\n"
        "  - items: every product line (NOT subtotal, tax, VAT, service charge, tip, discount, "
        "change, total). For each: line_number (1-indexed), name (title-case), quantity (default 1), "
        "unit (default 'each', or 'kg'/'g'/'L'/'mL'/'lb'/'oz' if a weight is shown), total (number).\n"
        "  - Fix OCR digit errors (O↔0, l↔1, S↔5, B↔8) using context.\n\n"
        "Return ONLY valid JSON in this exact shape — no markdown fences, no explanation:\n"
        '{"store":{"name":"...","branch":"..."},"date":"YYYY-MM-DD","currency":"XXX",'
        '"total":0.0,"items":[{"line_number":1,"name":"...","quantity":1,"unit":"each","total":0.0}]}\n\n'
        + _REFINER_FEW_SHOT.replace("REFINED JSON:", "JSON:").replace("PARTIAL JSON:\n", "(no partial JSON for this example)\n")
        + "\n=== NOW EXTRACT FROM THIS RECEIPT ===\n\n"
        f"{header_hint}"
        f"FULL OCR TEXT (from {engine}):\n{ocr_text[:2800]}\n"
    )


def _sync_ocr_llm_suggest(image_path: Path, llm: str) -> dict:
    """Extract a receipt JSON directly from OCR text via a small LLM (no HF model used)."""
    import sys as _sys

    if not OCR_ENABLED:
        return {"store": {"name": ""}, "date": "", "items": [], "total": 0.0, "currency": "GBP",
                "_error": "OCR is disabled — start the annotator without --no-ocr to use OCR→LLM."}
    try:
        ocr_data = _get_ocr_cached(image_path)
    except Exception as exc:
        print(f"[suggest-ocr-llm] OCR failed: {exc}", file=_sys.stderr)
        return {"store": {"name": ""}, "date": "", "items": [], "total": 0.0, "currency": "GBP",
                "_error": f"OCR failed: {str(exc)[:160]}"}
    if not ocr_data.get("text"):
        return {"store": {"name": ""}, "date": "", "items": [], "total": 0.0, "currency": "GBP",
                "_error": "OCR returned no text — image may be too noisy or empty."}
    today_iso = datetime.now(timezone.utc).date().isoformat()
    prompt = _build_ocr_extraction_prompt(ocr_data, today_iso)
    try:
        if llm == "haiku":
            raw = _refine_haiku(prompt)
        elif llm == "ollama":
            raw = _refine_ollama(prompt)
        else:
            raise ValueError(f"Unknown LLM {llm!r} (expected 'haiku' or 'ollama')")
    except Exception as exc:
        print(f"[suggest-ocr-llm:{llm}] failed: {exc}", file=_sys.stderr)
        return {"store": {"name": ""}, "date": "", "items": [], "total": 0.0, "currency": "GBP",
                "_error": f"{llm} failed: {str(exc)[:200]}"}
    return _normalize_runner_output(raw)


async def _run_ocr_llm_suggest(image_path: Path, llm: str) -> dict:
    loop = asyncio.get_event_loop()
    return await loop.run_in_executor(_thread_pool, _sync_ocr_llm_suggest, image_path, llm)


def compute_diff(auto: dict, human: dict) -> list[str]:
    """Return list of dot-path fields where human differs from auto."""
    diffs = []
    for key in ("store.name", "date", "total", "currency"):
        parts = key.split(".")
        av = auto
        hv = human
        for p in parts:
            av = (av or {}).get(p)
            hv = (hv or {}).get(p)
        if str(av) != str(hv):
            diffs.append(key)
    auto_items = auto.get("items", [])
    human_items = human.get("items", [])
    for i, (ai, hi) in enumerate(zip(auto_items, human_items)):
        for field in ("name", "total", "quantity", "unit"):
            if str(ai.get(field)) != str(hi.get(field)):
                diffs.append(f"items[{i}].{field}")
    if len(auto_items) != len(human_items):
        diffs.append("items.count")
    return diffs


# ── Warmup helpers ───────────────────────────────────────────────────────────

def _set_warmup(task_id, status=None, error=None, label=None, size_mb=None):
    with _warmup_lock:
        s = _warmup_state.setdefault(task_id, {
            "status": "pending", "label": task_id,
            "started": None, "elapsed": 0, "error": None, "size_mb": None,
        })
        if label:
            s["label"] = label
        if size_mb is not None:
            s["size_mb"] = size_mb
        if status:
            if status == "loading" and s.get("started") is None:
                s["started"] = time.time()
            if status in ("ready", "error") and s.get("started"):
                s["elapsed"] = round(time.time() - s["started"], 1)
            s["status"] = status
        if error:
            s["error"] = str(error)[:200]


_EMBEDDING_HINTS = ("embed", "embedding", "bge-", "nomic-embed", "mxbai-embed")
_CLOUD_HINTS = (":cloud", "cloud:", "openai:", "anthropic:")


def _is_unusable_ollama(name: str) -> bool:
    n = name.lower()
    return any(h in n for h in _EMBEDDING_HINTS) or any(h in n for h in _CLOUD_HINTS)


def _detect_ollama_model() -> "str | None":
    """Pick a 2–4.5 GB chat/instruct model. Prefer non-thinking families since refiner
    output should be JSON-only (thinking models often hang under format=json)."""
    import urllib.request
    import urllib.error
    try:
        with urllib.request.urlopen(f"{OLLAMA_HOST}/api/tags", timeout=3) as resp:
            body = json.loads(resp.read().decode("utf-8"))
    except (urllib.error.URLError, TimeoutError, json.JSONDecodeError, OSError):
        return None
    models = body.get("models", [])

    in_range = []  # (size_gb, name) for 2-4.5 GB
    all_chat = []  # any usable chat model
    for m in models:
        size = m.get("size", 0)
        name = m.get("name") or m.get("model")
        if not name or _is_unusable_ollama(name):
            continue
        size_gb = size / (1024 ** 3)
        all_chat.append((size_gb, name))
        if 2.0 <= size_gb <= 4.5:
            in_range.append((size_gb, name))

    def _pick(pool):
        if not pool:
            return None
        # Sort: non-thinking first, then smallest size
        pool_sorted = sorted(pool, key=lambda x: (_is_thinking_model(x[1]), x[0]))
        return pool_sorted[0][1]

    return _pick(in_range) or _pick(all_chat)


def _warmup_worker():
    """Background thread — warm up models in order of priority."""
    global OLLAMA_MODEL

    # 1. Detect Ollama model
    _set_warmup("ollama-detect", label="Ollama model detection")
    _set_warmup("ollama-detect", status="loading")
    try:
        detected = _detect_ollama_model()
        if detected:
            OLLAMA_MODEL = detected
            _set_warmup("ollama-detect", status="ready", label=f"Ollama: {detected}")
        else:
            _set_warmup("ollama-detect", status="ready",
                        label=f"Ollama: default ({OLLAMA_MODEL}, not auto-detected)")
    except Exception as e:
        _set_warmup("ollama-detect", status="error", error=e)

    # 2. OCR reader
    if OCR_ENABLED and OCR_ENGINE == "easyocr":
        _set_warmup("easyocr", label="EasyOCR reader", size_mb=100)
        _set_warmup("easyocr", status="loading")
        try:
            _get_ocr_reader()
            _set_warmup("easyocr", status="ready")
        except Exception as e:
            _set_warmup("easyocr", status="error", error=e)
    elif OCR_ENABLED and OCR_ENGINE == "paddleocr":
        _set_warmup("paddleocr", label="PaddleOCR reader", size_mb=60)
        _set_warmup("paddleocr", status="loading")
        try:
            _get_paddle_ocr()
            _set_warmup("paddleocr", status="ready")
        except Exception as e:
            _set_warmup("paddleocr", status="error", error=e)

    if WARMUP_PROFILE == "none":
        return

    # 3. HF models — pick set based on profile
    if WARMUP_PROFILE == "fast":
        warmup_models = [
            ("donut-cord", "Donut (CORD-finetuned)", 800),
            ("layoutlmv3", "LayoutLMv3 (FUNSD-tuned)", 500),
        ]
    else:  # full
        warmup_models = [
            ("donut-cord", "Donut (CORD-finetuned)", 800),
            ("layoutlmv3", "LayoutLMv3 (FUNSD-tuned)", 500),
            ("trocr", "TrOCR (printed)", 600),
            ("qwen2vl", "Qwen2-VL 2B Instruct", 4500),
        ]

    for model_id, label, size_mb in warmup_models:
        _set_warmup(model_id, label=label, size_mb=size_mb)
        _set_warmup(model_id, status="loading")
        try:
            _get_hf_runner(model_id)
            # Force the runner's own lazy load by running on a 1×1 dummy image
            from PIL import Image
            dummy = Image.new("RGB", (224, 224), (255, 255, 255))
            try:
                runner = _hf_runner_cache.get(model_id)
                if runner is not None:
                    runner.extract(dummy)
            except Exception:
                # Some runners may fail on a blank image — weights still loaded
                pass
            _set_warmup(model_id, status="ready")
        except Exception as e:
            _set_warmup(model_id, status="error", error=e)


# ── FastAPI app ───────────────────────────────────────────────────────────────

app = FastAPI(title="Receipt Annotator")


@app.on_event("startup")
def _kickoff_warmup():
    t = threading.Thread(target=_warmup_worker, daemon=True, name="warmup-worker")
    t.start()


@app.get("/api/warmup-status")
def warmup_status():
    priority = {
        "ollama-detect": 0, "easyocr": 1, "paddleocr": 1,
        "donut-cord": 2, "layoutlmv3": 3, "trocr": 4, "qwen2vl": 5,
    }
    with _warmup_lock:
        items_with_keys = [(priority.get(k, 99), v) for k, v in _warmup_state.items()]
        all_done = (
            all(v["status"] in ("ready", "error") for v in _warmup_state.values())
            if _warmup_state else False
        )
    items_with_keys.sort(key=lambda x: x[0])
    return {
        "tasks": [v for _, v in items_with_keys],
        "all_done": all_done,
    }


@app.get("/")
def index():
    return HTMLResponse(HTML)


@app.get("/api/images")
def list_images():
    imgs = get_all_images()
    return [
        {
            "filename": f,
            "status": (
                "annotated" if f in annotated
                else "skipped" if f in skipped
                else "unannotated"
            ),
            "has_suggestion": f in suggest_cache,
        }
        for f in imgs
    ]


@app.get("/api/image/{filename:path}")
def get_image(filename: str):
    raw_path = RAW_DIR / filename
    if raw_path.exists():
        return FileResponse(str(raw_path))
    if filename in annotated:
        dst = OUT_DIR / annotated[filename]
        if dst.exists():
            return FileResponse(str(dst))
    raise HTTPException(404, "Image not found")


@app.get("/api/annotation/{filename:path}")
def get_annotation(filename: str):
    if filename not in annotated:
        return JSONResponse({})
    jsonl = OUT_DIR / "annotations.jsonl"
    if not jsonl.exists():
        return JSONResponse({})
    with jsonl.open() as f:
        for line in f:
            try:
                rec = json.loads(line.strip())
                if rec.get("_original_filename") == filename:
                    return JSONResponse(rec)
            except json.JSONDecodeError:
                pass
    return JSONResponse({})


_VALID_CLAUDE_VARIANTS = {"sonnet", "haiku"}


@app.get("/api/suggest/{filename:path}")
async def suggest_annotation(filename: str, variant: str = "sonnet"):
    if variant not in _VALID_CLAUDE_VARIANTS:
        raise HTTPException(400, detail=f"Unknown variant={variant!r}. Valid: {_VALID_CLAUDE_VARIANTS}")
    cache_key = f"{filename}::{variant}"
    if cache_key in suggest_cache:
        return JSONResponse(suggest_cache[cache_key])
    # Backward compat: if Sonnet was previously cached under the bare filename, honour it
    if variant == "sonnet" and filename in suggest_cache:
        return JSONResponse(suggest_cache[filename])
    raw_path = RAW_DIR / filename
    if not raw_path.exists() and filename in annotated:
        raw_path = OUT_DIR / annotated[filename]
    if not raw_path.exists():
        raise HTTPException(404, "Image not found")
    try:
        result = await _run_claude_suggest(raw_path, variant)
        suggest_cache[cache_key] = result
        if variant == "sonnet":
            suggest_cache[filename] = result  # keep legacy key for /api/images has_suggestion check
        return JSONResponse(result)
    except Exception as e:
        raise HTTPException(500, detail=str(e))


@app.get("/api/ocr/{filename:path}")
def get_ocr(filename: str):
    raw_path = RAW_DIR / filename
    if not raw_path.exists() and filename in annotated:
        raw_path = OUT_DIR / annotated[filename]
    if not raw_path.exists():
        raise HTTPException(404, "Image not found")
    if not OCR_ENABLED:
        return JSONResponse({"words": [], "boxes": [], "text": "", "disabled": True})
    try:
        data = _get_ocr_cached(raw_path)
        return JSONResponse(data)
    except Exception as e:
        raise HTTPException(500, detail=f"OCR failed: {e}")


_VALID_REFINERS = {"none", "haiku", "ollama"}


@app.get("/api/suggest-layoutlm/{filename:path}")
async def suggest_layoutlmv3(filename: str, refine: str = "none"):
    """Backward-compat wrapper — delegates to the unified HF endpoint."""
    raw_path = RAW_DIR / filename
    if not raw_path.exists() and filename in annotated:
        raw_path = OUT_DIR / annotated[filename]
    if not raw_path.exists():
        raise HTTPException(404, "Image not found")
    if refine not in _VALID_REFINERS:
        raise HTTPException(400, detail=f"Unknown refine={refine!r}. Valid: {_VALID_REFINERS}")
    result = await _run_hf_suggest("layoutlmv3", raw_path, refine)
    return JSONResponse(result)


@app.get("/api/suggest-hf/{model_id}/{filename:path}")
async def suggest_hf(model_id: str, filename: str, refine: str = "none"):
    """Unified HuggingFace model endpoint. model_id must be in _HF_MODEL_CLASSES.
    Optional ?refine={none|haiku|ollama} pipes raw extraction through a small LLM
    to fill blanks (store name, date) and clean OCR noise before returning."""
    if model_id not in _HF_MODEL_CLASSES:
        raise HTTPException(400, detail=f"Unknown model_id {model_id!r}. Valid: {list(_HF_MODEL_CLASSES)}")
    if refine not in _VALID_REFINERS:
        raise HTTPException(400, detail=f"Unknown refine={refine!r}. Valid: {_VALID_REFINERS}")
    raw_path = RAW_DIR / filename
    if not raw_path.exists() and filename in annotated:
        raw_path = OUT_DIR / annotated[filename]
    if not raw_path.exists():
        raise HTTPException(404, "Image not found")
    result = await _run_hf_suggest(model_id, raw_path, refine)
    return JSONResponse(result)


_VALID_OCR_LLMS = {"haiku", "ollama"}


@app.get("/api/suggest-ocr-llm/{llm}/{filename:path}")
async def suggest_ocr_llm(llm: str, filename: str):
    """OCR → LLM direct extraction. No HF model in the middle.
    EasyOCR/PaddleOCR runs, then the raw OCR text is handed to Claude Haiku or Ollama
    which produces the GroceryReceipt JSON in one shot."""
    if llm not in _VALID_OCR_LLMS:
        raise HTTPException(400, detail=f"Unknown llm={llm!r}. Valid: {_VALID_OCR_LLMS}")
    raw_path = RAW_DIR / filename
    if not raw_path.exists() and filename in annotated:
        raw_path = OUT_DIR / annotated[filename]
    if not raw_path.exists():
        raise HTTPException(404, "Image not found")
    result = await _run_ocr_llm_suggest(raw_path, llm)
    return JSONResponse(result)


@app.get("/api/autocomplete")
def autocomplete():
    return {"stores": get_store_names(), "items": get_item_names()}


class SaveRequest(BaseModel):
    filename: str
    annotation: dict
    auto_annotation: Optional[dict] = None


@app.post("/api/save")
def save_annotation(req: SaveRequest):
    filename = req.filename
    annotation = req.annotation

    try:
        VALIDATOR.validate(annotation)
    except jsonschema.ValidationError as e:
        raise HTTPException(422, detail=e.message)

    annotation.setdefault("metadata", {})
    annotation["metadata"]["source"] = "user_scan"
    annotation["metadata"]["annotator"] = "human"
    annotation["metadata"]["captured_at"] = datetime.now(timezone.utc).isoformat()
    annotation["_original_filename"] = filename

    if req.auto_annotation:
        annotation["_auto_annotation"] = req.auto_annotation
        annotation["_fields_corrected"] = compute_diff(req.auto_annotation, annotation)
        suggest_cache[filename] = req.auto_annotation

    existing_names = set(annotated.values())
    new_name = make_filename(
        annotation["date"],
        annotation["store"]["name"],
        annotation["total"],
        existing_names,
    )

    src = RAW_DIR / filename
    if src.exists():
        src.rename(OUT_DIR / new_name)
    elif filename in annotated:
        old_dst = OUT_DIR / annotated[filename]
        if old_dst.exists() and annotated[filename] != new_name:
            old_dst.rename(OUT_DIR / new_name)

    annotation["metadata"]["image_path"] = new_name

    jsonl_path = OUT_DIR / "annotations.jsonl"
    if filename in annotated and jsonl_path.exists():
        lines = [
            l for l in jsonl_path.read_text().splitlines()
            if l.strip() and json.loads(l).get("_original_filename") != filename
        ]
        jsonl_path.write_text(("\n".join(lines) + "\n") if lines else "")

    with jsonl_path.open("a") as f:
        f.write(json.dumps(annotation) + "\n")

    annotated[filename] = new_name
    return {"new_filename": new_name, "status": "ok"}


@app.post("/api/skip/{filename:path}")
def skip_image(filename: str):
    skipped.add(filename)
    return {"status": "skipped"}


@app.get("/api/progress")
def progress():
    total = len(get_all_images())
    pairs = sum(1 for f in annotated if f in suggest_cache)
    return {"done": len(annotated), "skipped": len(skipped), "total": total, "pairs": pairs}


@app.get("/api/finetune-export")
def finetune_export():
    """Export annotation pairs (human vs auto) as JSONL for fine-tuning."""
    jsonl_path = OUT_DIR / "annotations.jsonl"
    if not jsonl_path.exists():
        raise HTTPException(404, "No annotations yet")

    pairs = []
    with jsonl_path.open() as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            try:
                rec = json.loads(line)
                if "_auto_annotation" not in rec:
                    continue
                human = {k: v for k, v in rec.items() if not k.startswith("_")}
                pairs.append({
                    "image_path": rec.get("metadata", {}).get("image_path"),
                    "auto": rec["_auto_annotation"],
                    "human": human,
                    "fields_corrected": rec.get("_fields_corrected", []),
                    "correction_rate": len(rec.get("_fields_corrected", [])),
                })
            except (json.JSONDecodeError, KeyError):
                pass

    content = "\n".join(json.dumps(p) for p in pairs)
    return Response(
        content=content,
        media_type="application/x-ndjson",
        headers={"Content-Disposition": "attachment; filename=finetune_pairs.jsonl"},
    )


# ── Embedded HTML ─────────────────────────────────────────────────────────────

HTML = """<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="UTF-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>Receipt Annotator</title>
<style>
:root {
  --accent: #7c3aed;
  --accent-hover: #6d28d9;
  --ai-bg: #fffbeb;
  --ai-border: #f59e0b;
  --modified-bg: #f0fdf4;
  --modified-border: #10b981;
  --header-bg: #1e1b4b;
  --card-shadow: 0 2px 12px rgba(0,0,0,0.08);
  --radius-card: 14px;
  --radius-input: 9px;
  --font: -apple-system, BlinkMacSystemFont, 'Segoe UI', sans-serif;
}
* { box-sizing: border-box; margin: 0; padding: 0; }
body { font-family: var(--font); font-size: 16px; background: #f1f5f9; height: 100vh; display: flex; flex-direction: column; overflow: hidden; }

/* ── Header ─────────────────────────────────────────────────────── */
#header {
  background: var(--header-bg);
  color: #fff;
  padding: 10px 20px;
  display: flex;
  align-items: center;
  gap: 14px;
  flex-shrink: 0;
  box-shadow: 0 2px 8px rgba(0,0,0,0.3);
  z-index: 10;
}
#header-title { font-size: 17px; font-weight: 700; letter-spacing: -0.3px; white-space: nowrap; }
#header-title span { color: #a78bfa; }
#progress-wrap { flex: 1; }
#progress-track { background: rgba(255,255,255,0.15); border-radius: 99px; height: 8px; overflow: hidden; }
#progress-fill { background: linear-gradient(90deg, #a78bfa, #7c3aed); height: 100%; border-radius: 99px; transition: width 0.5s ease; }
#progress-label { font-size: 13px; opacity: 0.7; margin-top: 3px; }
#pairs-badge {
  background: rgba(167,139,250,0.2);
  border: 1px solid rgba(167,139,250,0.4);
  color: #c4b5fd;
  padding: 4px 12px;
  border-radius: 99px;
  font-size: 13px;
  font-weight: 600;
  white-space: nowrap;
  cursor: pointer;
}
#pairs-badge:hover { background: rgba(167,139,250,0.35); }

/* ── Nav chips ───────────────────────────────────────────────────── */
#nav-chips { display: flex; gap: 5px; }
.chip {
  width: 30px; height: 30px;
  border-radius: 8px;
  border: 1.5px solid rgba(255,255,255,0.2);
  background: transparent;
  color: rgba(255,255,255,0.6);
  font-size: 12px; font-weight: 600;
  cursor: pointer;
  display: flex; align-items: center; justify-content: center;
  transition: all 0.15s;
}
.chip:hover { background: rgba(255,255,255,0.15); color: #fff; }
.chip.active { background: var(--accent); border-color: var(--accent); color: #fff; }
.chip.done { border-color: #10b981; color: #6ee7b7; }
.chip.done.active { background: #10b981; color: #fff; }
.chip.skipped { border-color: #f59e0b; color: #fcd34d; }

/* ── Main layout ─────────────────────────────────────────────────── */
#main { display: flex; flex: 1; overflow: hidden; min-height: 0; }

/* ── Image panel ─────────────────────────────────────────────────── */
#img-panel {
  flex: 1;
  background: #0f172a;
  overflow-y: auto; overflow-x: hidden;
  position: relative;
  cursor: default; min-width: 0; min-height: 0;
  /* PDF-style scroll: image fills width, scrolls vertically */
  scrollbar-width: thin;
  scrollbar-color: #334155 #0f172a;
}
#img-panel::-webkit-scrollbar { width: 10px; }
#img-panel::-webkit-scrollbar-track { background: #0f172a; }
#img-panel::-webkit-scrollbar-thumb { background: #334155; border-radius: 5px; }
#img-panel::-webkit-scrollbar-thumb:hover { background: #475569; }
#img-wrap {
  width: 100%;
  display: flex; justify-content: center;
  padding: 12px 0 32px;
}
#receipt-img {
  width: 100%; height: auto;
  max-width: 100%;
  transform-origin: top center;
  transition: transform 0.1s;
  user-select: none;
  display: block;
}
#img-badge {
  position: absolute; top: 12px; left: 12px;
  background: rgba(0,0,0,0.65); color: rgba(255,255,255,0.8);
  font-size: 12px; padding: 5px 10px; border-radius: 8px;
  max-width: 90%; overflow: hidden; text-overflow: ellipsis; white-space: nowrap;
  backdrop-filter: blur(4px);
}
#zoom-tip {
  position: absolute; bottom: 12px; left: 50%; transform: translateX(-50%);
  background: rgba(0,0,0,0.5); color: rgba(255,255,255,0.6);
  font-size: 11px; padding: 4px 10px; border-radius: 99px;
  pointer-events: none; backdrop-filter: blur(4px);
}

/* ── Form panel ──────────────────────────────────────────────────── */
#form-panel {
  width: 520px; flex-shrink: 0;
  background: #f1f5f9;
  display: flex; flex-direction: column;
  border-left: 1px solid #e2e8f0;
  overflow: hidden;
}
#form-body { flex: 1; overflow-y: auto; padding: 16px; display: flex; flex-direction: column; gap: 12px; }

/* ── Cards ───────────────────────────────────────────────────────── */
.card {
  background: #fff;
  border-radius: var(--radius-card);
  padding: 16px 18px;
  box-shadow: var(--card-shadow);
}
.card-title {
  font-size: 13px; font-weight: 700;
  text-transform: uppercase; letter-spacing: 0.6px;
  color: #64748b; margin-bottom: 14px;
  display: flex; align-items: center; gap: 7px;
}
.card-title-icon { font-size: 16px; }

/* ── Fields ──────────────────────────────────────────────────────── */
.field { margin-bottom: 12px; }
.field:last-child { margin-bottom: 0; }
.field label {
  display: block; font-size: 13px; font-weight: 600;
  color: #475569; margin-bottom: 5px;
}
.req { color: #ef4444; }
.field input, .field select {
  width: 100%;
  height: 48px;
  border: 2px solid #e2e8f0;
  border-radius: var(--radius-input);
  padding: 0 14px;
  font-size: 16px;
  font-family: var(--font);
  color: #1e293b;
  outline: none;
  transition: border-color 0.15s, background 0.15s;
  background: #fff;
}
.field input:focus, .field select:focus { border-color: var(--accent); }
.field input.ai-filled { background: var(--ai-bg); border-color: var(--ai-border); }
.field input.ai-modified { background: var(--modified-bg); border-color: var(--modified-border); }
.field input.error { border-color: #ef4444 !important; background: #fff5f5 !important; }
.field-row { display: flex; gap: 10px; }
.field-row .field { flex: 1; }

/* ── Items table ─────────────────────────────────────────────────── */
#items-wrap { border: 2px solid #e2e8f0; border-radius: 10px; overflow: hidden; }
.items-head {
  display: grid;
  grid-template-columns: 28px 1fr 64px 90px 80px 36px;
  background: #f8fafc;
  border-bottom: 2px solid #e2e8f0;
}
.items-head span {
  padding: 8px 10px;
  font-size: 12px; font-weight: 700;
  text-transform: uppercase; letter-spacing: 0.5px;
  color: #94a3b8;
}
.item-row {
  display: grid;
  grid-template-columns: 28px 1fr 64px 90px 80px 36px;
  border-bottom: 1px solid #f1f5f9;
  align-items: stretch;
  transition: background 0.1s, border-top-color 0.1s;
}
.item-row.dragging { opacity: 0.35; }
.item-row.drag-over-top { border-top: 2px solid var(--accent) !important; }
.item-row.drag-over-bot { border-bottom: 2px solid var(--accent) !important; }
.drag-handle {
  cursor: grab;
  color: #cbd5e1;
  display: flex; align-items: center; justify-content: center;
  font-size: 14px;
  line-height: 1;
  user-select: none;
  font-weight: 700;
  letter-spacing: -1px;
}
.drag-handle:hover { color: var(--accent); background: #f8f4ff; }
.drag-handle:active { cursor: grabbing; color: var(--accent); }
.item-row:last-child { border-bottom: none; }
.item-row input, .item-row select {
  border: none; border-radius: 0;
  padding: 10px 10px;
  font-size: 15px; font-family: var(--font);
  color: #1e293b;
  outline: none; width: 100%;
  background: transparent; height: 100%;
  min-height: 48px;
}
.item-row > * { border-right: 1px solid #f1f5f9; }
.item-row > *:last-child { border-right: none; }
.item-row input:focus, .item-row select:focus { background: #f8f4ff; }
.item-row input.ai-filled, .item-row select.ai-filled { background: var(--ai-bg); }
.item-row input.ai-modified, .item-row select.ai-modified { background: var(--modified-bg); }
.del-btn {
  background: none; border: none; cursor: pointer;
  color: #cbd5e1; font-size: 18px; font-weight: 300;
  display: flex; align-items: center; justify-content: center;
  transition: color 0.15s;
}
.del-btn:hover { color: #ef4444; }
.add-row-btn {
  width: 100%; padding: 12px;
  border: 2px dashed #e2e8f0; border-radius: 10px;
  background: transparent; cursor: pointer;
  color: #94a3b8; font-size: 14px; font-weight: 600;
  transition: all 0.15s; margin-top: 8px;
}
.add-row-btn:hover { border-color: var(--accent); color: var(--accent); background: #faf5ff; }

/* ── Optional section ────────────────────────────────────────────── */
#opt-toggle {
  background: none; border: none; cursor: pointer;
  color: #7c3aed; font-size: 14px; font-weight: 600;
  display: flex; align-items: center; gap: 6px;
  padding: 0;
}
#opt-toggle:hover { color: #5b21b6; }
#opt-body { display: none; margin-top: 14px; border-top: 1px solid #f1f5f9; padding-top: 14px; }
#opt-body.open { display: block; }

/* ── AI suggest section ──────────────────────────────────────────── */
.suggest-card {
  background: linear-gradient(135deg, #faf5ff 0%, #ede9fe 100%);
  border: 2px solid #c4b5fd;
}
.suggest-card .card-title { color: #7c3aed; }
#suggest-btn {
  width: 100%;
  padding: 14px;
  background: linear-gradient(135deg, #7c3aed, #a855f7);
  color: #fff;
  border: none; border-radius: 10px;
  font-size: 16px; font-weight: 700;
  cursor: pointer;
  transition: transform 0.1s, box-shadow 0.15s;
  box-shadow: 0 4px 14px rgba(124,58,237,0.35);
  display: flex; align-items: center; justify-content: center; gap: 8px;
}
#suggest-btn:hover { transform: translateY(-1px); box-shadow: 0 6px 20px rgba(124,58,237,0.45); }
#suggest-btn:active { transform: translateY(0); }
#suggest-btn:disabled { opacity: 0.6; cursor: not-allowed; transform: none; }
#suggest-status { font-size: 13px; color: #7c3aed; margin-top: 8px; text-align: center; min-height: 18px; }
.ai-legend { display: flex; gap: 12px; font-size: 12px; color: #64748b; margin-top: 8px; }
.legend-dot { width: 10px; height: 10px; border-radius: 3px; display: inline-block; margin-right: 4px; }

/* ── Action bar ──────────────────────────────────────────────────── */
#action-bar {
  padding: 14px 18px;
  background: #fff;
  border-top: 1px solid #e2e8f0;
  display: flex; gap: 8px;
  box-shadow: 0 -2px 10px rgba(0,0,0,0.05);
}
.btn {
  padding: 0 20px; height: 48px;
  border-radius: 10px; border: none; cursor: pointer;
  font-size: 15px; font-weight: 600; font-family: var(--font);
  transition: all 0.15s;
  display: flex; align-items: center; justify-content: center; gap: 6px;
}
.btn-ghost { background: #f1f5f9; color: #475569; }
.btn-ghost:hover { background: #e2e8f0; }
.btn-save {
  flex: 1;
  background: linear-gradient(135deg, #7c3aed, #a855f7);
  color: #fff;
  box-shadow: 0 4px 14px rgba(124,58,237,0.3);
}
.btn-save:hover { box-shadow: 0 6px 20px rgba(124,58,237,0.45); transform: translateY(-1px); }
.btn-save:active { transform: translateY(0); }
.btn-save:disabled { opacity: 0.5; cursor: not-allowed; transform: none; }
.btn-skip { background: #fff7ed; color: #ea580c; border: 2px solid #fed7aa; }
.btn-skip:hover { background: #fff0dc; }
#kb-hint { font-size: 11px; color: #94a3b8; text-align: center; padding: 4px 18px 6px; background: #fff; }

/* ── Error banner ────────────────────────────────────────────────── */
#error-banner {
  margin: 0 16px; padding: 12px 16px;
  border-radius: 10px;
  font-size: 14px; font-weight: 500;
  display: none;
}
#error-banner.error { background: #fef2f2; border: 2px solid #fecaca; color: #dc2626; }
#error-banner.success { background: #f0fdf4; border: 2px solid #bbf7d0; color: #166534; }

/* ── Save animation ──────────────────────────────────────────────── */
@keyframes save-pulse {
  0%   { box-shadow: 0 0 0 0 rgba(124,58,237,0.6); }
  70%  { box-shadow: 0 0 0 16px rgba(124,58,237,0); }
  100% { box-shadow: 0 0 0 0 rgba(124,58,237,0); }
}
.btn-save.saved { animation: save-pulse 0.6s ease-out; }

/* ── Loading overlay ─────────────────────────────────────────────── */
#loading {
  position: fixed; inset: 0;
  background: rgba(15,23,42,0.55);
  display: flex; align-items: center; justify-content: center;
  z-index: 999; backdrop-filter: blur(2px);
}
#loading.hidden { display: none; }
.loading-card {
  background: #fff;
  border-radius: 18px;
  padding: 32px 36px;
  min-width: 420px;
  max-width: 540px;
  box-shadow: 0 24px 60px rgba(0,0,0,0.35);
  font-family: var(--font);
}
.loading-title { font-size: 22px; font-weight: 800; color: #1e1b4b; margin-bottom: 6px; }
.loading-subtitle { font-size: 13px; color: #64748b; margin-bottom: 18px; }
#warmup-list { display: flex; flex-direction: column; gap: 8px; margin-bottom: 18px; }
.warmup-row { display: grid; grid-template-columns: 22px 1fr auto; gap: 10px; align-items: center; padding: 8px 10px; background: #f8fafc; border-radius: 8px; font-size: 13px; }
.warmup-row.ready { background: #f0fdf4; }
.warmup-row.error { background: #fef2f2; }
.warmup-row .icon { font-size: 16px; text-align: center; }
.warmup-row .label { color: #1e293b; font-weight: 500; }
.warmup-row .meta { color: #94a3b8; font-size: 11px; }
.warmup-row.error .meta { color: #dc2626; }
#loading-dismiss {
  width: 100%; padding: 12px;
  background: linear-gradient(135deg, #7c3aed, #a855f7);
  color: #fff; border: none; border-radius: 10px;
  font-size: 15px; font-weight: 700; cursor: pointer;
  box-shadow: 0 4px 14px rgba(124,58,237,0.3);
}
@keyframes spin { to { transform: rotate(360deg); } }
@keyframes spin-icon { to { transform: rotate(360deg); } }
.warmup-row.loading .icon { animation: spin-icon 1.4s linear infinite; display: inline-block; }

/* ── Datalist styling (webkit) ───────────────────────────────────── */
input::-webkit-list-button { display: none; }
</style>
</head>
<body>

<div id="loading">
  <div class="loading-card">
    <div class="loading-title">🧾 Receipt Annotator</div>
    <div class="loading-subtitle" id="loading-subtitle">Warming up models — you can start annotating now</div>
    <div id="warmup-list"></div>
    <button id="loading-dismiss" onclick="dismissLoading()">Start annotating →</button>
  </div>
</div>

<div id="header">
  <div id="header-title">🧾 Receipt <span>Annotator</span></div>
  <div id="progress-wrap">
    <div id="progress-track"><div id="progress-fill" style="width:0%"></div></div>
    <div id="progress-label">Loading...</div>
  </div>
  <div id="pairs-badge" onclick="exportFinetuneData()" title="Export fine-tuning pairs">✨ 0 pairs</div>
  <div id="nav-chips"></div>
</div>

<div id="main">
  <!-- Left column: image + OCR panel -->
  <div id="left-panel" style="display:flex;flex-direction:column;flex:1;min-width:0;overflow:hidden">
    <!-- Image panel -->
    <div id="img-panel" style="flex:1;min-height:0">
      <div id="img-wrap">
        <img id="receipt-img" src="" alt="" draggable="false">
      </div>
      <div id="img-badge">—</div>
      <div id="zoom-tip">scroll to pan · ⌘/Ctrl+scroll to zoom · double-click to reset</div>
    </div>
    <!-- OCR text panel -->
    <details id="ocr-panel" open style="background:#1e293b;color:#e2e8f0;padding:10px 14px;border-top:1px solid #334155;max-height:25vh;overflow-y:auto;flex-shrink:0">
      <summary style="cursor:pointer;font-size:13px;font-weight:600;color:#94a3b8">📄 Raw OCR Text (<span id="ocr-engine-label"></span>)</summary>
      <pre id="ocr-text" style="white-space:pre-wrap;font-size:12px;margin-top:8px;font-family:ui-monospace,Menlo,monospace;color:#cbd5e1">Loading…</pre>
    </details>
    <!-- Markdown view panel — renders current form state as readable markdown -->
    <details id="md-panel" open style="background:#0b1220;color:#e2e8f0;padding:10px 14px;border-top:1px solid #334155;max-height:30vh;overflow-y:auto;flex-shrink:0">
      <summary style="cursor:pointer;font-size:13px;font-weight:600;color:#94a3b8;display:flex;justify-content:space-between;align-items:center;gap:8px">
        <span>📝 Markdown View <span id="md-item-count" style="color:#64748b;font-weight:500"></span></span>
        <span style="display:flex;gap:6px">
          <button type="button" onclick="event.preventDefault();copyMarkdown()" style="background:none;border:1px solid #475569;color:#cbd5e1;border-radius:6px;padding:2px 9px;font-size:11px;cursor:pointer">copy</button>
          <button type="button" onclick="event.preventDefault();downloadMarkdown()" style="background:none;border:1px solid #475569;color:#cbd5e1;border-radius:6px;padding:2px 9px;font-size:11px;cursor:pointer">.md</button>
        </span>
      </summary>
      <pre id="md-text" style="white-space:pre-wrap;font-size:12px;margin-top:8px;font-family:ui-monospace,Menlo,monospace;color:#cbd5e1;line-height:1.5">(fill in the form to see markdown view)</pre>
    </details>
  </div>

  <!-- Form panel -->
  <div id="form-panel">
    <div id="error-banner"></div>
    <div id="form-body">

      <!-- Store card -->
      <div class="card">
        <div class="card-title"><span class="card-title-icon">🏪</span> Store</div>
        <div class="field">
          <label>Store Name <span class="req">*</span></label>
          <input id="store-name" type="text" list="store-list" placeholder="Tesco, Sainsbury's…" autocomplete="off">
          <datalist id="store-list"></datalist>
        </div>
        <div class="field">
          <label>Branch / Location</label>
          <input id="store-branch" type="text" placeholder="Optional — e.g. Bayswater">
        </div>
      </div>

      <!-- Receipt details card -->
      <div class="card">
        <div class="card-title"><span class="card-title-icon">📋</span> Receipt Details</div>
        <div class="field-row">
          <div class="field" style="flex:2">
            <label>Date <span class="req">*</span></label>
            <input id="date" type="date">
          </div>
          <div class="field" style="flex:1">
            <label>Currency</label>
            <input id="currency" type="text" list="currency-list" maxlength="3" pattern="[A-Za-z]{3}" placeholder="GBP" autocomplete="off" oninput="this.value=this.value.toUpperCase()">
            <datalist id="currency-list">
              <option value="GBP">British Pound £</option>
              <option value="USD">US Dollar $</option>
              <option value="EUR">Euro €</option>
              <option value="PKR">Pakistani Rupee ₨</option>
              <option value="MYR">Malaysian Ringgit RM</option>
              <option value="AED">UAE Dirham د.إ</option>
              <option value="SAR">Saudi Riyal ﷼</option>
              <option value="INR">Indian Rupee ₹</option>
              <option value="JPY">Japanese Yen ¥</option>
              <option value="CNY">Chinese Yuan ¥</option>
              <option value="KRW">Korean Won ₩</option>
              <option value="IDR">Indonesian Rupiah Rp</option>
              <option value="CAD">Canadian Dollar $</option>
              <option value="AUD">Australian Dollar $</option>
            </datalist>
          </div>
        </div>
        <div class="field">
          <label>Total Paid <span class="req">*</span></label>
          <input id="total" type="number" step="0.01" min="0" placeholder="0.00">
        </div>
      </div>

      <!-- Items card -->
      <div class="card">
        <div class="card-title"><span class="card-title-icon">🛒</span> Items <span id="item-count" style="font-weight:400;text-transform:none;letter-spacing:0;color:#94a3b8"></span></div>
        <div id="items-wrap">
          <div class="items-head">
            <span></span>
            <span>Product Name</span>
            <span>Qty</span>
            <span>Unit</span>
            <span>£ Total</span>
            <span></span>
          </div>
        </div>
        <button class="add-row-btn" onclick="addItemRow()">＋ Add item</button>
        <datalist id="item-list"></datalist>
      </div>

      <!-- Optional card -->
      <div class="card">
        <button id="opt-toggle" onclick="toggleOpt()">▶ Optional fields</button>
        <div id="opt-body">
          <div class="field-row">
            <div class="field">
              <label>Subtotal</label>
              <input id="subtotal" type="number" step="0.01" placeholder="Before discounts">
            </div>
            <div class="field">
              <label>Time</label>
              <input id="time" type="time">
            </div>
          </div>
          <div class="field-row">
            <div class="field">
              <label>Receipt #</label>
              <input id="receipt-num" type="text" placeholder="TX-12345">
            </div>
            <div class="field">
              <label>Payment</label>
              <select id="payment">
                <option value="">— none —</option>
                <option value="card">Card</option>
                <option value="contactless">Contactless</option>
                <option value="cash">Cash</option>
                <option value="mobile_wallet">Mobile wallet</option>
                <option value="other">Other</option>
              </select>
            </div>
          </div>
        </div>
      </div>

      <!-- AI suggest card -->
      <div class="card suggest-card">
        <div class="card-title"><span class="card-title-icon">🤖</span> AI Pre-fill</div>
        <div class="field-row" style="margin-bottom:10px">
          <div class="field" style="flex:1.4">
            <label>Model</label>
            <select id="model-select" onchange="onModelChange()">
              <optgroup label="Vision-language (image input)">
                <option value="claude">Claude (Sonnet 4.5) — grounded with OCR</option>
                <option value="claude-haiku">Claude (Haiku 4.5) — grounded with OCR · faster</option>
                <option value="donut-cord">Donut (CORD-finetuned) — structured receipt model</option>
                <option value="qwen2vl">Qwen2-VL (2B Instruct) — vision-language</option>
                <option value="layoutlmv3">LayoutLMv3 (FUNSD-tuned) — layout + text</option>
                <option value="trocr">TrOCR (printed) — raw OCR baseline</option>
              </optgroup>
              <optgroup label="OCR → LLM (text input, no HF model)">
                <option value="ocr-haiku">EasyOCR → Claude Haiku (fast, ~3s)</option>
                <option value="ocr-ollama">EasyOCR → Ollama (local, ~5s)</option>
              </optgroup>
            </select>
          </div>
          <div class="field" style="flex:1" title="Pipes the raw extraction through a small LLM to fill blanks (store name, date, currency) and clean OCR noise. Ignored for Claude (already does this). Donut + Haiku is the sweet spot.">
            <label>Refiner</label>
            <select id="refiner-select">
              <option value="none">None</option>
              <option value="haiku">Claude Haiku — ~2s</option>
              <option value="ollama">Local Ollama — ~5s</option>
            </select>
          </div>
        </div>
        <button id="suggest-btn" onclick="runSuggest()">
          <span id="suggest-icon">✨</span>
          <span id="suggest-label">Run auto-suggest</span>
        </button>
        <div id="suggest-status"></div>
        <div class="ai-legend">
          <span><span class="legend-dot" style="background:#f59e0b"></span>AI suggested</span>
          <span><span class="legend-dot" style="background:#10b981"></span>You modified</span>
        </div>
        <details id="raw-output-panel" style="margin-top:12px;border:1px solid #e9d5ff;border-radius:8px;padding:8px 10px;background:#faf5ff">
          <summary style="cursor:pointer;font-size:13px;font-weight:600;color:#7c3aed;display:flex;justify-content:space-between;align-items:center">
            <span>🔍 Raw AI output (<span id="raw-output-model">—</span>)</span>
            <button type="button" onclick="event.preventDefault();copyRawOutput()" style="background:none;border:1px solid #c4b5fd;color:#7c3aed;border-radius:6px;padding:2px 8px;font-size:11px;cursor:pointer">copy</button>
          </summary>
          <pre id="raw-output-text" style="white-space:pre-wrap;font-size:11px;margin-top:8px;font-family:ui-monospace,Menlo,monospace;color:#1e1b4b;max-height:240px;overflow-y:auto;background:#fff;border-radius:6px;padding:8px;border:1px solid #ede9fe">(no AI run yet)</pre>
        </details>
      </div>

    </div><!-- /form-body -->

    <div id="kb-hint">Ctrl+S save · Ctrl+→ skip · Ctrl+← prev</div>
    <div id="action-bar">
      <button class="btn btn-ghost" onclick="navigate(-1)">← Prev</button>
      <button class="btn btn-skip" onclick="skipCurrent()">Skip</button>
      <button id="save-btn" class="btn btn-save" onclick="saveAnnotation()">Save &amp; Next →</button>
    </div>
  </div><!-- /form-panel -->
</div><!-- /main -->

<script>
// ── State ────────────────────────────────────────────────────────────────────
let images = [];
let currentIdx = 0;
let currentSuggestion = null;  // AI suggestion for current image
let aiFields = new Set();      // fields currently showing AI value

// zoom/pan
let zoom = 1, panX = 0, panY = 0, dragging = false, dragStart = {x:0,y:0};

const UNITS = ['each','kg','lb','oz','g','L','mL','fl_oz','pack','bunch','other'];

// ── Warmup overlay ────────────────────────────────────────────────────────────
const STATUS_ICON = { pending: '◯', loading: '◐', ready: '✓', error: '⚠' };
let warmupPollTimer = null;

function renderWarmup(tasks) {
  const list = document.getElementById('warmup-list');
  if (!list) return;
  list.innerHTML = tasks.map(t => {
    const icon = STATUS_ICON[t.status] || '◯';
    let meta = '';
    if (t.status === 'ready' && t.elapsed) meta = t.elapsed + 's';
    else if (t.status === 'loading' && t.size_mb) meta = '~' + t.size_mb + ' MB';
    else if (t.status === 'error') meta = t.error || 'failed';
    return '<div class="warmup-row ' + t.status + '">' +
      '<span class="icon">' + icon + '</span>' +
      '<span class="label">' + esc(t.label) + '</span>' +
      '<span class="meta">' + esc(meta) + '</span>' +
      '</div>';
  }).join('');
}

async function pollWarmup() {
  try {
    const r = await fetch('/api/warmup-status');
    const j = await r.json();
    renderWarmup(j.tasks);
    if (j.all_done && warmupPollTimer) {
      clearInterval(warmupPollTimer);
      warmupPollTimer = null;
      document.getElementById('loading-subtitle').textContent = 'All set — click below to start';
    }
  } catch (e) {
    // ignore network errors during warmup polling
  }
}

function dismissLoading() {
  document.getElementById('loading').classList.add('hidden');
}

// ── Init ─────────────────────────────────────────────────────────────────────
async function init() {
  await Promise.all([loadImages(), loadAutocomplete()]);
  const first = images.findIndex(i => i.status === 'unannotated');
  await loadImage(first >= 0 ? first : 0);
  onModelChange();
  _setupItemsDnd();
  // Real-time markdown view: re-render on any form edit (keystroke, dropdown change, item add/remove)
  document.getElementById('form-body').addEventListener('input', updateMarkdownView);
  document.getElementById('form-body').addEventListener('change', updateMarkdownView);
  updateMarkdownView();
  // Start polling warmup — overlay stays visible until user clicks "Start annotating"
  await pollWarmup();
  warmupPollTimer = setInterval(pollWarmup, 1500);
}

async function loadImages() {
  const r = await fetch('/api/images');
  images = await r.json();
  renderChips();
  renderProgress();
}

async function loadAutocomplete() {
  const r = await fetch('/api/autocomplete');
  const d = await r.json();
  const sl = document.getElementById('store-list');
  sl.innerHTML = d.stores.map(s => '<option value="' + esc(s) + '">').join('');
  const il = document.getElementById('item-list');
  il.innerHTML = d.items.map(i => '<option value="' + esc(i) + '">').join('');
}

// ── Navigation ────────────────────────────────────────────────────────────────
async function loadImage(idx) {
  if (idx < 0 || idx >= images.length) return;
  currentIdx = idx;
  currentSuggestion = null;
  aiFields = new Set();
  showRawOutput(null);

  zoom = 1; panX = 0; panY = 0;
  applyZoom();
  document.getElementById('img-panel').scrollTop = 0;

  const img = images[idx];
  document.getElementById('receipt-img').src = '/api/image/' + encodeURIComponent(img.filename);
  document.getElementById('img-badge').textContent = (idx+1) + '/' + images.length + '  ' + img.filename;
  loadOcrText(img.filename);

  clearForm();
  hideError();

  if (img.status === 'annotated') {
    const r = await fetch('/api/annotation/' + encodeURIComponent(img.filename));
    const ann = await r.json();
    if (ann && ann.store) {
      if (ann._auto_annotation) {
        currentSuggestion = ann._auto_annotation;
        document.getElementById('suggest-status').textContent = 'Previously suggested — pre-filled ✓';
        showRawOutput(ann._auto_annotation, 'saved suggestion');
      }
      populateForm(ann);
    }
  } else if (img.has_suggestion) {
    const r = await fetch('/api/suggest/' + encodeURIComponent(img.filename));
    if (r.ok) {
      currentSuggestion = await r.json();
      applyAISuggestion(currentSuggestion);
      document.getElementById('suggest-status').textContent = 'AI pre-fill applied — review and correct ✓';
      showRawOutput(currentSuggestion, 'cached suggestion');
    }
  }

  updateSuggestBtn();
  renderChips();
  renderProgress();
}

async function navigate(delta) {
  const next = currentIdx + delta;
  if (next >= 0 && next < images.length) await loadImage(next);
}

async function skipCurrent() {
  if (currentIdx >= images.length) return;
  await fetch('/api/skip/' + encodeURIComponent(images[currentIdx].filename), {method:'POST'});
  images[currentIdx].status = 'skipped';
  renderProgress(); renderChips();
  const next = images.findIndex((i, idx) => idx > currentIdx && i.status === 'unannotated');
  await loadImage(next >= 0 ? next : Math.min(currentIdx + 1, images.length - 1));
}

// ── Form clear / populate ─────────────────────────────────────────────────────
function clearForm() {
  document.getElementById('store-name').value = '';
  document.getElementById('store-branch').value = '';
  document.getElementById('date').value = new Date().toISOString().slice(0, 10);
  document.getElementById('currency').value = 'GBP';
  document.getElementById('total').value = '';
  document.getElementById('subtotal').value = '';
  document.getElementById('time').value = '';
  document.getElementById('receipt-num').value = '';
  document.getElementById('payment').value = '';
  document.getElementById('suggest-status').textContent = '';
  clearItemRows();
  updateItemCount();
  document.querySelectorAll('.ai-filled, .ai-modified, .error').forEach(el => {
    el.classList.remove('ai-filled', 'ai-modified', 'error');
  });
}

function clearItemRows() {
  const wrap = document.getElementById('items-wrap');
  const head = wrap.querySelector('.items-head');
  wrap.innerHTML = '';
  wrap.appendChild(head);
}

function populateForm(ann) {
  setField('store-name', ann.store?.name || '');
  setField('store-branch', ann.store?.branch || '');
  setField('date', ann.date || '');
  setField('currency', ann.currency || 'GBP');
  setField('total', ann.total != null ? ann.total : '');
  setField('subtotal', ann.subtotal != null ? ann.subtotal : '');
  setField('time', ann.time || '');
  setField('receipt-num', ann.receipt_number || '');
  setField('payment', ann.payment?.method || '');
  clearItemRows();
  (ann.items || []).forEach(item => addItemRow(item));
  updateItemCount();
  if (typeof updateMarkdownView === 'function') updateMarkdownView();
}

function setField(id, val) {
  const el = document.getElementById(id);
  if (el) el.value = val;
}

function applyAISuggestion(ann) {
  populateForm(ann);
  // Mark all filled fields as ai-filled
  ['store-name','store-branch','date','currency','total','subtotal','time','receipt-num','payment'].forEach(id => {
    const el = document.getElementById(id);
    if (el && el.value) {
      el.classList.add('ai-filled');
      aiFields.add(id);
      el.addEventListener('input', () => onUserEdit(el, id), {once: true});
    }
  });
  document.querySelectorAll('.item-row input, .item-row select').forEach((el, i) => {
    if (el.value) {
      el.classList.add('ai-filled');
      el.addEventListener('input', () => { el.classList.remove('ai-filled'); el.classList.add('ai-modified'); }, {once: true});
    }
  });
}

function onUserEdit(el, id) {
  el.classList.remove('ai-filled');
  el.classList.add('ai-modified');
  aiFields.delete(id);
}

// ── Items table ───────────────────────────────────────────────────────────────
function addItemRow(data = {}) {
  const wrap = document.getElementById('items-wrap');
  const row = document.createElement('div');
  row.className = 'item-row';
  const unitOpts = UNITS.map(u =>
    '<option value="' + u + '"' + (u === (data.unit || 'each') ? ' selected' : '') + '>' + u + '</option>'
  ).join('');
  row.innerHTML =
    '<span class="drag-handle" draggable="true" title="Drag to reorder">⠿</span>' +
    '<input class="item-name" type="text" list="item-list" placeholder="Product name" value="' + esc(data.name||'') + '" autocomplete="off">' +
    '<input class="item-qty" type="number" step="any" min="0" value="' + (data.quantity??1) + '">' +
    '<select class="item-unit">' + unitOpts + '</select>' +
    '<input class="item-total" type="number" step="0.01" min="0" placeholder="0.00" value="' + (data.total??'') + '">' +
    '<button class="del-btn" onclick="removeRow(this)" title="Remove">×</button>';
  wrap.appendChild(row);
  updateItemCount();
}

function removeRow(btn) {
  const rows = document.querySelectorAll('.item-row');
  if (rows.length <= 1) { showError('At least one item is required.', 'error'); return; }
  btn.closest('.item-row').remove();
  updateItemCount();
}

function updateItemCount() {
  const n = document.querySelectorAll('.item-row').length;
  document.getElementById('item-count').textContent = n > 0 ? '(' + n + ')' : '';
  if (typeof updateMarkdownView === 'function') updateMarkdownView();
}

// ── Drag-to-reorder items ──────────────────────────────────────────────────
let _dragSrcRow = null;

function _clearDragOver() {
  document.querySelectorAll('.item-row.drag-over-top, .item-row.drag-over-bot')
    .forEach(r => r.classList.remove('drag-over-top', 'drag-over-bot'));
}

function _setupItemsDnd() {
  const wrap = document.getElementById('items-wrap');
  if (!wrap || wrap.__dndWired) return;
  wrap.__dndWired = true;

  wrap.addEventListener('dragstart', e => {
    const handle = e.target.closest('.drag-handle');
    if (!handle) { e.preventDefault(); return; }
    _dragSrcRow = handle.closest('.item-row');
    if (!_dragSrcRow) { e.preventDefault(); return; }
    _dragSrcRow.classList.add('dragging');
    e.dataTransfer.effectAllowed = 'move';
    // Required for Firefox to start a drag
    try { e.dataTransfer.setData('text/plain', 'item'); } catch (_) {}
  });

  wrap.addEventListener('dragend', () => {
    if (_dragSrcRow) _dragSrcRow.classList.remove('dragging');
    _dragSrcRow = null;
    _clearDragOver();
  });

  wrap.addEventListener('dragover', e => {
    if (!_dragSrcRow) return;
    const targetRow = e.target.closest('.item-row');
    if (!targetRow || targetRow === _dragSrcRow) return;
    e.preventDefault();
    e.dataTransfer.dropEffect = 'move';
    const rect = targetRow.getBoundingClientRect();
    const before = (e.clientY - rect.top) < rect.height / 2;
    _clearDragOver();
    targetRow.classList.add(before ? 'drag-over-top' : 'drag-over-bot');
  });

  wrap.addEventListener('drop', e => {
    if (!_dragSrcRow) return;
    const targetRow = e.target.closest('.item-row');
    if (!targetRow || targetRow === _dragSrcRow) return;
    e.preventDefault();
    const rect = targetRow.getBoundingClientRect();
    const before = (e.clientY - rect.top) < rect.height / 2;
    if (before) targetRow.parentNode.insertBefore(_dragSrcRow, targetRow);
    else targetRow.parentNode.insertBefore(_dragSrcRow, targetRow.nextSibling);
    _clearDragOver();
    // Trigger markdown re-render + line_number recompute (collectForm reads row index)
    updateItemCount();
  });
}

// ── Collect form ──────────────────────────────────────────────────────────────
function collectForm() {
  const storeName = document.getElementById('store-name').value.trim();
  const date = document.getElementById('date').value;
  const totalStr = document.getElementById('total').value;

  document.querySelectorAll('.error').forEach(el => el.classList.remove('error'));
  const errs = [];
  if (!storeName) errs.push('store-name');
  if (!date) errs.push('date');
  if (!totalStr) errs.push('total');
  if (errs.length) {
    errs.forEach(id => document.getElementById(id)?.classList.add('error'));
    return null;
  }

  const items = [];
  document.querySelectorAll('.item-row').forEach((row, i) => {
    const name = row.querySelector('.item-name').value.trim();
    if (!name) return;
    const totalVal = parseFloat(row.querySelector('.item-total').value);
    items.push({
      line_number: i + 1,
      name,
      quantity: parseFloat(row.querySelector('.item-qty').value) || 1,
      unit: row.querySelector('.item-unit').value,
      total: isNaN(totalVal) ? 0 : totalVal,
    });
  });

  if (!items.length) return null;

  const ann = {
    store: { name: storeName },
    date,
    items,
    total: parseFloat(totalStr),
    currency: (document.getElementById('currency').value || 'GBP').toUpperCase().trim(),
  };
  const branch = document.getElementById('store-branch').value.trim();
  if (branch) ann.store.branch = branch;
  const subtotal = document.getElementById('subtotal').value;
  if (subtotal) ann.subtotal = parseFloat(subtotal);
  const time = document.getElementById('time').value;
  if (time) ann.time = time;
  const receiptNum = document.getElementById('receipt-num').value.trim();
  if (receiptNum) ann.receipt_number = receiptNum;
  const payment = document.getElementById('payment').value;
  if (payment) ann.payment = { method: payment };
  return ann;
}

// ── Save ──────────────────────────────────────────────────────────────────────
async function saveAnnotation() {
  const ann = collectForm();
  if (!ann) { showError('Please fill in Store name, Date, Total, and at least one item.', 'error'); return; }

  const saveBtn = document.getElementById('save-btn');
  saveBtn.disabled = true;
  saveBtn.textContent = 'Saving…';

  try {
    const body = { filename: images[currentIdx].filename, annotation: ann };
    if (currentSuggestion) body.auto_annotation = currentSuggestion;

    const r = await fetch('/api/save', {
      method: 'POST', headers: {'Content-Type':'application/json'},
      body: JSON.stringify(body),
    });
    if (!r.ok) { const e = await r.json(); throw new Error(e.detail || 'Server error'); }

    images[currentIdx].status = 'annotated';
    saveBtn.classList.add('saved');
    setTimeout(() => saveBtn.classList.remove('saved'), 700);

    await loadImages();
    const next = images.findIndex((i, idx) => idx > currentIdx && i.status === 'unannotated');
    if (next >= 0) {
      await loadImage(next);
    } else {
      renderChips();
      showError('🎉 All images annotated! Great work.', 'success');
    }
  } catch(e) {
    showError(e.message, 'error');
  } finally {
    saveBtn.disabled = false;
    saveBtn.textContent = 'Save & Next →';
  }
}

// ── OCR text panel ────────────────────────────────────────────────────────────
async function loadOcrText(filename) {
  const el = document.getElementById('ocr-text');
  el.textContent = 'Loading…';
  try {
    const r = await fetch('/api/ocr/' + encodeURIComponent(filename));
    if (!r.ok) throw new Error('OCR fetch failed');
    const d = await r.json();
    el.textContent = d.text || '(no text detected)';
    document.getElementById('ocr-engine-label').textContent = d.engine || '?';
  } catch(e) {
    el.textContent = '⚠ ' + e.message;
  }
}

// ── AI Suggest ────────────────────────────────────────────────────────────────

const MODEL_LABELS = {
  'claude':        'Claude (Sonnet 4.5)',
  'claude-haiku':  'Claude (Haiku 4.5)',
  'donut-cord':    'Donut (CORD-finetuned)',
  'qwen2vl':       'Qwen2-VL (2B)',
  'layoutlmv3':    'LayoutLMv3',
  'trocr':         'TrOCR',
  'ocr-haiku':     'EasyOCR → Haiku',
  'ocr-ollama':    'EasyOCR → Ollama',
};

// Model IDs where the refiner dropdown is a no-op (the model IS already an LLM)
const REFINER_NOOP_MODELS = new Set(['claude', 'claude-haiku', 'ocr-haiku', 'ocr-ollama']);

function onModelChange() {
  const modelId = document.getElementById('model-select').value;
  const refSel = document.getElementById('refiner-select');
  const isNoop = REFINER_NOOP_MODELS.has(modelId);
  refSel.disabled = isNoop;
  refSel.style.opacity = isNoop ? '0.4' : '1';
  refSel.title = isNoop ? 'Refiner is a no-op — this model is already an LLM' : '';
}

async function runSuggest() {
  const btn = document.getElementById('suggest-btn');
  const icon = document.getElementById('suggest-icon');
  const label = document.getElementById('suggest-label');
  const status = document.getElementById('suggest-status');
  const modelId = document.getElementById('model-select').value;
  const refiner = REFINER_NOOP_MODELS.has(modelId) ? 'none' : document.getElementById('refiner-select').value;
  const modelLabel = MODEL_LABELS[modelId] || modelId;
  const refinerLabel = refiner === 'haiku' ? ' → Haiku' : refiner === 'ollama' ? ' → Ollama' : '';

  btn.disabled = true;
  icon.textContent = '⏳';
  label.textContent = 'Running ' + modelLabel + refinerLabel + '…';
  if (modelId === 'claude') {
    status.textContent = 'This takes ~30–60 seconds';
  } else if (modelId === 'claude-haiku') {
    status.textContent = 'Claude Haiku grounded with OCR — ~10-20s';
  } else if (modelId === 'ocr-haiku') {
    status.textContent = 'EasyOCR + Haiku — ~3-5s';
  } else if (modelId === 'ocr-ollama') {
    status.textContent = 'EasyOCR + Ollama — ~5-10s';
  } else {
    status.textContent = 'First run may download the model (~hundreds of MB)' + (refiner !== 'none' ? ' · refiner adds ~2-8s' : '');
  }

  try {
    let url;
    if (modelId === 'claude') {
      url = '/api/suggest/' + encodeURIComponent(images[currentIdx].filename);
    } else if (modelId === 'claude-haiku') {
      url = '/api/suggest/' + encodeURIComponent(images[currentIdx].filename) + '?variant=haiku';
    } else if (modelId === 'ocr-haiku') {
      url = '/api/suggest-ocr-llm/haiku/' + encodeURIComponent(images[currentIdx].filename);
    } else if (modelId === 'ocr-ollama') {
      url = '/api/suggest-ocr-llm/ollama/' + encodeURIComponent(images[currentIdx].filename);
    } else {
      url = '/api/suggest-hf/' + encodeURIComponent(modelId) + '/' + encodeURIComponent(images[currentIdx].filename);
      if (refiner !== 'none') url += '?refine=' + encodeURIComponent(refiner);
    }
    const r = await fetch(url);
    if (!r.ok) { const e = await r.json(); throw new Error(e.detail || modelLabel + ' error'); }
    currentSuggestion = await r.json();
    images[currentIdx].has_suggestion = true;
    applyAISuggestion(currentSuggestion);
    let okMsg = modelLabel + refinerLabel + ' pre-fill applied — review and correct as needed ✓';
    if (currentSuggestion._refiner_error) {
      okMsg = modelLabel + ' applied (refiner failed: ' + currentSuggestion._refiner_error + ')';
    }
    status.textContent = okMsg;
    icon.textContent = '✅';
    label.textContent = 'Re-run auto-suggest';
    showRawOutput(currentSuggestion, modelLabel + refinerLabel);
  } catch(e) {
    status.textContent = '⚠️ ' + e.message;
    icon.textContent = '✨';
    label.textContent = 'Run auto-suggest';
  } finally {
    btn.disabled = false;
  }
}

function updateSuggestBtn() {
  const icon = document.getElementById('suggest-icon');
  const label = document.getElementById('suggest-label');
  if (images[currentIdx]?.has_suggestion) {
    icon.textContent = '🔄';
    label.textContent = 'Re-run auto-suggest';
  } else {
    icon.textContent = '✨';
    label.textContent = 'Run auto-suggest';
  }
}

// ── Fine-tune export ──────────────────────────────────────────────────────────
async function exportFinetuneData() {
  const prog = await (await fetch('/api/progress')).json();
  if (prog.pairs === 0) { showError('No AI+human pairs yet. Use Auto-suggest on some images first.', 'error'); return; }
  window.location.href = '/api/finetune-export';
}

// ── Optional section ──────────────────────────────────────────────────────────
function toggleOpt() {
  const body = document.getElementById('opt-body');
  const btn = document.getElementById('opt-toggle');
  body.classList.toggle('open');
  btn.textContent = (body.classList.contains('open') ? '▼' : '▶') + ' Optional fields';
}

// ── Progress / chips ──────────────────────────────────────────────────────────
function renderProgress() {
  const done = images.filter(i => i.status === 'annotated').length;
  const total = images.length;
  const pairs = images.filter(i => i.status === 'annotated' && i.has_suggestion).length;
  const pct = total > 0 ? (done/total*100).toFixed(0) : 0;
  document.getElementById('progress-fill').style.width = pct + '%';
  document.getElementById('progress-label').textContent = done + ' / ' + total + ' annotated (' + pct + '%)';
  document.getElementById('pairs-badge').textContent = '✨ ' + pairs + ' pair' + (pairs!==1?'s':'');
}

function renderChips() {
  const strip = document.getElementById('nav-chips');
  const max = 12;
  const start = Math.max(0, Math.min(currentIdx - 3, images.length - max));
  const end = Math.min(images.length, start + max);
  strip.innerHTML = '';
  for (let i = start; i < end; i++) {
    const img = images[i];
    const c = document.createElement('button');
    c.className = 'chip' +
      (i === currentIdx ? ' active' : '') +
      (img.status === 'annotated' ? ' done' : '') +
      (img.status === 'skipped' ? ' skipped' : '');
    c.textContent = i + 1;
    c.title = img.filename;
    c.onclick = () => loadImage(i);
    strip.appendChild(c);
  }
}

// ── Error banner ──────────────────────────────────────────────────────────────
function showError(msg, type) {
  const el = document.getElementById('error-banner');
  el.textContent = msg;
  el.className = type;
  el.style.display = 'block';
  el.scrollIntoView({behavior:'smooth', block:'nearest'});
}

function hideError() {
  const el = document.getElementById('error-banner');
  el.style.display = 'none';
}

// ── Image preview (PDF-style scroll + Cmd/Ctrl+wheel to zoom) ────────────────
const imgPanel = document.getElementById('img-panel');
const imgEl = document.getElementById('receipt-img');

imgPanel.addEventListener('wheel', e => {
  // Default: native vertical scroll (PDF-style)
  // Cmd/Ctrl+wheel: zoom in/out, anchored top-center
  if (e.ctrlKey || e.metaKey) {
    e.preventDefault();
    const prev = zoom;
    zoom = Math.max(0.5, Math.min(4, zoom + (e.deltaY > 0 ? -0.15 : 0.15)));
    if (Math.abs(zoom - prev) < 0.001) return;
    if (zoom <= 1) { panX = 0; }
    applyZoom();
  }
  // else: let the panel scroll natively — no preventDefault
}, {passive: false});

imgPanel.addEventListener('mousedown', e => {
  // Only allow drag-pan when zoomed beyond 1 (otherwise scroll handles vertical motion)
  if (zoom <= 1) return;
  dragging = true;
  dragStart = {x: e.clientX - panX, y: e.clientY - panY};
  imgPanel.style.cursor = 'grabbing';
  e.preventDefault();
});
window.addEventListener('mousemove', e => {
  if (!dragging) return;
  panX = e.clientX - dragStart.x;
  panY = e.clientY - dragStart.y;
  applyZoom();
});
window.addEventListener('mouseup', () => {
  dragging = false;
  imgPanel.style.cursor = zoom > 1 ? 'grab' : 'default';
});
imgPanel.addEventListener('dblclick', () => {
  zoom = 1; panX = 0; panY = 0;
  applyZoom();
  imgPanel.scrollTop = 0;
});

function applyZoom() {
  imgEl.style.transform = 'translate(' + panX + 'px,' + panY + 'px) scale(' + zoom + ')';
  imgPanel.style.cursor = zoom > 1 ? (dragging ? 'grabbing' : 'grab') : 'default';
}

// ── Keyboard shortcuts ────────────────────────────────────────────────────────
document.addEventListener('keydown', e => {
  if (e.ctrlKey || e.metaKey) {
    if (e.key === 's') { e.preventDefault(); saveAnnotation(); }
    else if (e.key === 'ArrowRight') { e.preventDefault(); skipCurrent(); }
    else if (e.key === 'ArrowLeft') { e.preventDefault(); navigate(-1); }
  }
});

// ── Util ──────────────────────────────────────────────────────────────────────
function esc(s) {
  return String(s).replace(/&/g,'&amp;').replace(/"/g,'&quot;').replace(/</g,'&lt;');
}

// ── Markdown view ────────────────────────────────────────────────────────────
function _fmtNum(v) {
  if (v == null || v === '') return '';
  const n = typeof v === 'number' ? v : parseFloat(v);
  return isNaN(n) ? String(v) : n.toFixed(2);
}
function _esc(s) { return String(s ?? '').replace(/[|]/g, '&#124;'); }

function collectFormLoose() {
  const items = [];
  document.querySelectorAll('.item-row').forEach((row, i) => {
    const name = (row.querySelector('.item-name').value || '').trim();
    if (!name) return;
    items.push({
      line_number: i + 1,
      name,
      quantity: parseFloat(row.querySelector('.item-qty').value) || 1,
      unit: row.querySelector('.item-unit').value || 'each',
      total: parseFloat(row.querySelector('.item-total').value) || 0,
    });
  });
  return {
    store: {
      name: (document.getElementById('store-name').value || '').trim(),
      branch: (document.getElementById('store-branch').value || '').trim() || undefined,
    },
    date: document.getElementById('date').value,
    time: document.getElementById('time').value || undefined,
    receipt_number: (document.getElementById('receipt-num').value || '').trim() || undefined,
    currency: (document.getElementById('currency').value || 'GBP').toUpperCase().trim(),
    subtotal: document.getElementById('subtotal').value ? parseFloat(document.getElementById('subtotal').value) : null,
    total: parseFloat(document.getElementById('total').value) || 0,
    payment: document.getElementById('payment').value ? { method: document.getElementById('payment').value } : undefined,
    items,
  };
}

function renderReceiptMarkdown(ann) {
  if (!ann || !ann.store?.name) return '*(fill in store name to render markdown view)*';
  const cur = ann.currency || 'GBP';
  const L = [];
  L.push('# 🧾 ' + ann.store.name);
  L.push('');
  if (ann.store.branch) {
    L.push('| | |');
    L.push('|---|---|');
    L.push('| **Branch** | ' + _esc(ann.store.branch) + ' |');
    L.push('');
  }
  L.push('## Transaction');
  L.push('');
  L.push('| | |');
  L.push('|---|---|');
  L.push('| **Date** | ' + _esc(ann.date || '—') + ' |');
  if (ann.time) L.push('| **Time** | ' + _esc(ann.time) + ' |');
  if (ann.receipt_number) L.push('| **Receipt #** | ' + _esc(ann.receipt_number) + ' |');
  L.push('| **Currency** | ' + _esc(cur) + ' |');
  L.push('');
  if (ann.items && ann.items.length) {
    L.push('## Items');
    L.push('');
    L.push('| # | Item | Qty | Unit | Total |');
    L.push('|---|---|---:|:---|---:|');
    ann.items.forEach(it => {
      L.push('| ' + (it.line_number ?? '') +
             ' | ' + _esc(it.name ?? '') +
             ' | ' + (it.quantity ?? '') +
             ' | ' + _esc(it.unit ?? '') +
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
    L.push('| **Method** | ' + _esc(ann.payment.method) + ' |');
    L.push('');
  }
  L.push('---');
  const today = new Date().toISOString().slice(0, 10);
  const n = (ann.items || []).length;
  L.push('*' + n + ' item' + (n !== 1 ? 's' : '') + ' · annotated ' + today + '*');
  return L.join('\\n');
}

function updateMarkdownView() {
  const ann = collectFormLoose();
  const md = renderReceiptMarkdown(ann);
  document.getElementById('md-text').textContent = md;
  const count = document.getElementById('md-item-count');
  if (count) count.textContent = ann.items.length ? '(' + ann.items.length + ' items)' : '';
}

async function copyMarkdown() {
  try {
    await navigator.clipboard.writeText(document.getElementById('md-text').textContent);
    const c = document.getElementById('md-item-count');
    const orig = c.textContent;
    c.textContent = 'copied ✓';
    setTimeout(() => { c.textContent = orig; }, 1200);
  } catch (e) {
    alert('Copy failed: ' + e.message);
  }
}

function downloadMarkdown() {
  const text = document.getElementById('md-text').textContent;
  const blob = new Blob([text], { type: 'text/markdown' });
  const a = document.createElement('a');
  a.href = URL.createObjectURL(blob);
  const store = ((document.getElementById('store-name').value || 'receipt').trim() || 'receipt')
    .toLowerCase().replace(/[^a-z0-9]+/g, '-').replace(/^-|-$/g, '').slice(0, 30);
  const date = document.getElementById('date').value || 'undated';
  a.download = date + '_' + store + '.md';
  document.body.appendChild(a);
  a.click();
  setTimeout(() => { URL.revokeObjectURL(a.href); a.remove(); }, 500);
}

function showRawOutput(obj, modelTag) {
  const pre = document.getElementById('raw-output-text');
  const tag = document.getElementById('raw-output-model');
  const panel = document.getElementById('raw-output-panel');
  if (!pre || !tag || !panel) return;
  if (!obj) {
    pre.textContent = '(no AI run yet)';
    tag.textContent = '—';
    panel.open = false;
    return;
  }
  tag.textContent = modelTag || 'AI';
  try {
    pre.textContent = JSON.stringify(obj, null, 2);
  } catch (e) {
    pre.textContent = String(obj);
  }
  panel.open = true;
}

async function copyRawOutput() {
  const pre = document.getElementById('raw-output-text');
  if (!pre) return;
  try {
    await navigator.clipboard.writeText(pre.textContent);
    const tag = document.getElementById('raw-output-model');
    const orig = tag.textContent;
    tag.textContent = 'copied ✓';
    setTimeout(() => { tag.textContent = orig; }, 1200);
  } catch (e) {
    alert('Copy failed: ' + e.message);
  }
}

// ── Start ─────────────────────────────────────────────────────────────────────
init();
</script>
</body>
</html>"""


# ── Entry point ───────────────────────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser(description="Manual receipt annotation tool")
    parser.add_argument("--raw-dir", required=True)
    parser.add_argument("--out-dir", required=True)
    parser.add_argument("--schema", required=True)
    parser.add_argument("--port", type=int, default=7860)
    parser.add_argument("--no-ocr", action="store_true", help="Disable OCR augmentation")
    parser.add_argument(
        "--ocr-engine",
        choices=["easyocr", "paddleocr"],
        default="easyocr",
        help="OCR engine for grounding the VLM prompt (default: easyocr)",
    )
    parser.add_argument(
        "--warmup",
        choices=["fast", "full", "none"],
        default="fast",
        help="Which models to preload at startup. fast=Donut+LayoutLMv3, full=+TrOCR+Qwen2VL, none=lazy load",
    )
    args = parser.parse_args()

    global RAW_DIR, OUT_DIR, SCHEMA, SCHEMA_JSON, VALIDATOR, CLAUDE_PATH, OCR_ENABLED, OCR_ENGINE, WARMUP_PROFILE
    OCR_ENABLED = not args.no_ocr
    OCR_ENGINE = args.ocr_engine
    WARMUP_PROFILE = args.warmup
    RAW_DIR = Path(args.raw_dir).expanduser().resolve()
    OUT_DIR = Path(args.out_dir).expanduser().resolve()
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    if not RAW_DIR.is_dir():
        raise SystemExit(f"--raw-dir not found: {RAW_DIR}")

    schema_path = Path(args.schema).expanduser().resolve()
    SCHEMA_JSON = schema_path.read_text()
    SCHEMA = json.loads(SCHEMA_JSON)
    VALIDATOR = jsonschema.Draft202012Validator(SCHEMA)

    CLAUDE_PATH = shutil.which("claude")
    if not CLAUDE_PATH:
        # Try common locations
        for candidate in [
            Path.home() / ".local/bin/claude",
            Path("/usr/local/bin/claude"),
        ]:
            if candidate.exists():
                CLAUDE_PATH = str(candidate)
                break

    load_existing()

    n_raw = len(get_raw_images())
    n_done = len(annotated)
    print("=" * 52)
    print("  🧾 Receipt Annotator")
    print("=" * 52)
    print(f"  Raw images : {RAW_DIR}  ({n_raw} found)")
    print(f"  Output     : {OUT_DIR}")
    print(f"  Progress   : {n_done} / {n_raw + n_done} annotated")
    print(f"  Claude CLI : {CLAUDE_PATH or '⚠ not found — auto-suggest disabled'}")
    print(f"  OCR engine : {OCR_ENGINE if OCR_ENABLED else 'disabled'}")
    print(f"  URL        : http://127.0.0.1:{args.port}")
    print("=" * 52)

    Timer(1.2, lambda: webbrowser.open(f"http://127.0.0.1:{args.port}")).start()
    uvicorn.run(app, host="127.0.0.1", port=args.port, log_level="warning")


if __name__ == "__main__":
    main()
