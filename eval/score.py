"""
eval/score.py — Metrics + scoring module for the receipt-OCR benchmark.

Pure functions, no I/O dependencies.  Import and call from benchmark.py or tests.
"""
from __future__ import annotations

import random
import re
from typing import Optional

from rapidfuzz import fuzz

# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

_CURRENCY_SYMBOL_RE = re.compile(r"[^\d.,\-]")
_THOUSANDS_RE = re.compile(r"(?<=\d),(?=\d{3}(?:[.,]|$))")


def _parse_amount(value) -> Optional[float]:
    """Strip currency symbols / thousands separators and return float, or None."""
    if value is None:
        return None
    if isinstance(value, (int, float)):
        return float(value)
    s = str(value).strip()
    # Remove anything that is not digit, dot, comma, minus
    s = _CURRENCY_SYMBOL_RE.sub("", s).strip()
    if not s:
        return None
    # Remove thousands separators (comma between digit groups)
    s = _THOUSANDS_RE.sub("", s)
    # Normalise last comma as decimal separator (e.g. "1.234,56" → "1234.56")
    if "," in s and "." in s:
        s = s.replace(",", "")
    elif "," in s:
        s = s.replace(",", ".")
    try:
        return float(s)
    except ValueError:
        return None


def _normalise_date(d) -> str:
    """Return YYYY-MM-DD string, or '' on failure."""
    if not d:
        return ""
    s = str(d).strip()
    # Already ISO
    if re.match(r"^\d{4}-\d{2}-\d{2}$", s):
        return s
    # DD/MM/YYYY or MM/DD/YYYY — heuristic: treat as DD/MM/YYYY
    m = re.match(r"^(\d{1,2})[/\-\.](\d{1,2})[/\-\.](\d{4})$", s)
    if m:
        a, b, yyyy = m.groups()
        return f"{yyyy}-{int(b):02d}-{int(a):02d}"
    # YYYY/MM/DD
    m = re.match(r"^(\d{4})[/\-\.](\d{1,2})[/\-\.](\d{1,2})$", s)
    if m:
        yyyy, mm, dd = m.groups()
        return f"{yyyy}-{int(mm):02d}-{int(dd):02d}"
    return s


def _store_name(record: dict) -> str:
    store = record.get("store") or {}
    if isinstance(store, dict):
        return str(store.get("name") or "").strip().lower()
    return str(store).strip().lower()


def _store_branch(record: dict) -> str:
    store = record.get("store") or {}
    if isinstance(store, dict):
        return str(store.get("branch") or "").strip().lower()
    return ""


# ---------------------------------------------------------------------------
# Function 1: score_receipt
# ---------------------------------------------------------------------------

def score_receipt(pred: dict, gt: dict) -> dict:
    """Compare a single prediction dict against a ground-truth dict.

    Both dicts should conform to GroceryReceipt schema (or a normalised form).
    Returns a flat metrics dict.
    """
    # ---- store ----
    pred_store = _store_name(pred)
    gt_store   = _store_name(gt)
    store_match = fuzz.partial_ratio(pred_store, gt_store) >= 80 if (pred_store or gt_store) else True

    # ---- branch ----
    pred_branch = _store_branch(pred)
    gt_branch   = _store_branch(gt)
    if not pred_branch and not gt_branch:
        branch_match = True
    else:
        branch_match = fuzz.partial_ratio(pred_branch, gt_branch) >= 80

    # ---- date ----
    pred_date = _normalise_date(pred.get("date"))
    gt_date   = _normalise_date(gt.get("date"))
    date_exact = bool(pred_date and gt_date and pred_date == gt_date)

    # ---- currency ----
    pred_cur = str(pred.get("currency") or "").strip().upper()
    gt_cur   = str(gt.get("currency")   or "").strip().upper()
    currency_exact = bool(pred_cur and gt_cur and pred_cur == gt_cur)

    # ---- total ----
    pred_total = _parse_amount(pred.get("total"))
    gt_total   = _parse_amount(gt.get("total"))
    if pred_total is not None and gt_total is not None:
        denom = max(abs(gt_total), 1.0)
        total_within = abs(pred_total - gt_total) / denom <= 0.02
    else:
        total_within = False

    # ---- items — greedy bipartite matching ----
    pred_items = pred.get("items") or []
    gt_items   = gt.get("items")   or []

    n_pred = len(pred_items)
    n_gt   = len(gt_items)

    matched_pairs: list[tuple[int, int]] = []

    if n_pred > 0 and n_gt > 0:
        # Build candidate (score, pred_idx, gt_idx) list
        candidates = []
        for pi, pit in enumerate(pred_items):
            pred_name = str(pit.get("name") or "").strip().lower()
            pred_item_total = _parse_amount(pit.get("total"))
            for gi, git in enumerate(gt_items):
                gt_name = str(git.get("name") or "").strip().lower()
                gt_item_total = _parse_amount(git.get("total"))

                name_score = fuzz.token_set_ratio(pred_name, gt_name)
                if name_score < 70:
                    continue

                # If both have totals, require numeric match within 2%
                if pred_item_total is not None and gt_item_total is not None:
                    denom = max(abs(gt_item_total), 1.0)
                    if abs(pred_item_total - gt_item_total) / denom > 0.02:
                        continue

                candidates.append((name_score, pi, gi))

        # Sort by name score descending, then greedy assign
        candidates.sort(key=lambda x: -x[0])
        used_pred: set[int] = set()
        used_gt: set[int] = set()
        for score, pi, gi in candidates:
            if pi in used_pred or gi in used_gt:
                continue
            matched_pairs.append((pi, gi))
            used_pred.add(pi)
            used_gt.add(gi)

    matched = len(matched_pairs)
    recall    = matched / n_gt   if n_gt   > 0 else 0.0
    precision = matched / n_pred if n_pred > 0 else 0.0

    if precision + recall > 0:
        items_f1 = 2 * precision * recall / (precision + recall)
    else:
        items_f1 = 0.0

    return {
        "store_match":     store_match,
        "branch_match":    branch_match,
        "date_exact":      date_exact,
        "currency_exact":  currency_exact,
        "total_within":    total_within,
        "items_recall":    round(recall, 4),
        "items_precision": round(precision, 4),
        "items_f1":        round(items_f1, 4),
        "n_items_pred":    n_pred,
        "n_items_gt":      n_gt,
        "_matched_pairs":  matched_pairs,
    }


# ---------------------------------------------------------------------------
# Function 2: aggregate_scores
# ---------------------------------------------------------------------------

def aggregate_scores(per_receipt: list[dict]) -> dict:
    """Mean of each scalar metric across a list of score_receipt results.

    Booleans are treated as 0/1 (accuracy).
    Adds overall_f1, n, and optional latency percentiles.
    """
    if not per_receipt:
        return {"n": 0}

    bool_metrics  = ["store_match", "branch_match", "date_exact", "currency_exact", "total_within"]
    float_metrics = ["items_recall", "items_precision", "items_f1"]

    agg: dict = {}
    n = len(per_receipt)

    for key in bool_metrics:
        vals = [float(r[key]) for r in per_receipt if key in r]
        agg[f"{key}_rate"] = sum(vals) / len(vals) if vals else 0.0

    for key in float_metrics:
        vals = [r[key] for r in per_receipt if key in r]
        agg[f"{key}_mean"] = sum(vals) / len(vals) if vals else 0.0

    # overall F1 across the five pillars
    agg["overall_f1"] = sum([
        agg.get("store_match_rate",    0.0),
        agg.get("date_exact_rate",     0.0),
        agg.get("currency_exact_rate", 0.0),
        agg.get("total_within_rate",   0.0),
        agg.get("items_f1_mean",       0.0),
    ]) / 5.0

    agg["n"] = n

    # Latency (optional)
    latencies = [r["_latency_ms"] for r in per_receipt if "_latency_ms" in r]
    if latencies:
        latencies_sorted = sorted(latencies)
        agg["latency_mean_ms"] = sum(latencies_sorted) / len(latencies_sorted)
        mid = len(latencies_sorted) // 2
        agg["latency_p50_ms"] = (
            latencies_sorted[mid]
            if len(latencies_sorted) % 2 == 1
            else (latencies_sorted[mid - 1] + latencies_sorted[mid]) / 2
        )

    return agg


# ---------------------------------------------------------------------------
# Function 3: holdout_split
# ---------------------------------------------------------------------------

def holdout_split(
    annotations: list[dict],
    test_size: int = 4,
    seed: int = 42,
) -> tuple[list[int], list[int]]:
    """Return (train_indices, test_indices) — deterministic shuffle.

    test_size must be < len(annotations).
    """
    assert test_size < len(annotations), (
        f"test_size={test_size} must be less than len(annotations)={len(annotations)}"
    )
    indices = list(range(len(annotations)))
    rng = random.Random(seed)
    rng.shuffle(indices)
    test_indices  = sorted(indices[:test_size])
    train_indices = sorted(indices[test_size:])
    return train_indices, test_indices


# ---------------------------------------------------------------------------
# Function 4: cord_to_schema
# ---------------------------------------------------------------------------

def cord_to_schema(cord_record: dict) -> Optional[dict]:
    """Map a CORD annotation record to GroceryReceipt schema.

    CORD records in this project have already been converted to near-schema
    shape by fetch_public.py.  This function handles both:
      - Pre-converted records (have 'items', 'total', 'store' keys) — pass-through
      - Raw CORD records (have 'valid_line' array) — full mapping

    Returns None if the record cannot be mapped (e.g. completely empty).
    """
    if not isinstance(cord_record, dict):
        return None

    # ── Case A: already in schema shape (pre-converted by fetch_public.py) ──
    if cord_record.get("items") is not None and "valid_line" not in cord_record:
        # Patch sentinel date
        out = dict(cord_record)
        if out.get("date") in ("1970-01-01", "", None):
            out["date"] = None
        # Ensure currency defaults to KRW for CORD
        if not out.get("currency"):
            out["currency"] = "KRW"
        return out

    # ── Case B: raw CORD shape with valid_line ──
    valid_line = cord_record.get("valid_line")
    if not valid_line:
        # Try case A pass-through if items exist
        if cord_record.get("items"):
            return cord_to_schema({**cord_record, **{"valid_line": None}})
        return None

    store_name_parts: list[str] = []
    date_val: Optional[str] = None
    total_val: Optional[float] = None
    subtotal_val: Optional[float] = None
    items: list[dict] = []

    # Group lines by category to pair menu.nm / menu.price / menu.cnt
    # Each entry in valid_line: {words: [{text, ...}], category: str, line_idx?: int}
    menu_by_line: dict[int, dict] = {}  # line_idx -> {nm, price, cnt}
    auto_line_idx = 0

    for entry in valid_line:
        category = entry.get("category", "")
        words = entry.get("words", [])
        text = " ".join(w.get("text", "") for w in words).strip()
        line_idx = entry.get("line_idx", auto_line_idx)
        auto_line_idx += 1

        if category in ("store.name", "store_name"):
            store_name_parts.append(text)
        elif category in ("date", "transaction_date"):
            date_val = _normalise_date(text) or date_val
        elif category == "total.total_price":
            total_val = _parse_amount(text) or total_val
        elif category in ("sub_total.subtotal_price", "subtotal"):
            subtotal_val = _parse_amount(text) or subtotal_val
        elif category == "menu.nm":
            if line_idx not in menu_by_line:
                menu_by_line[line_idx] = {}
            menu_by_line[line_idx]["nm"] = text
        elif category == "menu.price":
            if line_idx not in menu_by_line:
                menu_by_line[line_idx] = {}
            menu_by_line[line_idx]["price"] = _parse_amount(text)
        elif category == "menu.cnt":
            if line_idx not in menu_by_line:
                menu_by_line[line_idx] = {}
            menu_by_line[line_idx]["cnt"] = _parse_amount(text)

    # Build items list from menu groups
    for line_num, (line_idx, menu) in enumerate(sorted(menu_by_line.items()), start=1):
        name = menu.get("nm", "").strip()
        if not name:
            continue
        qty   = menu.get("cnt") or 1.0
        price = menu.get("price")
        items.append({
            "line_number": line_num,
            "name": name,
            "quantity": qty,
            "unit": "each",
            "total": price if price is not None else 0.0,
        })

    store_name = " ".join(store_name_parts).strip() or "UNKNOWN"

    return {
        "store": {"name": store_name},
        "date": date_val,
        "currency": "KRW",
        "total": total_val or 0.0,
        "subtotal": subtotal_val,
        "items": items,
    }


# ---------------------------------------------------------------------------
# Function 5: format_pred_for_scoring
# ---------------------------------------------------------------------------

def format_pred_for_scoring(raw_pred: dict) -> dict:
    """Normalise a model's raw output dict for use with score_receipt.

    - Ensures store.name, store.branch, date, currency, total, items exist
    - Strips currency symbols / thousands separators from numeric strings
    - Lowercases + trims store / item names
    - If _error present → returns a clearly-failed zero-score result
    """
    _failed: dict = {
        "store": {"name": "", "branch": ""},
        "date": "",
        "currency": "",
        "total": 0.0,
        "items": [],
        "_normalised": True,
        "_failed": True,
    }

    if not isinstance(raw_pred, dict):
        return _failed

    if raw_pred.get("_error"):
        return _failed

    # ---- store ----
    store_block = raw_pred.get("store") or {}
    if isinstance(store_block, dict):
        store_name   = str(store_block.get("name")   or "").strip().lower()
        store_branch = str(store_block.get("branch") or "").strip().lower()
    else:
        store_name   = str(raw_pred.get("store_name") or store_block or "").strip().lower()
        store_branch = ""

    # ---- date ----
    date_val = _normalise_date(raw_pred.get("date"))
    if date_val == "1970-01-01":
        date_val = ""

    # ---- currency ----
    currency = str(raw_pred.get("currency") or "").strip().upper()

    # ---- total ----
    total = _parse_amount(raw_pred.get("total")) or 0.0

    # ---- items ----
    items_raw = raw_pred.get("items") or []
    items = []
    for i, item in enumerate(items_raw):
        if not isinstance(item, dict):
            continue
        name = str(item.get("name") or item.get("nm") or "").strip().lower()
        item_total = _parse_amount(item.get("total") or item.get("price"))
        try:
            qty = float(item.get("quantity") or item.get("qty") or item.get("count") or 1.0)
        except (TypeError, ValueError):
            qty = 1.0
        items.append({
            "line_number": item.get("line_number") or (i + 1),
            "name": name,
            "quantity": qty,
            "unit": item.get("unit") or "each",
            "total": item_total if item_total is not None else 0.0,
        })

    return {
        "store": {"name": store_name, "branch": store_branch},
        "date": date_val,
        "currency": currency,
        "total": total,
        "items": items,
        "_normalised": True,
    }
