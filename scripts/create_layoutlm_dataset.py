"""
Convert receipt annotations (JSONL) into a HuggingFace Dataset for LayoutLMv3 NER.

Usage:
  uv run python scripts/create_layoutlm_dataset.py \
      --annotations data/annotations.jsonl \
      --images-dir data/images/ \
      --out-dir data/layoutlm_dataset/

Each JSONL record is one annotated GroceryReceipt (see schema.json).
EasyOCR extracts words + bboxes; rapidfuzz maps them to BIO labels.
"""
from __future__ import annotations

import argparse
import json
import sys
from collections import Counter
from pathlib import Path
from typing import Any

# ---------------------------------------------------------------------------
# Label constants
# ---------------------------------------------------------------------------

LABEL_LIST = ["O", "B-STORE", "I-STORE", "B-DATE", "B-TOTAL", "B-ITEM", "I-ITEM", "B-PRICE"]
LABEL2ID = {l: i for i, l in enumerate(LABEL_LIST)}

FUZZY_THRESHOLD = 85  # rapidfuzz partial_ratio minimum


# ---------------------------------------------------------------------------
# OCR helpers
# ---------------------------------------------------------------------------

def run_easyocr(image_path: Path, reader: Any) -> list[dict]:
    """
    Run EasyOCR on *image_path* and return a list of dicts:
        {word: str, bbox: [x0, y0, x1, y1] (0-1000 normalized), confidence: float}
    EasyOCR returns [[points], text, conf] where points is a list of 4 (x,y) corners.
    We normalise to the image dimensions.
    """
    from PIL import Image

    img = Image.open(image_path).convert("RGB")
    w, h = img.size

    results = reader.readtext(str(image_path))

    tokens: list[dict] = []
    for (points, text, conf) in results:
        text = text.strip()
        if not text:
            continue
        xs = [p[0] for p in points]
        ys = [p[1] for p in points]
        x0 = int(min(xs) / w * 1000)
        y0 = int(min(ys) / h * 1000)
        x1 = int(max(xs) / w * 1000)
        y1 = int(max(ys) / h * 1000)
        # Clamp to [0, 1000]
        x0, x1 = max(0, min(x0, 1000)), max(0, min(x1, 1000))
        y0, y1 = max(0, min(y0, 1000)), max(0, min(y1, 1000))
        tokens.append({"word": text, "bbox": [x0, y0, x1, y1], "confidence": float(conf)})

    return tokens


# ---------------------------------------------------------------------------
# Ground-truth extraction
# ---------------------------------------------------------------------------

def extract_gt_phrases(record: dict) -> list[tuple[str, str]]:
    """
    Return a list of (phrase, entity_type) from the GroceryReceipt record.
    entity_type values: STORE, DATE, TOTAL, ITEM, PRICE
    """
    phrases: list[tuple[str, str]] = []
    store = record.get("store", {})
    if store.get("name"):
        phrases.append((str(store["name"]), "STORE"))
    if record.get("date"):
        phrases.append((str(record["date"]), "DATE"))
    if record.get("total") is not None:
        phrases.append((f"{record['total']:.2f}", "TOTAL"))
    for item in record.get("items", []):
        if item.get("name"):
            phrases.append((str(item["name"]), "ITEM"))
        if item.get("total") is not None:
            phrases.append((f"{item['total']:.2f}", "PRICE"))
    return phrases


# ---------------------------------------------------------------------------
# BIO labelling via fuzzy matching
# ---------------------------------------------------------------------------

def assign_bio_labels(
    tokens: list[dict],
    gt_phrases: list[tuple[str, str]],
) -> list[str]:
    """
    For each OCR token, find the best matching GT phrase using rapidfuzz.
    Handles multi-word phrases by trying to match spans of consecutive tokens.

    Returns a list of BIO label strings, one per token.
    """
    from rapidfuzz import fuzz

    n = len(tokens)
    labels = ["O"] * n
    words = [t["word"] for t in tokens]

    for phrase, entity in gt_phrases:
        phrase_words = phrase.split()
        span_len = len(phrase_words)
        best_score = 0.0
        best_start = -1

        # Try every window of size span_len (±1 to handle OCR splits)
        for window in [span_len, span_len - 1, span_len + 1]:
            if window <= 0:
                continue
            for start in range(n - window + 1):
                candidate = " ".join(words[start : start + window])
                score = fuzz.partial_ratio(phrase.lower(), candidate.lower())
                if score > best_score:
                    best_score = float(score)
                    best_start = start
                    best_window = window

        if best_score >= FUZZY_THRESHOLD and best_start >= 0:
            # Assign BIO tags; don't overwrite already-assigned labels
            for idx in range(best_start, best_start + best_window):
                if idx >= n:
                    break
                if labels[idx] != "O":
                    continue
                if entity == "STORE":
                    labels[idx] = "B-STORE" if idx == best_start else "I-STORE"
                elif entity == "DATE":
                    labels[idx] = "B-DATE"
                elif entity == "TOTAL":
                    labels[idx] = "B-TOTAL"
                elif entity == "ITEM":
                    labels[idx] = "B-ITEM" if idx == best_start else "I-ITEM"
                elif entity == "PRICE":
                    labels[idx] = "B-PRICE"

    return labels


# ---------------------------------------------------------------------------
# Per-record processing
# ---------------------------------------------------------------------------

def resolve_image_path(record: dict, images_dir: Path) -> Path | None:
    """Resolve the image path from metadata.image_path or images_dir."""
    meta = record.get("metadata", {})
    img_rel = meta.get("image_path")
    if img_rel:
        p = Path(img_rel)
        if p.is_absolute() and p.exists():
            return p
        # Try relative to images_dir
        candidate = images_dir / p
        if candidate.exists():
            return candidate
    return None


def process_record(
    record: dict,
    images_dir: Path,
    reader: Any,
) -> dict | None:
    """
    Process one JSONL record.  Returns a dict with columns for the HF Dataset,
    or None if the image cannot be found.
    """
    img_path = resolve_image_path(record, images_dir)
    if img_path is None:
        print(f"  [WARN] image not found for record, skipping.", file=sys.stderr)
        return None

    tokens = run_easyocr(img_path, reader)
    if not tokens:
        print(f"  [WARN] EasyOCR returned no tokens for {img_path}", file=sys.stderr)
        return None

    gt_phrases = extract_gt_phrases(record)
    labels_str = assign_bio_labels(tokens, gt_phrases)
    label_ids = [LABEL2ID[l] for l in labels_str]

    return {
        "image_path": str(img_path),
        "words": [t["word"] for t in tokens],
        "boxes": [t["bbox"] for t in tokens],
        "labels": label_ids,
    }


# ---------------------------------------------------------------------------
# Dataset builder
# ---------------------------------------------------------------------------

def build_dataset(
    annotations_path: Path,
    images_dir: Path,
    limit: int | None,
    indices: Path | None = None,
) -> list[dict]:
    """Read JSONL, run OCR + labelling, return list of example dicts."""
    import easyocr

    # Load optional index filter
    keep: set[int] | None = None
    if indices is not None and indices.is_file():
        with indices.open() as f:
            keep = set(json.load(f))
        print(f"[indices] filtering to {len(keep)} record indices from {indices}")

    print("[init] Loading EasyOCR reader (first call downloads models)…")
    reader = easyocr.Reader(["en"], gpu=False, verbose=False)

    examples: list[dict] = []
    skipped = 0
    record_idx = 0  # 0-based index across non-empty lines

    with open(annotations_path) as fh:
        for lineno, line in enumerate(fh, 1):
            line = line.strip()
            if not line:
                continue
            if limit is not None and len(examples) >= limit:
                break
            try:
                record = json.loads(line)
            except json.JSONDecodeError as exc:
                print(f"  [WARN] line {lineno}: JSON parse error — {exc}", file=sys.stderr)
                skipped += 1
                record_idx += 1
                continue

            if keep is not None and record_idx not in keep:
                record_idx += 1
                continue

            result = process_record(record, images_dir, reader)
            if result is None:
                skipped += 1
            else:
                examples.append(result)
                print(f"  [{len(examples)}] {result['image_path']}  ({len(result['words'])} words)")
            record_idx += 1

    print(f"\n[done] {len(examples)} examples processed, {skipped} skipped.")
    return examples


def save_dataset(examples: list[dict], out_dir: Path, label_list: list[str]) -> None:
    """Save HuggingFace Dataset + label_list.json to out_dir."""
    from datasets import Dataset

    out_dir.mkdir(parents=True, exist_ok=True)

    ds = Dataset.from_list(examples)
    ds.save_to_disk(str(out_dir))
    print(f"[save] Dataset saved to {out_dir}  ({len(ds)} examples)")

    label_path = out_dir / "label_list.json"
    label_path.write_text(json.dumps(label_list, indent=2))
    print(f"[save] Label list saved to {label_path}")


def print_summary(examples: list[dict]) -> None:
    """Print dataset statistics."""
    total_words = sum(len(e["words"]) for e in examples)
    label_counter: Counter = Counter()
    for e in examples:
        for lid in e["labels"]:
            label_counter[LABEL_LIST[lid]] += 1

    print(f"\n{'='*50}")
    print(f"  Examples  : {len(examples)}")
    print(f"  Total words: {total_words}")
    print(f"  Label distribution:")
    for label in LABEL_LIST:
        count = label_counter.get(label, 0)
        pct = 100 * count / max(total_words, 1)
        print(f"    {label:<12}  {count:>6}  ({pct:.1f}%)")
    print(f"{'='*50}")


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Convert receipt annotations to a LayoutLMv3 NER dataset.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument(
        "--annotations",
        type=Path,
        default=Path("data/annotations.jsonl"),
        help="Path to the JSONL annotations file.",
    )
    parser.add_argument(
        "--images-dir",
        type=Path,
        default=Path("data/images"),
        help="Base directory for resolving relative image paths.",
    )
    parser.add_argument(
        "--out-dir",
        type=Path,
        default=Path("data/layoutlm_dataset"),
        help="Output directory for the HuggingFace Dataset.",
    )
    parser.add_argument(
        "--limit",
        type=int,
        default=None,
        metavar="N",
        help="Process at most N records (useful for testing).",
    )
    parser.add_argument(
        "--indices",
        type=Path,
        default=None,
        help="Path to a JSON file containing a list of integer record indices. "
             "Only records at these positions in --annotations are processed.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()

    if not args.annotations.exists():
        print(
            f"[ERROR] Annotations file not found: {args.annotations}\n"
            "Run annotation pipeline first or supply --annotations PATH.",
            file=sys.stderr,
        )
        sys.exit(1)

    examples = build_dataset(args.annotations, args.images_dir, args.limit, args.indices)

    if not examples:
        print("[ERROR] No examples produced. Check annotations and image paths.", file=sys.stderr)
        sys.exit(1)

    save_dataset(examples, args.out_dir, LABEL_LIST)
    print_summary(examples)


if __name__ == "__main__":
    main()
