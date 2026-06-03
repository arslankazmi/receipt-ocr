"""
annotate_my_receipts.py — Annotate receipt images using claude CLI (base64 stdin approach).

Usage:
  python scripts/annotate_my_receipts.py \
    --raw-dir /path/to/raw/ \
    --out-dir /path/to/annotated/ \
    [--schema schema.json] \
    [--dry-run] \
    [--model claude-sonnet-4-6] \
    [--limit N]

Invocation confirmed:
  echo '<json message>' | claude --print
  where message = {"role":"user","content":[{"type":"image","source":{...}},{"type":"text","text":"..."}]}
"""

from __future__ import annotations

import argparse
import base64
import json
import logging
import re
import shutil
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path

import jsonschema

# ---------------------------------------------------------------------------
# Public helper functions (imported by tests)
# ---------------------------------------------------------------------------

def make_slug(store_name: str) -> str:
    """Convert store name to URL-safe slug, max 20 chars."""
    slug = re.sub(r"[^a-z0-9]+", "-", store_name.lower().strip())
    return slug[:20].strip("-")


def format_total(total: float) -> str:
    """Format total as string with dash separator, e.g. 18.5 → '18-50'."""
    return f"{float(total):.2f}".replace(".", "-")


def derive_filename(date: str, store_name: str, total: float, existing: set[str]) -> str:
    """
    Build output filename. Resolves collisions by appending -2, -3, etc.
    Returns filename without directory prefix.
    """
    slug = make_slug(store_name)
    total_str = format_total(total)
    base = f"{date}_{slug}_{total_str}.jpg"
    if base not in existing:
        return base
    n = 2
    while True:
        stem = base[: -len(".jpg")]
        candidate = f"{stem}-{n}.jpg"
        if candidate not in existing:
            return candidate
        n += 1


def strip_markdown_fences(text: str) -> str:
    """
    Extract JSON from response text. Handles:
    - ```json ... ``` fences (with or without trailing text)
    - ``` ... ``` fences
    - Raw JSON without fences
    - Responses with explanatory text before/after the JSON block
    """
    text = text.strip()

    # Try to extract from fenced code block (handles trailing text after closing fence)
    fence_match = re.search(r"```(?:json)?\s*([\s\S]*?)```", text)
    if fence_match:
        candidate = fence_match.group(1).strip()
        # Only return if it looks like JSON
        if candidate.startswith("{") or candidate.startswith("["):
            return candidate

    # Try to find a JSON object/array directly in the text
    json_match = re.search(r"(\{[\s\S]*\}|\[[\s\S]*\])", text)
    if json_match:
        return json_match.group(1).strip()

    return text


# ---------------------------------------------------------------------------
# Claude invocation
# ---------------------------------------------------------------------------

EXTRACTION_PROMPT = (
    "Extract this receipt as JSON conforming exactly to this schema. "
    "Return JSON only — no markdown fences, no explanation.\n"
    "For date: YYYY-MM-DD format. If date not visible, use today's date (2026-05-20).\n"
    "For currency: GBP for UK receipts.\n"
    "Schema:\n{schema_json}"
)

RETRY_PROMPT = (
    "Your previous response was not valid JSON. "
    "Return ONLY a JSON object, nothing else."
)


def call_claude(
    image_path: Path,
    prompt: str,
    model: str,
    timeout: int = 120,
) -> str:
    """
    Call claude CLI with image + prompt via base64 JSON stdin.
    Returns raw stdout text.
    """
    media_type = "image/jpeg" if image_path.suffix.lower() in (".jpg", ".jpeg") else "image/png"
    img_b64 = base64.b64encode(image_path.read_bytes()).decode()

    message = json.dumps({
        "role": "user",
        "content": [
            {
                "type": "image",
                "source": {
                    "type": "base64",
                    "media_type": media_type,
                    "data": img_b64,
                },
            },
            {"type": "text", "text": prompt},
        ],
    })

    result = subprocess.run(
        ["claude", "--print", "--model", model],
        input=message,
        capture_output=True,
        text=True,
        timeout=timeout,
    )
    if result.returncode != 0:
        raise RuntimeError(
            f"claude exited {result.returncode}: {result.stderr[:400]}"
        )
    return result.stdout.strip()


def call_claude_retry(image_path: Path, prompt: str, model: str) -> dict:
    """
    Call claude, parse JSON. On failure retry once with a correction prompt.
    Returns parsed dict.
    Raises ValueError if both attempts fail.
    """
    raw = call_claude(image_path, prompt, model)
    cleaned = strip_markdown_fences(raw)
    try:
        return json.loads(cleaned)
    except json.JSONDecodeError:
        pass

    # Retry: send correction as text-only (no image needed)
    retry_message = json.dumps({
        "role": "user",
        "content": [
            {
                "type": "image",
                "source": {
                    "type": "base64",
                    "media_type": "image/jpeg" if image_path.suffix.lower() in (".jpg", ".jpeg") else "image/png",
                    "data": base64.b64encode(image_path.read_bytes()).decode(),
                },
            },
            {"type": "text", "text": RETRY_PROMPT},
        ],
    })
    retry_result = subprocess.run(
        ["claude", "--print", "--model", model],
        input=retry_message,
        capture_output=True,
        text=True,
        timeout=120,
    )
    if retry_result.returncode != 0:
        raise ValueError(f"Retry failed: {retry_result.stderr[:200]}")
    cleaned2 = strip_markdown_fences(retry_result.stdout.strip())
    try:
        return json.loads(cleaned2)
    except json.JSONDecodeError as exc:
        raise ValueError(f"JSON parse failed after retry: {exc}") from exc


# ---------------------------------------------------------------------------
# Validation
# ---------------------------------------------------------------------------

def validate_annotation(annotation: dict, validator: jsonschema.Draft202012Validator) -> list[str]:
    """Return list of validation error messages (empty = valid)."""
    errors = list(validator.iter_errors(annotation))
    return [e.message for e in errors]


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".webp"}


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description="Annotate receipt images using Claude")
    parser.add_argument("--raw-dir", required=True, type=Path, help="Directory of raw receipt images")
    parser.add_argument("--out-dir", required=True, type=Path, help="Output directory for annotated results")
    parser.add_argument("--schema", default="schema.json", type=Path, help="Path to JSON schema file")
    parser.add_argument("--dry-run", action="store_true", help="Do not move files or write outputs")
    parser.add_argument("--model", default="claude-sonnet-4-6", help="Claude model to use")
    parser.add_argument("--limit", type=int, default=None, help="Max number of images to process")
    return parser.parse_args(argv)


def main(argv=None):
    args = parse_args(argv)

    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    log = logging.getLogger(__name__)

    # Load schema
    schema_path = args.schema if args.schema.is_absolute() else Path.cwd() / args.schema
    if not schema_path.exists():
        log.error(f"Schema not found: {schema_path}")
        sys.exit(1)
    schema = json.loads(schema_path.read_text())
    validator = jsonschema.Draft202012Validator(schema)
    schema_json = json.dumps(schema, indent=2)

    # Collect images
    raw_dir: Path = args.raw_dir
    if not raw_dir.exists():
        log.error(f"Raw dir not found: {raw_dir}")
        sys.exit(1)

    images = sorted(
        p for p in raw_dir.iterdir() if p.suffix.lower() in IMAGE_EXTS
    )
    if args.limit:
        images = images[: args.limit]

    if not images:
        log.warning("No images found.")
        return

    out_dir: Path = args.out_dir
    if not args.dry_run:
        out_dir.mkdir(parents=True, exist_ok=True)

    annotations_path = out_dir / "annotations.jsonl"
    failed_log_path = out_dir / "failed.log"

    # Track existing filenames for collision resolution
    existing_names: set[str] = set()

    prompt_template = EXTRACTION_PROMPT.format(schema_json=schema_json)

    # Summary rows
    rows: list[dict] = []

    for idx, img_path in enumerate(images, start=1):
        status = "✓"
        new_name = "(dry-run)"
        store_display = ""
        items_count = 0
        total_display = ""

        try:
            log.info(f"[{idx}/{len(images)}] Processing: {img_path.name}")
            annotation = call_claude_retry(img_path, prompt_template, args.model)

            # Add metadata
            now_iso = datetime.now(timezone.utc).isoformat()
            annotation.setdefault("metadata", {})
            annotation["metadata"]["source"] = "user_scan"
            annotation["metadata"]["annotator"] = "claude-sonnet"
            annotation["metadata"]["captured_at"] = now_iso

            # Validate
            validation_errors = validate_annotation(annotation, validator)
            if validation_errors:
                status = "⚠ needs_review"
                log.warning(f"  Validation errors: {'; '.join(validation_errors[:3])}")

            # Extract fields for filename
            date_val = annotation.get("date", "1970-01-01") or "1970-01-01"
            store_name = (annotation.get("store") or {}).get("name", "unknown") or "unknown"
            total_val = annotation.get("total", 0.0) or 0.0
            items_count = len(annotation.get("items", []))

            store_display = store_name
            total_display = f"{float(total_val):.2f}"

            new_name = derive_filename(date_val, store_name, total_val, existing_names)
            existing_names.add(new_name)

            if not args.dry_run:
                # Move image
                dest_img = out_dir / new_name
                shutil.move(str(img_path), str(dest_img))
                annotation["metadata"]["image_path"] = new_name

                # Append to jsonl
                with annotations_path.open("a", encoding="utf-8") as f:
                    f.write(json.dumps(annotation) + "\n")
            else:
                annotation["metadata"]["image_path"] = new_name

        except Exception as exc:
            status = "✗ FAILED"
            new_name = "(failed)"
            log.error(f"  Error: {exc}")
            if not args.dry_run:
                out_dir.mkdir(parents=True, exist_ok=True)
                with failed_log_path.open("a", encoding="utf-8") as f:
                    f.write(f"{img_path.name}\t{exc}\n")

        rows.append({
            "idx": idx,
            "original": img_path.name,
            "new_name": new_name,
            "store": store_display,
            "items": items_count,
            "total": total_display,
            "status": status,
        })

    # Print summary table
    _print_summary(rows, out_dir, args.dry_run, annotations_path)


def _print_summary(rows, out_dir, dry_run, annotations_path):
    done = sum(1 for r in rows if "✓" in r["status"] or "⚠" in r["status"])
    failed = sum(1 for r in rows if "FAILED" in r["status"])
    needs_review = sum(1 for r in rows if "needs_review" in r["status"])

    header = f" {'#':>3}  {'Original (truncated)':<30}  {'→ Renamed':<32}  {'Items':>5}  {'Total':>8}  Status"
    sep = "─" * len(header)
    print()
    print(header)
    print(sep)
    for r in rows:
        orig = r["original"][:29] + "…" if len(r["original"]) > 30 else r["original"]
        new = r["new_name"][:31] if len(r["new_name"]) <= 31 else r["new_name"][:30] + "…"
        items_str = str(r["items"]) if r["items"] else ""
        total_str = r["total"] if r["total"] else ""
        print(
            f" {r['idx']:>3}  {orig:<30}  → {new:<32}  {items_str:>5}  {total_str:>8}  {r['status']}"
        )
    print(sep)
    mode_note = "[DRY RUN — no files moved] " if dry_run else ""
    print(
        f"{mode_note}Done: {done} annotated, {failed} failed, {needs_review} needs review"
    )
    if not dry_run:
        print(f"Written to: {annotations_path}")
    print()


if __name__ == "__main__":
    main()
