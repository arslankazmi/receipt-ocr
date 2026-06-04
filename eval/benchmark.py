#!/usr/bin/env python3
"""Benchmark all wired OCR/extraction models on the user's PKR receipts + CORD
sanity subset, before and after finetuning Donut + LayoutLMv3.

Usage:
    uv run python eval/benchmark.py \
        --annotations /path/to/my-receipts/annotated/annotations.jsonl \
        --images-dir  /path/to/my-receipts/annotated \
        --out-dir     eval/results/benchmark-DATE \
        [--models all] [--skip-finetune] [--skip-cord] [--quick]

Pipeline:
    Phase 1: holdout split (15 train / 4 test, seed 42)
    Phase 2A: blackbox baseline on all 19 PKR receipts
    Phase 2B: pretrained Donut + LayoutLMv3 baseline on 4 PKR test receipts
    Phase 2C: blackbox baseline on 20 CORD val receipts (sanity check)
    Phase 3:  finetune Donut + LayoutLMv3 on 15 PKR train receipts
    Phase 4:  donut-pkr + layoutlmv3-pkr on 4 PKR test receipts
    Phase 5:  write report.md + CSVs

Models are dispatched via comparator.app._run_one_model — which handles all
15+ model_ids including the LLM pipelines and Claude variants.
"""
from __future__ import annotations

import argparse
import csv
import json
import logging
import os
import shutil
import subprocess
import sys
import time
from datetime import datetime
from pathlib import Path
from statistics import median, mean
from typing import Optional

# These imports trigger annotator module load — verified safe (no server boot).
import annotator.app as _annotator_mod  # set CLAUDE_PATH below
import comparator.app as _comparator_mod  # noqa: E402
from comparator.app import _run_one_model, MODEL_META, _free_mps  # noqa: E402

from eval.score import (
    aggregate_scores,
    cord_to_schema,
    format_pred_for_scoring,
    holdout_split,
    score_receipt,
)

# ── Logger ───────────────────────────────────────────────────────────────────
log = logging.getLogger("benchmark")
if not log.handlers:
    h = logging.StreamHandler(sys.stdout)
    h.setFormatter(logging.Formatter("%(asctime)s [%(levelname)s] %(message)s",
                                     datefmt="%H:%M:%S"))
    log.addHandler(h)
log.setLevel(logging.INFO)


# ── Model categorisation ─────────────────────────────────────────────────────
# Models that don't benefit from finetuning (closed-weights, raw OCR engines,
# pipelines). These get the "blackbox" baseline pass.
BLACKBOX_MODELS = [
    "easyocr", "paddleocr",
    "claude-haiku", "claude-sonnet",
    "ocr-haiku", "ocr-ollama",
    "paddleocr-haiku", "paddleocr-ollama",
    "paddleocr-vl", "paddleocr-structure",
    "trocr-base",
    # nanonets-ocr-s and qwen2vl-2b excluded by default:
    #   nanonets: requires Qwen2_5_VLForConditionalGeneration which is not in
    #     the installed transformers — drop until pinned version is bumped.
    #   qwen2vl-2b: extremely slow on MPS (~5+ min/receipt) — opt in via
    #     --extra-models qwen2vl-2b if you want it.
]
EXTRA_OPT_IN_MODELS = ["nanonets-ocr-s", "qwen2vl-2b"]
# Models that get finetuned in this benchmark.
FINETUNEABLE_MODELS = ["donut-cord", "layoutlmv3"]
# Mapping pretrained → finetuned model_id after the finetune step.
FINETUNED_VARIANT = {"donut-cord": "donut-pkr", "layoutlmv3": "layoutlmv3-pkr"}

# Models that are slow enough to skip in --quick mode for PKR-all or CORD passes.
# (They still run on the 4-receipt test set in --quick.)
SLOW_MODELS = {"claude-sonnet", "nanonets-ocr-s", "qwen2vl-2b", "paddleocr-vl"}

# Default per-model timeout (matches comparator default).
PER_CALL_TIMEOUT_S = 180


# ── Helpers ──────────────────────────────────────────────────────────────────

def _init_annotator_state() -> None:
    """Same init the comparator does at startup — populate annotator.CLAUDE_PATH etc."""
    _annotator_mod.CLAUDE_PATH = shutil.which("claude")
    if not _annotator_mod.CLAUDE_PATH:
        for c in [Path.home() / ".local/bin/claude",
                  Path("/usr/local/bin/claude"),
                  Path("/opt/homebrew/bin/claude")]:
            if c.exists():
                _annotator_mod.CLAUDE_PATH = str(c)
                break
    try:
        detected = _annotator_mod._detect_ollama_model()
        if detected:
            _annotator_mod.OLLAMA_MODEL = detected
    except Exception:
        pass


def _load_jsonl(path: Path) -> list[dict]:
    out = []
    with path.open() as f:
        for line in f:
            line = line.strip()
            if line:
                try:
                    out.append(json.loads(line))
                except json.JSONDecodeError:
                    pass
    return out


def _resolve_image(rec: dict, images_dir: Path) -> Optional[Path]:
    """Return the absolute path of the receipt image referenced by an annotation record."""
    # PKR annotation records: image_path lives at metadata.image_path
    md = rec.get("metadata", {}) or {}
    img_name = md.get("image_path") or rec.get("_original_filename") or rec.get("image_path")
    if not img_name:
        return None
    p = images_dir / img_name
    return p if p.is_file() else None


def _run_model_on_receipts(
    model_id: str,
    receipts: list[dict],
    images_dir: Path,
    schema_adapter,
    out_jsonl: Path,
    timeout_s: int = PER_CALL_TIMEOUT_S,
) -> dict:
    """Run one model on a list of (annotation, image_path) pairs. Score each, write JSONL,
    return aggregate. Implements the "two strikes" rule — abort the model after 2 errors
    in a row to avoid burning compute on a broken model."""
    per_call: list[dict] = []
    errors_in_a_row = 0
    aborted = False

    # Keep weights warm across this model's batch — comparator defaults to unload-per-call
    # which adds a full model load (~5-30s) per receipt. Re-enable after this model is done.
    prev_unload = _comparator_mod.UNLOAD_AFTER_USE
    _comparator_mod.UNLOAD_AFTER_USE = False

    log.info("RUNNING %s on %d receipts", model_id, len(receipts))
    for i, rec in enumerate(receipts):
        gt = schema_adapter(rec)
        img_path = _resolve_image(rec, images_dir)
        if not gt or not img_path:
            log.warning("  skip [%d] — no GT or image (%s)", i, rec.get("_original_filename", "?"))
            continue
        if aborted:
            per_call.append({"model_id": model_id, "image": img_path.name,
                             "skipped": "previous_failures",
                             "scores": {"_skipped": True}})
            continue

        t0 = time.time()
        try:
            raw_pred = _run_one_model(img_path, model_id)
            latency_ms = int((time.time() - t0) * 1000)
            errors_in_a_row = 0
        except Exception as exc:
            latency_ms = int((time.time() - t0) * 1000)
            errors_in_a_row += 1
            log.error("  err [%d/%d] %s: %s", i + 1, len(receipts), model_id, str(exc)[:140])
            per_call.append({
                "model_id": model_id, "image": img_path.name,
                "error": str(exc)[:300], "_latency_ms": latency_ms,
                "scores": {},
            })
            if errors_in_a_row >= 2:
                log.error("  ⚠ %s aborted (2 errors in a row)", model_id)
                aborted = True
            continue

        pred = format_pred_for_scoring(raw_pred)
        scores = score_receipt(pred, gt)
        scores["_latency_ms"] = latency_ms
        per_call.append({
            "model_id": model_id, "image": img_path.name,
            "pred": raw_pred, "scores": scores,
        })
        log.info("  ok  [%d/%d] %s — store=%s items=%.2f total=%s latency=%.1fs",
                 i + 1, len(receipts), img_path.name,
                 scores.get("store_match"),
                 scores.get("items_f1", 0.0),
                 scores.get("total_within"),
                 latency_ms / 1000)

    # Append-write all per-call records
    with out_jsonl.open("a") as f:
        for r in per_call:
            f.write(json.dumps(r) + "\n")

    valid_scores = [r["scores"] for r in per_call
                    if "scores" in r and r["scores"] and not r["scores"].get("_skipped")]
    aggregate = aggregate_scores(valid_scores) if valid_scores else {"n": 0}
    aggregate["model_id"] = model_id
    aggregate["n_calls"] = len(per_call)
    aggregate["n_errors"] = sum(1 for r in per_call if "error" in r)
    log.info("  Σ %s: overall_f1=%.3f n=%d errors=%d",
             model_id, aggregate.get("overall_f1", 0.0),
             aggregate.get("n", 0), aggregate["n_errors"])
    # Restore the comparator's per-call unload behavior + explicitly unload the cached runner
    _comparator_mod.UNLOAD_AFTER_USE = prev_unload
    try:
        from eval.compare_models import _MODEL_CLASSES, _load_runner
        if model_id in _MODEL_CLASSES:
            runner = _load_runner(model_id)
            if hasattr(runner, "unload"):
                runner.unload()
    except Exception:
        pass
    _free_mps()
    return aggregate


# ── Phase 3: finetune ────────────────────────────────────────────────────────

def _run_finetune(
    annotations_path: Path,
    train_indices: list[int],
    images_dir: Path,
    out_dir: Path,
) -> tuple[Optional[Path], Optional[Path]]:
    """Returns (donut_ckpt, layoutlmv3_ckpt). Either may be None if the step failed."""
    ckpt_dir = out_dir / "checkpoints"
    ckpt_dir.mkdir(parents=True, exist_ok=True)

    train_idx_json = out_dir / "train_indices.json"
    train_idx_json.write_text(json.dumps(train_indices))

    repo_root = Path(__file__).resolve().parents[1]

    # ─ LayoutLMv3 finetune ─
    layoutlmv3_ckpt = None
    try:
        log.info("[finetune] LayoutLMv3: building BIO dataset…")
        ds_dir = out_dir / "datasets/layoutlmv3-train"
        ds_dir.mkdir(parents=True, exist_ok=True)
        subprocess.run(
            [sys.executable, "scripts/create_layoutlm_dataset.py",
             "--annotations", str(annotations_path),
             "--images-dir", str(images_dir),
             "--indices", str(train_idx_json),
             "--out-dir", str(ds_dir)],
            cwd=str(repo_root), check=True, timeout=900,
        )
        log.info("[finetune] LayoutLMv3: training…")
        ckpt = ckpt_dir / "layoutlmv3-pkr"
        subprocess.run(
            [sys.executable, "train/finetune_layoutlmv3.py",
             "--dataset", str(ds_dir),
             "--output-dir", str(ckpt),
             "--epochs", "15", "--batch-size", "2"],
            cwd=str(repo_root), check=True, timeout=3600,
            env={**os.environ, "PYTORCH_MPS_HIGH_WATERMARK_RATIO": "0.0"},
        )
        if ckpt.is_dir():
            layoutlmv3_ckpt = ckpt
            log.info("[finetune] ✓ LayoutLMv3 → %s", ckpt)
    except (subprocess.CalledProcessError, subprocess.TimeoutExpired) as exc:
        log.error("[finetune] LayoutLMv3 failed: %s", exc)

    # ─ Donut finetune ─
    donut_ckpt = None
    try:
        log.info("[finetune] Donut: training… (~20-30 min)")
        ckpt = ckpt_dir / "donut-pkr"
        # train/finetune_donut.py is config-driven. Write a minimal config.
        donut_config = out_dir / "donut-train.yaml"
        donut_config.write_text(_donut_config_yaml(
            annotations_path=annotations_path,
            images_dir=images_dir,
            train_indices_json=train_idx_json,
            output_dir=ckpt,
        ))
        subprocess.run(
            [sys.executable, "train/finetune_donut.py",
             "--config", str(donut_config)],
            cwd=str(repo_root), check=True, timeout=3600,
            env={**os.environ, "PYTORCH_MPS_HIGH_WATERMARK_RATIO": "0.0"},
        )
        if ckpt.is_dir():
            donut_ckpt = ckpt
            log.info("[finetune] ✓ Donut → %s", ckpt)
    except (subprocess.CalledProcessError, subprocess.TimeoutExpired) as exc:
        log.error("[finetune] Donut failed: %s", exc)
    return donut_ckpt, layoutlmv3_ckpt


def _donut_config_yaml(annotations_path: Path, images_dir: Path,
                        train_indices_json: Path, output_dir: Path) -> str:
    return f"""
data:
  annotations: {annotations_path}
  images_dir: {images_dir}
  indices: {train_indices_json}
model:
  base: naver-clova-ix/donut-base-finetuned-cord-v2
  path: {output_dir}
train:
  epochs: 5
  batch_size: 1
  lr: 5e-5
  lora:
    r: 8
    alpha: 16
    target_modules: [query, value]
"""


# ── Report writer ────────────────────────────────────────────────────────────

def _write_report(out_dir: Path, results: dict, args, train_n: int, test_n: int) -> None:
    rpt = out_dir / "report.md"
    now = datetime.now().strftime("%Y-%m-%d %H:%M")

    def _fmt(v):
        if v is None: return "—"
        if isinstance(v, float): return f"{v:.3f}"
        return str(v)

    def _table(aggs: list[dict], header: str) -> str:
        if not aggs: return f"### {header}\n\n_(no data)_\n"
        rows = sorted(aggs, key=lambda x: x.get("overall_f1", 0), reverse=True)
        out = [f"### {header}\n",
               "| Model | Store | Branch | Date | Currency | Total | Items F1 | Overall F1 | Latency p50 |",
               "|---|---:|---:|---:|---:|---:|---:|---:|---:|"]
        for a in rows:
            out.append("| {model_id} | {store} | {branch} | {date} | {cur} | {tot} | {if1} | {of1} | {lat}s |".format(
                model_id=a.get("model_id", "?"),
                store=_fmt(a.get("store_match_rate")),
                branch=_fmt(a.get("branch_match_rate")),
                date=_fmt(a.get("date_exact_rate")),
                cur=_fmt(a.get("currency_exact_rate")),
                tot=_fmt(a.get("total_within_rate")),
                if1=_fmt(a.get("items_f1_mean")),
                of1=_fmt(a.get("overall_f1")),
                lat=_fmt(round((a.get("latency_p50_ms") or 0) / 1000, 1)),
            ))
        return "\n".join(out) + "\n"

    parts = [
        f"# Benchmark Report — {now}",
        f"\n**Annotations**: `{args.annotations}` (n={train_n + test_n})",
        f"**Split**: 80/20 holdout (train n={train_n}, test n={test_n}, seed={args.seed})",
        f"**Run output**: `{out_dir}`\n",
        "---\n",
    ]
    parts.append(_table(results.get("blackbox_pkr", []), "Table A — Blackbox models on PKR (n=" + str(train_n + test_n) + ")"))
    parts.append(_table(results.get("blackbox_cord", []), "Table B — Blackbox models on CORD val (sanity)"))
    parts.append(_table(results.get("finetune_compare", []), f"Table C — Pretrained vs finetuned on PKR test (n={test_n})"))
    parts.append(_table(results.get("test_4_all", []), f"Table D — All models on PKR test (n={test_n})"))
    parts.append("\n---\n## Caveats\n\n"
                 f"- PKR finetune metrics are based on n={test_n} — a single mis-extraction "
                 "swings recall by ~25%. Treat AFTER deltas as directional, not statistically significant.\n"
                 f"- PKR blackbox metrics on n={train_n + test_n} are more robust but still small. CIs are wide.\n"
                 "- CORD subset is a sanity check, not a primary benchmark.\n"
                 f"- Donut/LayoutLMv3 finetuned on n={train_n} — below typical receipt-extractor "
                 "training scale (100+). Expect modest gains.\n")
    rpt.write_text("\n".join(parts))
    log.info("Wrote report → %s", rpt)

    # Per-model summary CSV
    summary_csv = out_dir / "per_model_summary.csv"
    fields = ["dataset", "model_id", "n", "overall_f1", "store_match_rate",
              "date_exact_rate", "currency_exact_rate", "total_within_rate",
              "items_f1_mean", "latency_p50_ms"]
    with summary_csv.open("w") as f:
        w = csv.DictWriter(f, fieldnames=fields, extrasaction="ignore")
        w.writeheader()
        for ds_label, aggs in results.items():
            for a in aggs:
                row = dict(a); row["dataset"] = ds_label; w.writerow(row)
    log.info("Wrote per-model summary CSV → %s", summary_csv)


# ── Main ─────────────────────────────────────────────────────────────────────

def main():
    p = argparse.ArgumentParser(description="OCR benchmark before/after finetune")
    p.add_argument("--annotations", required=True, type=Path)
    p.add_argument("--images-dir",  required=True, type=Path)
    p.add_argument("--out-dir",     required=True, type=Path)
    p.add_argument("--models", default="all",
                   help="Comma-separated model_ids, or 'all'")
    p.add_argument("--skip-models", default="",
                   help="Comma-separated model_ids to exclude")
    p.add_argument("--skip-finetune", action="store_true")
    p.add_argument("--skip-cord", action="store_true")
    p.add_argument("--cord-annotations", type=Path,
                   default=Path("/Users/akazmi/Documents/arslan/arslan-projects/sandbox/datasets/receipts-grocery/public/cord/annotations.jsonl"))
    p.add_argument("--cord-images-dir", type=Path,
                   default=Path("/Users/akazmi/Documents/arslan/arslan-projects/sandbox/datasets/receipts-grocery/public/cord/images"))
    p.add_argument("--cord-samples", type=int, default=20)
    p.add_argument("--test-size", type=int, default=4)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--quick", action="store_true",
                   help="Restrict slow models to the test-4 subset on PKR/CORD passes")
    args = p.parse_args()

    args.out_dir.mkdir(parents=True, exist_ok=True)

    fh = logging.FileHandler(args.out_dir / "benchmark.log", mode="w")
    fh.setFormatter(logging.Formatter("%(asctime)s [%(levelname)s] %(message)s",
                                       datefmt="%H:%M:%S"))
    log.addHandler(fh)

    _init_annotator_state()
    log.info("Initialised annotator state — claude=%s, ollama=%s",
             _annotator_mod.CLAUDE_PATH, _annotator_mod.OLLAMA_MODEL)

    # Resolve which models to run
    if args.models == "all":
        active = BLACKBOX_MODELS + FINETUNEABLE_MODELS
    else:
        active = [m.strip() for m in args.models.split(",") if m.strip()]
    skip = {m.strip() for m in args.skip_models.split(",") if m.strip()}
    active = [m for m in active if m not in skip]
    unknown = [m for m in active if m not in MODEL_META]
    if unknown:
        log.warning("Skipping unknown models: %s", unknown)
        active = [m for m in active if m in MODEL_META]
    log.info("Active models (%d): %s", len(active), active)

    # ─ Phase 1: load + split ─
    log.info("=" * 60)
    log.info("Phase 1: Load + split")
    log.info("=" * 60)
    pkr_records = _load_jsonl(args.annotations)
    log.info("Loaded %d PKR annotation records", len(pkr_records))
    if len(pkr_records) <= args.test_size:
        log.error("Not enough records (%d) for test size %d", len(pkr_records), args.test_size)
        return 1

    train_idx, test_idx = holdout_split(pkr_records, args.test_size, args.seed)
    (args.out_dir / "train_indices.json").write_text(json.dumps(train_idx))
    (args.out_dir / "test_indices.json").write_text(json.dumps(test_idx))
    train_records = [pkr_records[i] for i in train_idx]
    test_records = [pkr_records[i] for i in test_idx]
    log.info("Train n=%d, Test n=%d", len(train_records), len(test_records))

    before_dir = args.out_dir / "before"
    before_dir.mkdir(exist_ok=True)
    after_dir = args.out_dir / "after"
    after_dir.mkdir(exist_ok=True)

    results: dict[str, list[dict]] = {
        "blackbox_pkr": [], "blackbox_cord": [],
        "test_4_all": [], "finetune_compare": [],
    }

    # ─ Phase 2A: blackbox on PKR (all 19) ─
    log.info("=" * 60)
    log.info("Phase 2A: Blackbox models on PKR (n=%d)", len(pkr_records))
    log.info("=" * 60)
    pkr_blackbox_jsonl = before_dir / "blackbox_pkr.jsonl"
    if pkr_blackbox_jsonl.exists():
        pkr_blackbox_jsonl.unlink()
    for m in active:
        if m not in BLACKBOX_MODELS:
            continue
        receipts = test_records if (args.quick and m in SLOW_MODELS) else pkr_records
        agg = _run_model_on_receipts(m, receipts, args.images_dir,
                                      schema_adapter=lambda r: r,
                                      out_jsonl=pkr_blackbox_jsonl)
        agg["dataset"] = "pkr_all" if not (args.quick and m in SLOW_MODELS) else "pkr_test_4"
        results["blackbox_pkr"].append(agg)

    # ─ Phase 2B: pretrained finetuneable on test-4 ─
    log.info("=" * 60)
    log.info("Phase 2B: Pretrained Donut + LayoutLMv3 on PKR test (n=%d)", len(test_records))
    log.info("=" * 60)
    pretrained_jsonl = before_dir / "pretrained_finetuneable.jsonl"
    if pretrained_jsonl.exists():
        pretrained_jsonl.unlink()
    for m in FINETUNEABLE_MODELS:
        if m not in active:
            continue
        agg = _run_model_on_receipts(m, test_records, args.images_dir,
                                      schema_adapter=lambda r: r,
                                      out_jsonl=pretrained_jsonl)
        agg["dataset"] = "pkr_test_4_pretrained"
        results["test_4_all"].append(agg)
        results["finetune_compare"].append(agg)

    # ─ Phase 2C: blackbox on CORD subset ─
    if not args.skip_cord and args.cord_annotations.is_file() and args.cord_images_dir.is_dir():
        log.info("=" * 60)
        log.info("Phase 2C: Blackbox models on CORD (n=%d)", args.cord_samples)
        log.info("=" * 60)
        cord_records = _load_jsonl(args.cord_annotations)[: args.cord_samples]
        log.info("CORD subset: %d records", len(cord_records))
        cord_jsonl = before_dir / "blackbox_cord.jsonl"
        if cord_jsonl.exists():
            cord_jsonl.unlink()
        # CORD records: image_path resolution is different — they don't have metadata.image_path
        def _cord_image_resolve(rec, _images_dir):
            name = rec.get("metadata", {}).get("image_path") or rec.get("_original_filename") or rec.get("file_name")
            if name:
                p = args.cord_images_dir / name
                if p.is_file():
                    return p
            # Try common pattern cord_NNNNN.jpg
            idx = rec.get("metadata", {}).get("page_idx") or rec.get("index")
            if idx is not None:
                p = args.cord_images_dir / f"cord_{int(idx):05d}.jpg"
                if p.is_file():
                    return p
            return None
        for m in active:
            if m not in BLACKBOX_MODELS:
                continue
            receipts = cord_records[:4] if (args.quick and m in SLOW_MODELS) else cord_records
            # Use cord_to_schema to convert each record to our schema for scoring
            # Run helper that uses cord-specific image resolver
            per_call: list[dict] = []
            errors_in_a_row = 0
            aborted = False
            prev_unload_cord = _comparator_mod.UNLOAD_AFTER_USE
            _comparator_mod.UNLOAD_AFTER_USE = False
            log.info("RUNNING %s on %d CORD receipts", m, len(receipts))
            for i, rec in enumerate(receipts):
                gt = cord_to_schema(rec)
                img_path = _cord_image_resolve(rec, args.cord_images_dir)
                if not gt or not img_path:
                    log.warning("  skip CORD [%d] — no GT or image", i)
                    continue
                if aborted:
                    per_call.append({"model_id": m, "image": img_path.name,
                                     "skipped": "previous_failures",
                                     "scores": {"_skipped": True}})
                    continue
                t0 = time.time()
                try:
                    raw_pred = _run_one_model(img_path, m)
                    latency_ms = int((time.time() - t0) * 1000)
                    errors_in_a_row = 0
                except Exception as exc:
                    latency_ms = int((time.time() - t0) * 1000)
                    errors_in_a_row += 1
                    log.error("  err CORD [%d/%d] %s: %s", i + 1, len(receipts), m, str(exc)[:140])
                    per_call.append({"model_id": m, "image": img_path.name,
                                     "error": str(exc)[:300], "_latency_ms": latency_ms,
                                     "scores": {}})
                    if errors_in_a_row >= 2:
                        aborted = True
                    continue
                pred = format_pred_for_scoring(raw_pred)
                scores = score_receipt(pred, gt)
                scores["_latency_ms"] = latency_ms
                per_call.append({"model_id": m, "image": img_path.name,
                                 "pred": raw_pred, "scores": scores})
                log.info("  ok CORD [%d/%d] %s items_f1=%.2f", i + 1, len(receipts),
                         img_path.name, scores.get("items_f1", 0.0))
            with cord_jsonl.open("a") as f:
                for r in per_call:
                    f.write(json.dumps(r) + "\n")
            valid_scores = [r["scores"] for r in per_call
                            if r.get("scores") and not r["scores"].get("_skipped")]
            agg = aggregate_scores(valid_scores) if valid_scores else {"n": 0}
            agg["model_id"] = m; agg["dataset"] = "cord_val"
            agg["n_errors"] = sum(1 for r in per_call if "error" in r)
            results["blackbox_cord"].append(agg)
            _comparator_mod.UNLOAD_AFTER_USE = prev_unload_cord
            try:
                from eval.compare_models import _MODEL_CLASSES, _load_runner
                if m in _MODEL_CLASSES:
                    runner = _load_runner(m)
                    if hasattr(runner, "unload"):
                        runner.unload()
            except Exception:
                pass
            _free_mps()
    else:
        log.info("Skipping CORD pass (--skip-cord or no CORD data)")

    # ─ Phase 3: finetune ─
    donut_ckpt = layoutlmv3_ckpt = None
    if not args.skip_finetune:
        log.info("=" * 60)
        log.info("Phase 3: Finetune")
        log.info("=" * 60)
        donut_ckpt, layoutlmv3_ckpt = _run_finetune(
            annotations_path=args.annotations,
            train_indices=train_idx,
            images_dir=args.images_dir,
            out_dir=args.out_dir,
        )
    else:
        log.info("Skipping finetune (--skip-finetune)")

    # ─ Phase 4: AFTER eval — finetuned models on test-4 ─
    log.info("=" * 60)
    log.info("Phase 4: Finetuned models on PKR test (n=%d)", len(test_records))
    log.info("=" * 60)
    after_jsonl = after_dir / "finetuned.jsonl"
    if after_jsonl.exists():
        after_jsonl.unlink()
    env_orig = {}
    if donut_ckpt:
        env_orig["DONUT_PKR_PATH"] = os.environ.get("DONUT_PKR_PATH")
        os.environ["DONUT_PKR_PATH"] = str(donut_ckpt)
    if layoutlmv3_ckpt:
        env_orig["LAYOUTLMV3_PKR_PATH"] = os.environ.get("LAYOUTLMV3_PKR_PATH")
        os.environ["LAYOUTLMV3_PKR_PATH"] = str(layoutlmv3_ckpt)
    try:
        for src_id in FINETUNEABLE_MODELS:
            if src_id not in active:
                continue
            ft_id = FINETUNED_VARIANT[src_id]
            if ft_id not in MODEL_META:
                log.warning("%s not in MODEL_META — skipping", ft_id)
                continue
            ckpt_exists = (donut_ckpt if src_id == "donut-cord" else layoutlmv3_ckpt) is not None
            if not ckpt_exists:
                log.warning("No checkpoint for %s — skipping after-eval", ft_id)
                continue
            agg = _run_model_on_receipts(ft_id, test_records, args.images_dir,
                                          schema_adapter=lambda r: r,
                                          out_jsonl=after_jsonl)
            agg["dataset"] = "pkr_test_4_finetuned"
            results["test_4_all"].append(agg)
            results["finetune_compare"].append(agg)
    finally:
        for k, v in env_orig.items():
            if v is None:
                os.environ.pop(k, None)
            else:
                os.environ[k] = v

    # ─ Phase 5: report ─
    log.info("=" * 60)
    log.info("Phase 5: Report")
    log.info("=" * 60)
    _write_report(args.out_dir, results, args, len(train_records), len(test_records))
    log.info("Done.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
