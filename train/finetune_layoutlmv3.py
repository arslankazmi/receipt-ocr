"""
Fine-tune LayoutLMv3 for receipt NER (token classification).

Usage:
  uv run python train/finetune_layoutlmv3.py \
      --dataset data/layoutlm_dataset/ \
      --output-dir models/layoutlmv3-finetuned/ \
      --epochs 10 \
      --batch-size 4 \
      --lr 5e-5

The script loads a pre-built HuggingFace Dataset produced by
scripts/create_layoutlm_dataset.py, fine-tunes LayoutLMv3 for token
classification, and saves the best checkpoint (by F1).

seqeval is used for evaluation when available; falls back to per-token
accuracy if not installed.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

import numpy as np


# ---------------------------------------------------------------------------
# Optional seqeval
# ---------------------------------------------------------------------------

try:
    import evaluate as hf_evaluate
    _SEQEVAL = hf_evaluate.load("seqeval")
    _HAS_SEQEVAL = True
except Exception:
    _HAS_SEQEVAL = False


# ---------------------------------------------------------------------------
# Dataset tokenisation
# ---------------------------------------------------------------------------

def tokenize_and_align_labels(
    batch: dict,
    processor: Any,
    label2id: dict[str, int],
    label_list: list[str],
) -> dict:
    """
    Tokenise a batch of examples using the LayoutLMv3 processor.

    For subword tokens that are continuations of a word, we set the label
    to -100 so that the loss ignores them (standard HuggingFace convention).
    Special tokens also receive -100.
    """
    from PIL import Image

    images = []
    for img_path in batch["image_path"]:
        img = Image.open(img_path).convert("RGB")
        images.append(img)

    encoded = processor(
        images=images,
        text=batch["words"],
        boxes=batch["boxes"],
        word_labels=batch["labels"],
        padding="max_length",
        truncation=True,
        return_tensors="pt",
    )

    # Build aligned label tensor: -100 for subword continuations + special tokens
    aligned_labels = []
    for i, word_ids in enumerate(encoded.word_ids(batch_index=i) for i in range(len(batch["image_path"]))):
        label_ids: list[int] = []
        prev_word_idx: int | None = None
        for word_idx in word_ids:
            if word_idx is None:
                label_ids.append(-100)
            elif word_idx != prev_word_idx:
                label_ids.append(batch["labels"][i][word_idx])
            else:
                label_ids.append(-100)
            prev_word_idx = word_idx
        aligned_labels.append(label_ids)

    encoded["labels"] = aligned_labels
    return encoded


# ---------------------------------------------------------------------------
# compute_metrics factory
# ---------------------------------------------------------------------------

def make_compute_metrics(label_list: list[str]):
    """Return a compute_metrics function bound to label_list."""

    def compute_metrics(eval_preds) -> dict[str, float]:
        logits, label_ids = eval_preds
        predictions = np.argmax(logits, axis=-1)

        # Filter out -100 tokens
        true_labels: list[list[str]] = []
        pred_labels: list[list[str]] = []

        for preds_row, labels_row in zip(predictions, label_ids):
            true_row: list[str] = []
            pred_row: list[str] = []
            for p, l in zip(preds_row, labels_row):
                if l == -100:
                    continue
                true_row.append(label_list[l])
                pred_row.append(label_list[p])
            true_labels.append(true_row)
            pred_labels.append(pred_row)

        if _HAS_SEQEVAL:
            results = _SEQEVAL.compute(
                predictions=pred_labels, references=true_labels
            )
            metrics: dict[str, float] = {
                "precision": results["overall_precision"],
                "recall": results["overall_recall"],
                "f1": results["overall_f1"],
                "accuracy": results["overall_accuracy"],
            }
            # Per-entity scores
            for entity in set(l[2:] for row in true_labels for l in row if l != "O"):
                if entity in results:
                    metrics[f"{entity}_f1"] = results[entity]["f1"]
        else:
            # Fallback: per-token accuracy
            flat_true = [l for row in true_labels for l in row]
            flat_pred = [p for row in pred_labels for p in row]
            correct = sum(t == p for t, p in zip(flat_true, flat_pred))
            metrics = {"accuracy": correct / max(len(flat_true), 1), "f1": float("nan")}

        return metrics

    return compute_metrics


# ---------------------------------------------------------------------------
# Train/eval split
# ---------------------------------------------------------------------------

def split_dataset(ds: Any, n: int) -> tuple[Any, Any]:
    """Return (train_ds, eval_ds) with ratio depending on dataset size."""
    eval_ratio = 0.1 if n < 20 else 0.15
    split = ds.train_test_split(test_size=eval_ratio, seed=42)
    return split["train"], split["test"]


# ---------------------------------------------------------------------------
# Main training function
# ---------------------------------------------------------------------------

def train(
    dataset_path: Path,
    output_dir: Path,
    base_model: str,
    epochs: int,
    batch_size: int,
    lr: float,
) -> None:
    from datasets import load_from_disk
    from transformers import (
        AutoModelForTokenClassification,
        AutoProcessor,
        Trainer,
        TrainingArguments,
        DataCollatorForTokenClassification,
    )

    # ------------------------------------------------------------------
    # Load dataset + label list
    # ------------------------------------------------------------------
    print(f"[load] Dataset from {dataset_path}")
    ds = load_from_disk(str(dataset_path))
    n = len(ds)
    print(f"[load] {n} examples")

    if n < 5:
        print(
            "[ERROR] Not enough data to finetune; collect more annotations first.\n"
            f"        Found {n} examples, need at least 5.",
            file=sys.stderr,
        )
        sys.exit(1)

    label_path = dataset_path / "label_list.json"
    if not label_path.exists():
        print(f"[ERROR] label_list.json not found in {dataset_path}", file=sys.stderr)
        sys.exit(1)
    label_list: list[str] = json.loads(label_path.read_text())
    label2id = {l: i for i, l in enumerate(label_list)}
    id2label = {i: l for i, l in enumerate(label_list)}
    num_labels = len(label_list)

    # ------------------------------------------------------------------
    # Load processor + model
    # ------------------------------------------------------------------
    print(f"[init] Loading processor + model: {base_model}")
    processor = AutoProcessor.from_pretrained(base_model, apply_ocr=False)
    model = AutoModelForTokenClassification.from_pretrained(
        base_model,
        num_labels=num_labels,
        ignore_mismatched_sizes=True,
        id2label=id2label,
        label2id=label2id,
    )

    # ------------------------------------------------------------------
    # Tokenise
    # ------------------------------------------------------------------
    print("[prep] Tokenising dataset…")

    def _tokenize(batch: dict) -> dict:
        return tokenize_and_align_labels(batch, processor, label2id, label_list)

    # We need to remove the original columns and replace with encoded ones.
    # LayoutLMv3 processor returns: input_ids, attention_mask, bbox, pixel_values, labels
    cols_to_remove = [c for c in ds.column_names if c not in {"image_path"}]
    encoded_ds = ds.map(
        _tokenize,
        batched=True,
        batch_size=8,
        remove_columns=cols_to_remove,
    )

    # ------------------------------------------------------------------
    # Train / eval split
    # ------------------------------------------------------------------
    train_ds, eval_ds = split_dataset(encoded_ds, n)
    print(f"[split] train={len(train_ds)}  eval={len(eval_ds)}")

    # ------------------------------------------------------------------
    # Training arguments
    # ------------------------------------------------------------------
    output_dir.mkdir(parents=True, exist_ok=True)

    training_args = TrainingArguments(
        output_dir=str(output_dir),
        eval_strategy="epoch",
        save_strategy="epoch",
        load_best_model_at_end=True,
        metric_for_best_model="f1",
        greater_is_better=True,
        learning_rate=lr,
        num_train_epochs=epochs,
        per_device_train_batch_size=batch_size,
        per_device_eval_batch_size=batch_size,
        report_to="none",
        logging_steps=10,
        fp16=False,  # safe default; enable manually for CUDA
        dataloader_num_workers=0,
    )

    # ------------------------------------------------------------------
    # Trainer
    # ------------------------------------------------------------------
    trainer = Trainer(
        model=model,
        args=training_args,
        train_dataset=train_ds,
        eval_dataset=eval_ds,
        processing_class=processor,
        compute_metrics=make_compute_metrics(label_list),
    )

    print("[train] Starting training…")
    trainer.train()

    # ------------------------------------------------------------------
    # Save final model + processor
    # ------------------------------------------------------------------
    trainer.save_model(str(output_dir))
    processor.save_pretrained(str(output_dir))
    print(f"[save] Model + processor saved to {output_dir}")

    # ------------------------------------------------------------------
    # Final eval + report
    # ------------------------------------------------------------------
    print("[eval] Running final evaluation…")
    metrics = trainer.evaluate()
    print("\n" + "=" * 50)
    print("  Final evaluation metrics:")
    for k, v in sorted(metrics.items()):
        if isinstance(v, float):
            print(f"    {k:<30} {v:.4f}")
        else:
            print(f"    {k:<30} {v}")
    print("=" * 50)

    overall_f1 = metrics.get("eval_f1", float("nan"))
    print(f"\n[done] Overall F1 = {overall_f1:.4f}")


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Fine-tune LayoutLMv3 for receipt token classification.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument(
        "--dataset",
        type=Path,
        default=Path("data/layoutlm_dataset"),
        help="Path to the HuggingFace Dataset produced by create_layoutlm_dataset.py.",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("models/layoutlmv3-finetuned"),
        help="Directory to save the fine-tuned model.",
    )
    parser.add_argument(
        "--base-model",
        type=str,
        default="jinhybr/OCR-LayoutLMv3",
        help="HuggingFace model ID to use as the starting checkpoint.",
    )
    parser.add_argument(
        "--epochs",
        type=int,
        default=10,
        help="Number of training epochs.",
    )
    parser.add_argument(
        "--batch-size",
        type=int,
        default=4,
        help="Per-device training batch size.",
    )
    parser.add_argument(
        "--lr",
        type=float,
        default=5e-5,
        help="Learning rate for the AdamW optimizer.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()

    if not args.dataset.exists():
        print(
            f"[ERROR] Dataset not found: {args.dataset}\n"
            "Run scripts/create_layoutlm_dataset.py first.",
            file=sys.stderr,
        )
        sys.exit(1)

    train(
        dataset_path=args.dataset,
        output_dir=args.output_dir,
        base_model=args.base_model,
        epochs=args.epochs,
        batch_size=args.batch_size,
        lr=args.lr,
    )


if __name__ == "__main__":
    main()
