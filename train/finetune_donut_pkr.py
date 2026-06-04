"""
Fine-tune Donut on PKR receipts using LoRA, reusing the existing CORD task token.

Difference vs train/finetune_donut.py:
  - Uses ``<s_cord-v2>`` (already in base tokenizer) instead of a new
    ``<s_receipt>`` token. No tokenizer expansion, no embedding resize.
  - End-of-sequence is the model's standard ``</s>`` token.
  - Targets are emitted as raw JSON between the cord-v2 start and ``</s>`` —
    the model unlearns its tagged-CORD habit and learns to emit JSON instead.

Usage:
  uv run python train/finetune_donut_pkr.py --config <config.yaml>
"""
from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path
from typing import Literal

import torch
import yaml
from accelerate import Accelerator
from peft import LoraConfig, TaskType, get_peft_model
from torch.optim import AdamW
from torch.utils.data import DataLoader, Dataset
from transformers import DonutProcessor, VisionEncoderDecoderModel
from transformers import get_linear_schedule_with_warmup

from data.cord_dataset import CordDataset


TASK_TOKEN = "<s_cord-v2>"


class PkrJsonDataset(Dataset):
    """Maps (image, annotation_dict) → (pixel_values, labels).

    Target sequence is ``<s_cord-v2>{json.dumps(annotation)}</s>`` (the ``</s>``
    is appended by the tokenizer when ``add_special_tokens=True``).
    """

    def __init__(
        self,
        cfg: dict,
        processor: DonutProcessor,
        split: Literal["train", "val"] = "train",
        max_length: int = 768,
    ):
        cord_ds = CordDataset(cfg["data"], split=split)
        self._items = list(cord_ds)
        self.processor = processor
        self.max_length = max_length

    def __len__(self) -> int:
        return len(self._items)

    def __getitem__(self, idx: int) -> dict:
        img, ann = self._items[idx]
        pixel_values = self.processor(img, return_tensors="pt").pixel_values.squeeze(0)
        target_json = json.dumps(_sanitize_annotation(ann), ensure_ascii=False)
        target_seq = f"{TASK_TOKEN}{target_json}"
        enc = self.processor.tokenizer(
            target_seq,
            max_length=self.max_length,
            padding="max_length",
            truncation=True,
            return_tensors="pt",
            add_special_tokens=True,  # appends </s>
        )
        labels = enc.input_ids.squeeze(0)
        labels[labels == self.processor.tokenizer.pad_token_id] = -100
        return {"pixel_values": pixel_values, "labels": labels}


def _sanitize_annotation(rec: dict) -> dict:
    """Strip annotator metadata / private fields so the model learns the schema only."""
    keep_top = {"store", "date", "time", "items", "subtotal", "total", "currency", "payment"}
    return {k: v for k, v in rec.items() if k in keep_top}


def load_config(path: str) -> dict:
    with open(path) as fh:
        return yaml.safe_load(fh)


def save_checkpoint(model, processor, path: str) -> None:
    Path(path).mkdir(parents=True, exist_ok=True)
    model.save_pretrained(path)
    processor.save_pretrained(path)


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--config", required=True)
    p.add_argument("--dry-run", action="store_true")
    args = p.parse_args()

    cfg = load_config(args.config)
    model_cfg = cfg["model"]
    train_cfg = cfg["train"]

    accelerator = Accelerator()
    device = accelerator.device
    if accelerator.is_main_process:
        print(f"[init] device={device}")

    base = model_cfg["base"]
    processor = DonutProcessor.from_pretrained(base)
    model = VisionEncoderDecoderModel.from_pretrained(base)

    # No tokenizer expansion: <s_cord-v2> is already in vocab.
    model.config.pad_token_id = processor.tokenizer.pad_token_id
    model.config.decoder_start_token_id = processor.tokenizer.convert_tokens_to_ids(TASK_TOKEN)
    model.config.eos_token_id = processor.tokenizer.eos_token_id

    target_modules = train_cfg.get("target_modules") or ["query", "value"]
    lora_cfg = LoraConfig(
        r=train_cfg["lora_r"],
        lora_alpha=train_cfg["lora_alpha"],
        target_modules=target_modules,
        task_type=TaskType.SEQ_2_SEQ_LM,
        bias="none",
    )
    model = get_peft_model(model, lora_cfg)
    if accelerator.is_main_process:
        model.print_trainable_parameters()

    max_length = train_cfg.get("max_length", 768)
    batch_size = train_cfg["batch_size"]
    train_ds = PkrJsonDataset(cfg, processor, split="train", max_length=max_length)
    val_ds = PkrJsonDataset(cfg, processor, split="val", max_length=max_length)
    if accelerator.is_main_process:
        print(f"[data] train={len(train_ds)} val={len(val_ds)} max_length={max_length}")

    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True,
                              num_workers=2, prefetch_factor=2, pin_memory=False)
    val_loader = DataLoader(val_ds, batch_size=batch_size, shuffle=False,
                            num_workers=2, prefetch_factor=2, pin_memory=False)

    epochs = train_cfg["epochs"]
    optimizer = AdamW(model.parameters(), lr=train_cfg["lr"])
    total_steps = math.ceil(len(train_loader) / accelerator.gradient_accumulation_steps) * epochs
    warmup_steps = max(1, int(0.1 * total_steps))
    scheduler = get_linear_schedule_with_warmup(optimizer, warmup_steps, total_steps)

    model, optimizer, train_loader, val_loader, scheduler = accelerator.prepare(
        model, optimizer, train_loader, val_loader, scheduler
    )

    if args.dry_run:
        model.train()
        batch = next(iter(train_loader))
        out = model(pixel_values=batch["pixel_values"], labels=batch["labels"])
        accelerator.print(f"[dry-run] loss={out.loss.item():.4f}")
        sys.exit(0)

    for epoch in range(1, epochs + 1):
        model.train()
        running_loss = 0.0
        for batch in train_loader:
            out = model(pixel_values=batch["pixel_values"], labels=batch["labels"])
            loss = out.loss
            accelerator.backward(loss)
            optimizer.step(); scheduler.step(); optimizer.zero_grad()
            running_loss += loss.item()
        avg_train = running_loss / max(len(train_loader), 1)

        model.eval()
        val_loss = 0.0
        with torch.no_grad():
            for batch in val_loader:
                out = model(pixel_values=batch["pixel_values"], labels=batch["labels"])
                val_loss += out.loss.item()
        avg_val = val_loss / max(len(val_loader), 1)
        accelerator.print(f"epoch={epoch}/{epochs}  train_loss={avg_train:.4f}  val_loss={avg_val:.4f}")

    accelerator.wait_for_everyone()
    if accelerator.is_main_process:
        unwrapped = accelerator.unwrap_model(model)
        path = model_cfg["path"]
        save_checkpoint(unwrapped, processor, path)
        print(f"Checkpoint saved to {path}")


if __name__ == "__main__":
    main()
