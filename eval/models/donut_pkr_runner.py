"""DonutPkrRunner — Donut + LoRA adapter finetuned on PKR receipts.

Loads the base donut-base-finetuned-cord-v2 model, resizes its decoder
embedding table to match the PKR-finetuned tokenizer (which added
<s_receipt> / </s_receipt> task tokens), then attaches the LoRA adapter.

Checkpoint contents expected at ``DONUT_PKR_PATH``:
  adapter_config.json   adapter_model.safetensors
  tokenizer.json        tokenizer_config.json
  processor_config.json

Default path: ``<repo_root>/models/donut-pkr/``. Override via DONUT_PKR_PATH env.
"""
from __future__ import annotations

import json
import os
from pathlib import Path

from PIL import Image

from eval.models.donut_cord import DonutCordRunner


_BASE_MODEL = "naver-clova-ix/donut-base-finetuned-cord-v2"


class DonutPkrRunner(DonutCordRunner):
    model_id = "donut-pkr"

    def __init__(self, model_path: str | None = None) -> None:
        super().__init__()
        self._model_path = model_path or os.environ.get("DONUT_PKR_PATH") or str(
            Path(__file__).resolve().parents[2] / "models" / "donut-pkr"
        )

    def _load(self) -> None:
        if self._model is not None:
            return

        ckpt = Path(self._model_path)
        if not ckpt.is_dir():
            raise RuntimeError(
                f"DonutPkrRunner: checkpoint not found at {self._model_path!r}. "
                "Run the finetune step or set DONUT_PKR_PATH env var."
            )
        if not (ckpt / "adapter_config.json").is_file():
            raise RuntimeError(
                f"DonutPkrRunner: {ckpt} is missing adapter_config.json — "
                "is this a LoRA adapter dir?"
            )

        import torch
        from transformers import DonutProcessor, VisionEncoderDecoderModel
        from peft import PeftModel

        if torch.cuda.is_available():
            device = "cuda"
        elif torch.backends.mps.is_available():
            device = "mps"
        else:
            device = "cpu"
        self._device = device

        # Processor + tokenizer come from the checkpoint (includes resized vocab
        # with the <s_receipt> task token added during finetune).
        self._processor = DonutProcessor.from_pretrained(str(ckpt))

        # Base model from HF. v2 finetune reuses the existing <s_cord-v2>
        # task token (no tokenizer expansion, no embedding resize).
        base = VisionEncoderDecoderModel.from_pretrained(_BASE_MODEL)
        # Tokenizer may have been resized in older v1 checkpoints; resize defensively.
        if len(self._processor.tokenizer) != base.decoder.config.vocab_size:
            base.decoder.resize_token_embeddings(len(self._processor.tokenizer))
        base.config.pad_token_id = self._processor.tokenizer.pad_token_id
        # Prefer <s_cord-v2> (v2 training); fall back to <s_receipt> (v1).
        for task_token in ("<s_cord-v2>", "<s_receipt>"):
            task_id = self._processor.tokenizer.convert_tokens_to_ids(task_token)
            if task_id is not None and task_id != self._processor.tokenizer.unk_token_id:
                base.config.decoder_start_token_id = task_id
                self._task_token = task_token
                break
        else:
            self._task_token = "<s_cord-v2>"

        # Attach LoRA adapter and merge for inference speed.
        peft_model = PeftModel.from_pretrained(base, str(ckpt))
        merged = peft_model.merge_and_unload()
        merged.to(device)
        merged.eval()
        self._model = merged

    # PKR-finetuned model emits "<s_receipt>{json}</s_receipt>" — not the CORD
    # tagged sequence. Override the generation prompt and decoder.

    def extract(self, image: Image.Image) -> dict:
        import torch

        self._load()
        proc = self._processor
        pixel_values = proc(image.convert("RGB"), return_tensors="pt").pixel_values.to(self._device)
        decoder_input_ids = proc.tokenizer(
            getattr(self, "_task_token", "<s_cord-v2>"),
            add_special_tokens=False, return_tensors="pt",
        ).input_ids.to(self._device)
        max_new_tokens = self._model.decoder.config.max_position_embeddings
        with torch.no_grad():
            outputs = self._model.generate(
                pixel_values,
                decoder_input_ids=decoder_input_ids,
                max_new_tokens=max_new_tokens,
                max_length=None,
                pad_token_id=proc.tokenizer.pad_token_id,
                eos_token_id=proc.tokenizer.eos_token_id,
                use_cache=True,
                num_beams=1,
                bad_words_ids=[[proc.tokenizer.unk_token_id]],
                return_dict_in_generate=True,
            )
        raw = proc.batch_decode(outputs.sequences, skip_special_tokens=False)[0]
        # Strip task tokens (either variant)
        payload = (raw
                   .replace("<s_cord-v2>", "")
                   .replace("</s_cord-v2>", "")
                   .replace("<s_receipt>", "")
                   .replace("</s_receipt>", ""))
        # Remove any other special tokens that slipped through
        for tok in (proc.tokenizer.bos_token, proc.tokenizer.eos_token, proc.tokenizer.pad_token):
            if tok:
                payload = payload.replace(tok, "")
        payload = payload.strip()
        try:
            parsed = json.loads(payload)
            if isinstance(parsed, dict):
                return parsed
        except (json.JSONDecodeError, ValueError):
            pass
        # Fallback: return raw text wrapped so the scorer doesn't crash.
        return {"_raw": payload[:2000]}
