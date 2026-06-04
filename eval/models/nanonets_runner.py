"""
NanonetsRunner — uses nanonets/Nanonets-OCR-s for receipt text extraction.

The model outputs markdown-formatted text. Uses a chat-style prompt to instruct
the model to extract all text from the receipt image.

Fallback chain: AutoModelForVision2Seq → Qwen2_5_VLForConditionalGeneration
(the model is architecturally Qwen2.5-VL and may not register with the generic class
depending on transformers version).
"""
from __future__ import annotations

import gc

from PIL import Image

from eval.models.base import ModelRunner

_HF_MODEL = "nanonets/Nanonets-OCR-s"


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


class NanonetsRunner(ModelRunner):
    model_id = "nanonets-ocr-s"

    def __init__(self) -> None:
        self._processor = None
        self._model = None
        self._device = None

    def _load(self) -> None:
        if self._model is not None:
            return

        import torch
        from transformers import AutoProcessor

        if torch.cuda.is_available():
            device = "cuda"
        elif torch.backends.mps.is_available():
            device = "mps"
        else:
            device = "cpu"

        self._device = device
        self._processor = AutoProcessor.from_pretrained(_HF_MODEL)

        try:
            from transformers import AutoModelForVision2Seq
            self._model = AutoModelForVision2Seq.from_pretrained(
                _HF_MODEL, torch_dtype="auto"
            )
        except (ValueError, TypeError, KeyError):
            from transformers import Qwen2_5_VLForConditionalGeneration
            self._model = Qwen2_5_VLForConditionalGeneration.from_pretrained(
                _HF_MODEL, torch_dtype="auto"
            )

        self._model.to(device)
        self._model.eval()

    def extract(self, image: Image.Image) -> dict:
        import torch

        try:
            self._load()
        except Exception as exc:
            raise RuntimeError(
                f"Failed to load {_HF_MODEL}. "
                "Ensure transformers>=4.45.0 is installed (pip install -U transformers). "
                f"Original error: {exc}"
            ) from exc

        messages = [
            {
                "role": "user",
                "content": [
                    {"type": "image"},
                    {"type": "text", "text": "Extract all text from this receipt. Output as markdown."},
                ],
            }
        ]

        prompt = self._processor.apply_chat_template(
            messages,
            tokenize=False,
            add_generation_prompt=True,
        )

        inputs = self._processor(
            text=prompt,
            images=[image.convert("RGB")],
            return_tensors="pt",
        ).to(self._model.device)

        with torch.no_grad():
            output_ids = self._model.generate(
                **inputs,
                max_new_tokens=2048,
                do_sample=False,
            )

        decoded = self._processor.batch_decode(
            output_ids, skip_special_tokens=True
        )[0].strip()

        return {
            "raw_text": decoded,
            "markdown": decoded,
            "engine": "nanonets-ocr-s",
        }

    def unload(self) -> None:
        del self._model, self._processor
        self._model = self._processor = None
        _free_mps()
