"""
DonutCordRunner — uses naver-clova-ix/donut-base-finetuned-cord-v2

The model outputs JSON in CORD's internal format:
  {"menu": [{"nm": "...", "cnt": "1", "unitprice": "...", "price": "..."}],
   "sub_total": {"subtotal_price": "...", "storenm": "..."},
   "total": {"total_price": "..."}}

This runner remaps that to our schema format.
"""
from __future__ import annotations

import gc
import json
import re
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


_HF_MODEL = "naver-clova-ix/donut-base-finetuned-cord-v2"
_TASK_PROMPT = "<s_cord-v2>"


def _parse_number(val) -> float | None:
    """Convert a value to float, handling KRW locale, commas, Rp prefix, etc."""
    if val is None:
        return None
    text = str(val).strip()
    # Remove currency prefixes/symbols
    text = re.sub(r"^(Rp\.?|KRW|₩|\$|£|€)\s*", "", text, flags=re.IGNORECASE)
    # Remove thousands separators (commas)
    text = text.replace(",", "")
    # Remove trailing non-numeric characters (e.g. "원")
    text = re.sub(r"[^\d.+-]", "", text)
    if not text:
        return None
    try:
        return float(text)
    except ValueError:
        return None


class DonutCordRunner(ModelRunner):
    model_id = "donut-cord"

    def __init__(self) -> None:
        self._processor = None
        self._model = None
        self._device = None

    def _load(self) -> None:
        if self._model is not None:
            return

        import torch
        from transformers import DonutProcessor, VisionEncoderDecoderModel

        if torch.cuda.is_available():
            device = "cuda"
        elif torch.backends.mps.is_available():
            device = "mps"
        else:
            device = "cpu"

        self._device = device
        self._processor = DonutProcessor.from_pretrained(_HF_MODEL)
        self._model = VisionEncoderDecoderModel.from_pretrained(_HF_MODEL)
        self._model.to(device)
        self._model.eval()

    def _decode_cord_json(self, sequence: str) -> dict:
        """Parse the CORD token sequence using processor.token2json.

        DonutProcessor outputs a special-token tagged format (e.g. <s_menu><s_nm>...)
        not valid JSON. token2json converts it to a plain dict.

        The result is wrapped as {"cord-v2": {...}} so we unwrap the inner dict.
        Falls back to regex JSON parsing for legacy compatibility.
        """
        if self._processor is not None and hasattr(self._processor, "token2json"):
            try:
                parsed = self._processor.token2json(sequence)
                # Unwrap top-level "cord-v2" key if present
                if "cord-v2" in parsed:
                    return parsed["cord-v2"]
                return parsed
            except Exception:
                pass

        # Fallback: try to parse JSON between tags
        match = re.search(r"<s_cord-v2>(.*?)</s_cord-v2>", sequence, re.DOTALL)
        if match:
            payload = match.group(1).strip()
        else:
            payload = sequence.strip()
        try:
            return json.loads(payload)
        except json.JSONDecodeError:
            return {}

    def _remap(self, cord: dict) -> dict:
        """Remap CORD internal format to our schema."""
        items = []
        menu_raw = cord.get("menu") or []
        # token2json returns a dict (not list) when there is only one menu item
        if isinstance(menu_raw, dict):
            menu_raw = [menu_raw]
        for idx, menu_item in enumerate(menu_raw, start=1):
            qty_raw = menu_item.get("cnt")
            try:
                qty = float(qty_raw) if qty_raw else 1.0
            except (ValueError, TypeError):
                qty = 1.0

            items.append({
                "line_number": idx,
                "name": menu_item.get("nm") or "",
                "quantity": qty,
                "unit": "each",
                "unit_price": _parse_number(menu_item.get("unitprice")),
                "total": _parse_number(menu_item.get("price")),
            })

        # CORD sometimes returns a list (multiple subtotal/total rows — subtotal + tax + service)
        # rather than a single dict. Coerce to dict by taking the first entry.
        def _as_dict(v) -> dict:
            if isinstance(v, dict):
                return v
            if isinstance(v, list) and v and isinstance(v[0], dict):
                return v[0]
            return {}

        sub_total = _as_dict(cord.get("sub_total"))
        total_block = _as_dict(cord.get("total"))

        store_name = sub_total.get("storenm") or ""
        total_val = _parse_number(total_block.get("total_price"))

        result: dict = {
            "store": {"name": store_name},
            "date": "1970-01-01",
            "currency": "KRW",
            "items": items,
        }
        if total_val is not None:
            result["total"] = total_val

        return result

    def extract(self, image: Image.Image) -> dict:
        import torch

        self._load()

        pixel_values = self._processor(
            image.convert("RGB"),
            return_tensors="pt",
        ).pixel_values.to(self._device)

        decoder_input_ids = self._processor.tokenizer(
            _TASK_PROMPT,
            add_special_tokens=False,
            return_tensors="pt",
        ).input_ids.to(self._device)

        max_new_tokens = self._model.decoder.config.max_position_embeddings
        with torch.no_grad():
            outputs = self._model.generate(
                pixel_values,
                decoder_input_ids=decoder_input_ids,
                max_new_tokens=max_new_tokens,
                max_length=None,  # suppress conflict with max_new_tokens
                pad_token_id=self._processor.tokenizer.pad_token_id,
                eos_token_id=self._processor.tokenizer.eos_token_id,
                use_cache=True,
                num_beams=1,
                bad_words_ids=[[self._processor.tokenizer.unk_token_id]],
                return_dict_in_generate=True,
            )

        raw_sequence = self._processor.batch_decode(
            outputs.sequences, skip_special_tokens=False
        )[0]

        cord_data = self._decode_cord_json(raw_sequence)
        return self._remap(cord_data)

    def unload(self) -> None:
        del self._model, self._processor
        self._model = self._processor = None
        self._device = None
        _free_mps()
