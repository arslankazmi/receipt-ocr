"""Pipeline registry — named recipes that map to one of the wired comparator model_ids.

A pipeline is the smallest meaningful unit you can point at a receipt: "this model
chain produces this output shape." For the MVP every pipeline collapses to a single
``model_id`` from ``comparator.app._run_one_model()`` — that dispatcher already
handles all the OCR → LLM augmentation chains we care about. The deferred composable
abstraction would generalise this dict into ordered stage lists; for now, recipes are
flat.

Add a pipeline by adding a row below. Keys:

    model_id        — the comparator model_id to dispatch to
    label           — human-readable for the picker UI
    produces        — "schema_json" if the output is the full GroceryReceipt schema,
                      "markdown_only" if the model just emits markdown text
    engine_version  — optional pin for inspectable pipelines (e.g. PaddleOCR-VL v1.6)
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Literal


Produces = Literal["schema_json", "markdown_only"]


@dataclass(frozen=True)
class PipelineSpec:
    """One row in the registry. Frozen so callers can't accidentally mutate it."""
    name: str
    model_id: str
    label: str
    produces: Produces
    engine_version: str | None = None


_REGISTRY: tuple[PipelineSpec, ...] = (
    # PaddleOCR-VL emits markdown; comparator._run_one_model auto-augments with
    # Haiku to produce receipt_json (see _AUGMENT_WITH_RECEIPT_JSON in
    # comparator/app.py). One model_id, both outputs.
    PipelineSpec(
        name="paddleocr-vl",
        model_id="paddleocr-vl",
        label="PaddleOCR-VL v1.6 → Claude Haiku (markdown + JSON)",
        produces="schema_json",
        engine_version="v1.6",
    ),
    PipelineSpec(
        name="paddleocr-structure",
        model_id="paddleocr-structure",
        label="PP-StructureV3 → Claude Haiku (markdown + JSON)",
        produces="schema_json",
    ),
    PipelineSpec(
        name="claude-haiku-image",
        model_id="claude-haiku",
        label="Claude Haiku — image → JSON (one shot)",
        produces="schema_json",
    ),
    PipelineSpec(
        name="claude-sonnet-image",
        model_id="claude-sonnet",
        label="Claude Sonnet — image → JSON (one shot)",
        produces="schema_json",
    ),
    PipelineSpec(
        name="paddleocr+ollama",
        model_id="paddleocr-ollama",
        label="PaddleOCR → Ollama (local LLM)",
        produces="schema_json",
    ),
    PipelineSpec(
        name="paddleocr+haiku",
        model_id="paddleocr-haiku",
        label="PaddleOCR → Claude Haiku",
        produces="schema_json",
    ),
    PipelineSpec(
        name="easyocr+haiku",
        model_id="ocr-haiku",
        label="EasyOCR → Claude Haiku",
        produces="schema_json",
    ),
)


PIPELINES: dict[str, PipelineSpec] = {p.name: p for p in _REGISTRY}


def get(name: str) -> PipelineSpec:
    """Look up a pipeline by name. Raises ``KeyError`` with helpful message."""
    if name not in PIPELINES:
        raise KeyError(
            f"Unknown pipeline {name!r}. Available: {sorted(PIPELINES.keys())}"
        )
    return PIPELINES[name]
