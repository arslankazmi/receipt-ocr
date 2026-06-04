"""LayoutLMv3PkrRunner — wraps LayoutLMv3Runner pointing at a locally-finetuned checkpoint."""
import os
from pathlib import Path

from eval.models.layoutlmv3 import LayoutLMv3Runner


class LayoutLMv3PkrRunner(LayoutLMv3Runner):
    """LayoutLMv3 runner that loads weights from a local finetuned checkpoint rather than HF.

    Default checkpoint dir: ``<repo_root>/models/layoutlmv3-pkr/``.
    Override via ``LAYOUTLMV3_PKR_PATH`` env var.
    Raises a clear error at load time if the checkpoint dir doesn't exist.
    """

    model_id = "layoutlmv3-pkr"

    def __init__(self, model_path: str | None = None) -> None:
        super().__init__()
        self._model_path = model_path or os.environ.get("LAYOUTLMV3_PKR_PATH") or str(
            Path(__file__).resolve().parents[2] / "models" / "layoutlmv3-pkr"
        )

    def _load(self) -> None:
        if self._model is not None:
            return
        if not Path(self._model_path).is_dir():
            raise RuntimeError(
                f"LayoutLMv3PkrRunner: checkpoint not found at {self._model_path!r}. "
                "Run the finetune step or set LAYOUTLMV3_PKR_PATH env var."
            )
        # _HF_MODEL is read inside LayoutLMv3Runner._load() method body,
        # so monkey-patching the module-level name is safe.
        from eval.models import layoutlmv3 as _lm
        original = _lm._HF_MODEL
        try:
            _lm._HF_MODEL = self._model_path
            super()._load()
        finally:
            _lm._HF_MODEL = original
