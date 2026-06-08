"""Pre-download PaddleOCR-VL pipeline models with visible progress.

Why this exists: instantiating ``PaddleOCRVL(pipeline_version=...)`` triggers
silent multi-GB downloads on first run via HuggingFace's snapshot_download.
That can take 10–30 minutes, and naive shell piping (e.g. ``| tail``) hides
the tqdm progress bars completely.

This script:
  • Reads the pipeline YAML for the requested version
  • Lists every model the pipeline references with its expected size
  • Triggers downloads sequentially so tqdm progress bars print clearly
  • Skips any model already present in ``~/.paddlex/official_models/``
  • Prints cache totals before + after

Usage:
  uv run python scripts/download_paddleocr_vl_models.py --pipeline-version v1.6
  uv run python scripts/download_paddleocr_vl_models.py --pipeline-version v1.5

Stream output unbuffered (e.g. ``python -u``) so progress bars render live in
interactive terminals. Do NOT pipe the output through ``tail`` / ``head``.
"""
from __future__ import annotations

import argparse
import os
import shutil
import sys
import time
from pathlib import Path

import yaml


CACHE_DIR = Path.home() / ".paddlex" / "official_models"


def _cache_size_bytes() -> int:
    if not CACHE_DIR.is_dir():
        return 0
    total = 0
    for root, _, files in os.walk(CACHE_DIR):
        for f in files:
            try:
                total += (Path(root) / f).stat().st_size
            except OSError:
                pass
    return total


def _human(n: int) -> str:
    for unit in ("B", "KB", "MB", "GB", "TB"):
        if n < 1024:
            return f"{n:.1f} {unit}"
        n /= 1024
    return f"{n:.1f} PB"


def _resolve_pipeline_config(version: str) -> Path:
    import paddlex
    package_root = Path(paddlex.__file__).parent
    candidates = [
        package_root / "configs" / "pipelines" / f"PaddleOCR-VL-{version.lstrip('v')}.yaml",
        package_root / "configs" / "pipelines" / f"PaddleOCR-VL.yaml",
    ]
    for c in candidates:
        if c.is_file():
            return c
    raise FileNotFoundError(
        f"No pipeline config found for PaddleOCR-VL {version!r}. "
        f"Tried: {[str(c) for c in candidates]}"
    )


def _list_required_models(config_path: Path) -> list[str]:
    """Walk the pipeline YAML and return every model_name it references."""
    with config_path.open() as f:
        cfg = yaml.safe_load(f)

    found: list[str] = []
    def walk(node) -> None:
        if isinstance(node, dict):
            for k, v in node.items():
                if k == "model_name" and isinstance(v, str):
                    found.append(v)
                else:
                    walk(v)
        elif isinstance(node, list):
            for item in node:
                walk(item)

    walk(cfg)
    # de-dup while preserving order
    seen = set()
    return [m for m in found if not (m in seen or seen.add(m))]


def _model_present(model_name: str) -> bool:
    """Return True if model is cached and looks complete (has inference.json or similar)."""
    d = CACHE_DIR / model_name
    if not d.is_dir():
        return False
    # Heuristic completeness: any of these files indicates a finished extraction
    for marker in ("inference.json", "config.json", "inference.pdiparams"):
        if (d / marker).exists():
            return True
    # Otherwise the dir may be a leftover partial — treat as missing
    return False


def _download_one(model_name: str) -> None:
    """Trigger the paddlex download path for a single official model.

    The first model that actually touches a hoster blocks; tqdm progress bars
    from huggingface_hub stream straight to stderr while it runs.
    """
    # Importing lazily so 'list' / 'help' modes don't pay the heavy import cost.
    from paddlex.inference.utils.official_models import official_models
    # `official_models` is a dict-like mapping {model_name: cached_path}. Accessing
    # an entry triggers the lazy download via paddlex's hoster resolution.
    _ = official_models[model_name]


def main() -> int:
    p = argparse.ArgumentParser(
        description="Pre-download PaddleOCR-VL pipeline models with visible progress.",
    )
    p.add_argument("--pipeline-version", default="v1.6",
                   help="PaddleOCR-VL pipeline version (default: v1.6)")
    p.add_argument("--list", action="store_true",
                   help="List required models for this version and exit")
    p.add_argument("--force", action="store_true",
                   help="Re-download even if cached (deletes existing dirs first)")
    args = p.parse_args()

    # Allow upstream model-source checks to fall through to HuggingFace silently
    os.environ.setdefault("PADDLE_PDX_DISABLE_MODEL_SOURCE_CHECK", "True")

    config_path = _resolve_pipeline_config(args.pipeline_version)
    print(f"Pipeline config: {config_path}")

    models = _list_required_models(config_path)
    if not models:
        print("⚠ No model_name entries in config; nothing to do.", file=sys.stderr)
        return 1

    print(f"\nPaddleOCR-VL {args.pipeline_version} requires {len(models)} model(s):")
    for m in models:
        present = _model_present(m)
        d = CACHE_DIR / m
        size = _human(sum(f.stat().st_size for f in d.rglob('*') if f.is_file())) if present else "—"
        marker = "✓" if present else "↓"
        print(f"  {marker} {m:40s}  {size:>10s}  ({d if present else 'missing'})")

    if args.list:
        return 0

    todo = [m for m in models if args.force or not _model_present(m)]
    if not todo:
        print(f"\nAll models already cached at {CACHE_DIR}. Nothing to download.")
        print(f"Cache total: {_human(_cache_size_bytes())}")
        return 0

    if args.force:
        for m in todo:
            d = CACHE_DIR / m
            if d.is_dir():
                print(f"  removing existing {d}")
                shutil.rmtree(d)

    initial_cache = _cache_size_bytes()
    print(f"\nCache before: {_human(initial_cache)} at {CACHE_DIR}")
    print(f"Downloading {len(todo)} model(s). Live tqdm progress follows.\n")

    for i, m in enumerate(todo, 1):
        d = CACHE_DIR / m
        before = _cache_size_bytes()
        t0 = time.monotonic()
        print(f"━━━ [{i}/{len(todo)}] {m} ━━━", flush=True)
        try:
            _download_one(m)
        except Exception as exc:
            print(f"  ✗ FAILED: {exc}", file=sys.stderr, flush=True)
            return 2
        dt = time.monotonic() - t0
        delta = _cache_size_bytes() - before
        print(f"  ✓ done in {dt:.0f}s, +{_human(delta)} → {d}\n", flush=True)

    print(f"Cache after: {_human(_cache_size_bytes())}")
    print(f"\nAll models for PaddleOCR-VL {args.pipeline_version} ready.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
