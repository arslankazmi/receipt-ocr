"""CLI: ``python -m pipeline <run|reindex|list-pipelines|preflight>``.

This is the universal interface paperless-ngx, ad-hoc scripts, and the future
expense tracker will share. Keep it boring: argparse + json on stdout, errors
on stderr, non-zero exits on failure.
"""
from __future__ import annotations

import argparse
import json
import sys
from datetime import datetime, timezone
from pathlib import Path

from pipeline.pipelines import PIPELINES, get as get_pipeline
from pipeline.runner import (
    PipelineRunner,
    RunError,
    discover_images,
    run_batch,
    software_versions,
)
from pipeline.storage import (
    DEFAULT_BATCH_ROOT,
    DEFAULT_DB_PATH,
    _to_jsonable,
    init_db,
    new_batch_dir,
    reindex,
    write_batch,
)


def _utcnow_iso() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


# ---------------------------------------------------------------------------
# Subcommands
# ---------------------------------------------------------------------------

def cmd_list_pipelines(args: argparse.Namespace) -> int:
    rows = []
    width = max(len(p.name) for p in PIPELINES.values()) + 2
    for p in PIPELINES.values():
        engine = f" ({p.engine_version})" if p.engine_version else ""
        rows.append(f"  {p.name:<{width}} {p.label}{engine}")
    if args.json:
        out = {name: {
            "model_id": p.model_id,
            "label": p.label,
            "produces": p.produces,
            "engine_version": p.engine_version,
        } for name, p in PIPELINES.items()}
        print(json.dumps(out, indent=2))
    else:
        print(f"Available pipelines ({len(PIPELINES)}):")
        for r in rows:
            print(r)
    return 0


def cmd_run(args: argparse.Namespace) -> int:
    # Validate pipeline early so we fail fast with a helpful message.
    try:
        spec = get_pipeline(args.pipeline)
    except KeyError as exc:
        print(str(exc), file=sys.stderr)
        return 2

    input_path = Path(args.input).expanduser().resolve()
    if not input_path.exists():
        print(f"input not found: {input_path}", file=sys.stderr)
        return 2

    images = discover_images(input_path)
    if not images:
        print(
            f"no images at {input_path} (supported: jpg, jpeg, png, webp, "
            "bmp, tif, tiff, pdf)",
            file=sys.stderr,
        )
        return 2

    # Output mode --------------------------------------------------------
    # "-" → stdout single-image JSON (paperless-ngx external-tool signature)
    # "PATH" → write a batch dir under PATH (defaults to data/batch_runs/)
    started = _utcnow_iso()
    runner = PipelineRunner()
    if args.output == "-":
        # Single-image stdout mode. Refuse if user pointed at a directory with
        # multiple images — too easy to misuse.
        if len(images) > 1:
            print(
                f"--output - expects a single image, got {len(images)} from "
                f"{input_path}",
                file=sys.stderr,
            )
            return 2
        out = runner.process(images[0], args.pipeline)
        # RunError serialises with traceback; RunResult is the schema-shaped row
        print(json.dumps(_to_jsonable(out), indent=2 if args.pretty else None))
        return 0 if not isinstance(out, RunError) else 1

    out_root = Path(args.output).expanduser().resolve()
    out_root.mkdir(parents=True, exist_ok=True)
    batch_dir = new_batch_dir(out_root, args.pipeline)
    print(f"→ batch dir: {batch_dir}", file=sys.stderr)
    print(f"→ pipeline:  {args.pipeline}  ({spec.label})", file=sys.stderr)
    print(f"→ images:    {len(images)}", file=sys.stderr)

    def _on_progress(i: int, total: int, item) -> None:
        if isinstance(item, RunError):
            print(f"  [{i}/{total}] FAIL {Path(item.image).name}: {item.error[:120]}",
                  file=sys.stderr, flush=True)
        else:
            store = ""
            if isinstance(item.receipt_json, dict):
                s = item.receipt_json.get("store")
                if isinstance(s, dict):
                    store = f"  store={s.get('name', '')[:32]!r}"
            print(f"  [{i}/{total}] ok   {Path(item.image).name} "
                  f"latency={item.latency_ms}ms{store}",
                  file=sys.stderr, flush=True)

    results, errors = run_batch(images, args.pipeline, on_progress=_on_progress)
    finished = _utcnow_iso()

    # Persist
    write_batch(
        batch_dir=batch_dir,
        pipeline_name=args.pipeline,
        started_at=started,
        finished_at=finished,
        results=[_to_jsonable(r) for r in results],
        errors=[_to_jsonable(e) for e in errors],
        software_versions=software_versions(),
    )
    # Symlink images into the batch dir for the audit trail.
    for img in images:
        link = batch_dir / "images" / img.name
        if not link.exists():
            try:
                link.symlink_to(img.resolve())
            except OSError:
                pass

    # Optionally index into SQLite. Default ON; --no-index to skip.
    if not args.no_index:
        conn = init_db(DEFAULT_DB_PATH)
        from pipeline.storage import index_result
        n_indexed = 0
        for r in results:
            r_dict = _to_jsonable(r)
            if index_result(conn, r_dict):
                n_indexed += 1
        conn.close()
        print(f"→ indexed {n_indexed} receipts into {DEFAULT_DB_PATH}",
              file=sys.stderr)

    print(
        f"\n✓ done: {len(results)} ok, {len(errors)} failed → {batch_dir}",
        file=sys.stderr,
    )
    return 0 if not errors else (0 if results else 1)


def cmd_reindex(args: argparse.Namespace) -> int:
    root = Path(args.batch_root).expanduser().resolve()
    db = Path(args.db).expanduser().resolve()
    stats = reindex(root, db)
    print(json.dumps(stats, indent=2))
    return 0


def cmd_preflight(args: argparse.Namespace) -> int:
    """Pre-download PaddleOCR-VL pipeline models with visible progress.

    Thin wrapper that just dispatches to ``scripts/download_paddleocr_vl_models.py``.
    Kept inside the CLI so users don't have to remember a separate script path.
    """
    import runpy
    sys.argv = [
        "download_paddleocr_vl_models.py",
        "--pipeline-version", args.pipeline_version,
    ]
    if args.list:
        sys.argv.append("--list")
    if args.force:
        sys.argv.append("--force")
    try:
        runpy.run_path("scripts/download_paddleocr_vl_models.py", run_name="__main__")
    except SystemExit as e:
        return int(e.code or 0)
    return 0


# ---------------------------------------------------------------------------
# Top-level parser
# ---------------------------------------------------------------------------

def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        prog="pipeline",
        description="Production receipt-extraction pipeline runner.",
    )
    sub = p.add_subparsers(dest="cmd", required=True)

    sp = sub.add_parser("run", help="Run a pipeline over an image or folder.")
    sp.add_argument("--pipeline", required=True, help="Pipeline name (see list-pipelines)")
    sp.add_argument("--input", required=True, help="Image file or folder of images")
    sp.add_argument(
        "--output", default=str(DEFAULT_BATCH_ROOT),
        help="Output dir (creates a batch sub-dir), or '-' to print one image's "
        "JSON to stdout (paperless-ngx style)",
    )
    sp.add_argument("--no-index", action="store_true",
                    help="Skip SQLite indexing of this batch")
    sp.add_argument("--pretty", action="store_true",
                    help="Pretty-print JSON when --output -")
    sp.set_defaults(func=cmd_run)

    sp = sub.add_parser("list-pipelines", help="List the wired pipelines.")
    sp.add_argument("--json", action="store_true")
    sp.set_defaults(func=cmd_list_pipelines)

    sp = sub.add_parser("reindex", help="Rebuild SQLite from JSONL batch results.")
    sp.add_argument("--batch-root", default=str(DEFAULT_BATCH_ROOT))
    sp.add_argument("--db", default=str(DEFAULT_DB_PATH))
    sp.set_defaults(func=cmd_reindex)

    sp = sub.add_parser(
        "preflight",
        help="Pre-download PaddleOCR-VL pipeline models (with visible progress).",
    )
    sp.add_argument("--pipeline-version", default="v1.6")
    sp.add_argument("--list", action="store_true")
    sp.add_argument("--force", action="store_true")
    sp.set_defaults(func=cmd_preflight)

    return p


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    return args.func(args)


if __name__ == "__main__":
    sys.exit(main())
