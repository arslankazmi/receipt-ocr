"""JSONL on disk = source of truth. SQLite is a derived index for query/analytics.

Layout (one dir per batch run):

    data/batch_runs/<timestamp>_<pipeline>_<run_id>/
        manifest.json           # what ran, when, software versions
        results.jsonl           # one line per successful image
        errors.jsonl            # one line per failed image
        summary.csv             # flat (receipt, item) rows for spreadsheets
        images/                 # symlinks to original image paths

    data/receipts.db            # SQLite, rebuilt by ``reindex()``

Deleting the SQLite is safe — ``reindex()`` walks every batch_runs/*/results.jsonl
to rebuild it. The JSONL files are immutable once a batch finishes; this gives the
expense-tracker / paperless-ngx integrations a stable on-disk contract.
"""
from __future__ import annotations

import csv
import hashlib
import json
import os
import sqlite3
import sys
import time
from dataclasses import asdict, is_dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Iterable


# ---------------------------------------------------------------------------
# Paths
# ---------------------------------------------------------------------------

DEFAULT_BATCH_ROOT = Path("data/batch_runs")
DEFAULT_DB_PATH = Path("data/receipts.db")


def _utcnow_iso() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def _slug_now() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%d_%H-%M-%S")


def sha256_of(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def new_batch_dir(root: Path, pipeline_name: str) -> Path:
    """Create a fresh batch dir and return its path. Uses UTC timestamp + a short id."""
    short_id = hashlib.sha256(os.urandom(16)).hexdigest()[:8]
    safe_pipe = pipeline_name.replace("/", "_").replace("+", "_")
    d = root / f"{_slug_now()}_{safe_pipe}_{short_id}"
    (d / "images").mkdir(parents=True, exist_ok=True)
    return d


# ---------------------------------------------------------------------------
# Writers
# ---------------------------------------------------------------------------

def _to_jsonable(obj):
    """Best-effort JSON serializer for dataclasses, paths, datetimes, sets."""
    if obj is None or isinstance(obj, (bool, int, float, str)):
        return obj
    if isinstance(obj, Path):
        return str(obj)
    if isinstance(obj, (datetime,)):
        return obj.isoformat()
    if isinstance(obj, set):
        return sorted(obj)
    if is_dataclass(obj):
        return _to_jsonable(asdict(obj))
    if isinstance(obj, dict):
        return {str(k): _to_jsonable(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_to_jsonable(v) for v in obj]
    try:
        return str(obj)
    except Exception:
        return f"<{type(obj).__name__}>"


def write_batch(
    batch_dir: Path,
    pipeline_name: str,
    started_at: str,
    finished_at: str,
    results: list[dict],
    errors: list[dict],
    software_versions: dict | None = None,
) -> None:
    """Atomically finish a batch: write manifest, results.jsonl, errors.jsonl, summary.csv."""
    batch_dir.mkdir(parents=True, exist_ok=True)

    manifest = {
        "pipeline": pipeline_name,
        "started_at": started_at,
        "finished_at": finished_at,
        "n_images": len(results) + len(errors),
        "n_succeeded": len(results),
        "n_failed": len(errors),
        "software_versions": software_versions or {},
    }
    (batch_dir / "manifest.json").write_text(json.dumps(manifest, indent=2))

    with (batch_dir / "results.jsonl").open("w") as f:
        for r in results:
            f.write(json.dumps(_to_jsonable(r), ensure_ascii=False) + "\n")
    with (batch_dir / "errors.jsonl").open("w") as f:
        for e in errors:
            f.write(json.dumps(_to_jsonable(e), ensure_ascii=False) + "\n")

    _write_summary_csv(batch_dir, results)


def _write_summary_csv(batch_dir: Path, results: list[dict]) -> None:
    out = batch_dir / "summary.csv"
    with out.open("w", newline="") as f:
        w = csv.writer(f)
        w.writerow([
            "image", "image_sha256", "pipeline", "extracted_at",
            "store_name", "store_branch", "receipt_date", "currency", "total_amount",
            "line_number", "item_name", "quantity", "unit", "unit_price", "item_total",
        ])
        for r in results:
            schema = r.get("receipt_json") or {}
            if not isinstance(schema, dict):
                schema = {}
            store = schema.get("store") or {}
            store_name = (store.get("name") if isinstance(store, dict) else None) or ""
            store_branch = (store.get("branch") if isinstance(store, dict) else None) or ""
            common = [
                r.get("image", ""),
                r.get("image_sha256", ""),
                r.get("pipeline", ""),
                r.get("extracted_at", ""),
                store_name, store_branch,
                schema.get("date", "") or "",
                schema.get("currency", "") or "",
                schema.get("total", "") or "",
            ]
            items = schema.get("items") or []
            if not items:
                w.writerow(common + ["", "", "", "", "", ""])
                continue
            for item in items:
                if not isinstance(item, dict):
                    continue
                w.writerow(common + [
                    item.get("line_number", "") or "",
                    item.get("name", "") or "",
                    item.get("quantity", "") or "",
                    item.get("unit", "") or "",
                    item.get("unit_price", "") or "",
                    item.get("total", "") or item.get("total_price", "") or "",
                ])


# ---------------------------------------------------------------------------
# SQLite index
# ---------------------------------------------------------------------------

SCHEMA_SQL = """
CREATE TABLE IF NOT EXISTS receipts (
    id INTEGER PRIMARY KEY,
    image_sha256 TEXT NOT NULL UNIQUE,
    image_path TEXT NOT NULL,
    pipeline TEXT NOT NULL,
    extracted_at TEXT NOT NULL,
    store_name TEXT,
    store_branch TEXT,
    receipt_date TEXT,
    total_amount REAL,
    currency TEXT,
    raw_json TEXT NOT NULL,
    raw_markdown TEXT
);
CREATE TABLE IF NOT EXISTS items (
    id INTEGER PRIMARY KEY,
    receipt_id INTEGER NOT NULL REFERENCES receipts(id) ON DELETE CASCADE,
    line_number INTEGER,
    name TEXT NOT NULL,
    quantity REAL,
    unit TEXT,
    unit_price REAL,
    total_price REAL
);
CREATE INDEX IF NOT EXISTS idx_receipts_date ON receipts(receipt_date);
CREATE INDEX IF NOT EXISTS idx_receipts_store ON receipts(store_name);
CREATE INDEX IF NOT EXISTS idx_items_receipt ON items(receipt_id);
"""


def init_db(db_path: Path = DEFAULT_DB_PATH) -> sqlite3.Connection:
    """Create (or open) the SQLite database, ensuring the schema exists.

    Foreign keys must be enabled per-connection in SQLite for ON DELETE CASCADE
    to actually fire — without it, deleting a receipt leaves orphaned items.
    """
    db_path.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(str(db_path))
    conn.execute("PRAGMA foreign_keys = ON")
    conn.executescript(SCHEMA_SQL)
    conn.commit()
    return conn


def _coerce_float(v) -> float | None:
    if v is None or v == "":
        return None
    try:
        return float(v)
    except (TypeError, ValueError):
        return None


def index_result(conn: sqlite3.Connection, r: dict) -> int | None:
    """Insert one result row (with its items) into SQLite. Returns the receipt id, or None.

    De-duplicates on ``image_sha256`` — second-time inserts replace the existing
    receipt + items so re-running a pipeline is idempotent.
    """
    sha = r.get("image_sha256")
    if not sha:
        return None
    schema = r.get("receipt_json") or {}
    if not isinstance(schema, dict):
        schema = {}
    store = schema.get("store") or {}
    store_name = store.get("name") if isinstance(store, dict) else None
    store_branch = store.get("branch") if isinstance(store, dict) else None

    cur = conn.cursor()
    # Replace existing row + items if sha already present (CASCADE deletes items)
    cur.execute("DELETE FROM receipts WHERE image_sha256 = ?", (sha,))
    cur.execute(
        """
        INSERT INTO receipts
            (image_sha256, image_path, pipeline, extracted_at,
             store_name, store_branch, receipt_date, total_amount, currency,
             raw_json, raw_markdown)
        VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
        """,
        (
            sha,
            r.get("image", ""),
            r.get("pipeline", ""),
            r.get("extracted_at", _utcnow_iso()),
            store_name,
            store_branch,
            schema.get("date") or None,
            _coerce_float(schema.get("total")),
            schema.get("currency") or None,
            json.dumps(schema, ensure_ascii=False),
            r.get("markdown") or None,
        ),
    )
    receipt_id = cur.lastrowid

    items = schema.get("items") or []
    if isinstance(items, list):
        rows = []
        for item in items:
            if not isinstance(item, dict):
                continue
            rows.append((
                receipt_id,
                item.get("line_number"),
                str(item.get("name") or ""),
                _coerce_float(item.get("quantity")),
                item.get("unit") or None,
                _coerce_float(item.get("unit_price")),
                _coerce_float(item.get("total") or item.get("total_price")),
            ))
        if rows:
            cur.executemany(
                """INSERT INTO items
                    (receipt_id, line_number, name, quantity, unit, unit_price, total_price)
                   VALUES (?, ?, ?, ?, ?, ?, ?)""",
                rows,
            )
    conn.commit()
    return receipt_id


def reindex(
    batch_root: Path = DEFAULT_BATCH_ROOT,
    db_path: Path = DEFAULT_DB_PATH,
    *,
    verbose: bool = True,
) -> dict:
    """Rebuild SQLite from every results.jsonl under ``batch_root``.

    Safe to call repeatedly: per-sha dedup keeps the table clean. Returns stats.
    """
    conn = init_db(db_path)
    runs = sorted(batch_root.glob("*/results.jsonl")) if batch_root.is_dir() else []
    n_runs, n_receipts, n_items_before = 0, 0, _row_count(conn, "items")
    for run in runs:
        n_runs += 1
        for line in run.read_text().splitlines():
            line = line.strip()
            if not line:
                continue
            try:
                rec = json.loads(line)
            except json.JSONDecodeError:
                continue
            rid = index_result(conn, rec)
            if rid:
                n_receipts += 1
        if verbose:
            print(f"  indexed {run}", file=sys.stderr)
    n_items_after = _row_count(conn, "items")
    conn.close()
    return {
        "n_runs": n_runs,
        "n_receipts_seen": n_receipts,
        "items_before": n_items_before,
        "items_after": n_items_after,
        "db_path": str(db_path),
    }


def _row_count(conn: sqlite3.Connection, table: str) -> int:
    cur = conn.execute(f"SELECT COUNT(*) FROM {table}")
    return int(cur.fetchone()[0])
