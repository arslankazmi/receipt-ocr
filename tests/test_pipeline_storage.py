"""Unit tests for pipeline.storage — JSONL persistence + SQLite index round trip."""
from __future__ import annotations

import json
import sqlite3
from pathlib import Path

import pytest

from pipeline.storage import (
    init_db,
    index_result,
    new_batch_dir,
    reindex,
    sha256_of,
    write_batch,
    _to_jsonable,
)


@pytest.fixture
def tmp_batch_root(tmp_path: Path) -> Path:
    root = tmp_path / "batch_runs"
    root.mkdir()
    return root


@pytest.fixture
def tmp_db(tmp_path: Path) -> Path:
    return tmp_path / "receipts.db"


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _sample_result(
    image: str = "/tmp/receipts/abc.jpeg",
    sha: str = "a" * 64,
    pipeline: str = "claude-haiku-image",
    store: str = "Servaid Pharmacy",
    total: float = 2260.0,
    n_items: int = 2,
) -> dict:
    return {
        "image": image,
        "image_sha256": sha,
        "pipeline": pipeline,
        "extracted_at": "2026-06-05T10:00:00Z",
        "latency_ms": 12000,
        "markdown": "## Receipt",
        "receipt_json": {
            "store": {"name": store, "branch": "Wapda Town"},
            "date": "2025-12-07",
            "currency": "PKR",
            "total": total,
            "items": [
                {
                    "line_number": i,
                    "name": f"Item {i}",
                    "quantity": float(i),
                    "unit": "each",
                    "unit_price": 100.0 * i,
                    "total": 100.0 * i * i,
                }
                for i in range(1, n_items + 1)
            ],
        },
        "extras": {},
    }


# ---------------------------------------------------------------------------
# Tests
# ---------------------------------------------------------------------------

def test_sha256_of_file(tmp_path: Path) -> None:
    p = tmp_path / "x.txt"
    p.write_bytes(b"hello")
    assert sha256_of(p) == "2cf24dba5fb0a30e26e83b2ac5b9e29e1b161e5c1fa7425e73043362938b9824"


def test_new_batch_dir_unique(tmp_batch_root: Path) -> None:
    a = new_batch_dir(tmp_batch_root, "claude-haiku-image")
    b = new_batch_dir(tmp_batch_root, "claude-haiku-image")
    assert a != b
    assert (a / "images").is_dir()
    assert (b / "images").is_dir()


def test_write_batch_persists_all_files(tmp_batch_root: Path) -> None:
    batch_dir = new_batch_dir(tmp_batch_root, "claude-haiku-image")
    write_batch(
        batch_dir=batch_dir,
        pipeline_name="claude-haiku-image",
        started_at="2026-06-05T10:00:00Z",
        finished_at="2026-06-05T10:00:30Z",
        results=[_sample_result()],
        errors=[],
        software_versions={"paddleocr": "3.6.0"},
    )
    manifest = json.loads((batch_dir / "manifest.json").read_text())
    assert manifest["n_succeeded"] == 1
    assert manifest["n_failed"] == 0
    assert manifest["pipeline"] == "claude-haiku-image"
    assert manifest["software_versions"]["paddleocr"] == "3.6.0"

    results_lines = (batch_dir / "results.jsonl").read_text().splitlines()
    assert len(results_lines) == 1
    rec = json.loads(results_lines[0])
    assert rec["image_sha256"] == "a" * 64

    # summary.csv: header + 2 item rows
    csv_lines = (batch_dir / "summary.csv").read_text().splitlines()
    assert len(csv_lines) == 3  # header + 2 items
    assert csv_lines[0].startswith("image,image_sha256")


def test_sqlite_index_round_trip(tmp_db: Path) -> None:
    conn = init_db(tmp_db)
    rid = index_result(conn, _sample_result())
    assert rid is not None

    row = conn.execute("SELECT store_name, currency, total_amount FROM receipts WHERE id = ?", (rid,)).fetchone()
    assert row == ("Servaid Pharmacy", "PKR", 2260.0)

    items = conn.execute("SELECT name, quantity, total_price FROM items WHERE receipt_id = ? ORDER BY line_number", (rid,)).fetchall()
    assert items == [("Item 1", 1.0, 100.0), ("Item 2", 2.0, 400.0)]


def test_index_dedup_on_sha(tmp_db: Path) -> None:
    """Indexing the same sha twice replaces the row + items, leaving exactly one receipt."""
    conn = init_db(tmp_db)
    index_result(conn, _sample_result(store="Old Name", n_items=3))
    index_result(conn, _sample_result(store="New Name", n_items=1))

    rows = conn.execute("SELECT store_name FROM receipts").fetchall()
    assert rows == [("New Name",)]
    items = conn.execute("SELECT COUNT(*) FROM items").fetchone()[0]
    assert items == 1


def test_reindex_from_batch_root(tmp_batch_root: Path, tmp_db: Path) -> None:
    # Write two batches with overlapping shas
    d1 = new_batch_dir(tmp_batch_root, "claude-haiku-image")
    write_batch(
        batch_dir=d1,
        pipeline_name="claude-haiku-image",
        started_at="2026-06-05T09:00:00Z",
        finished_at="2026-06-05T09:00:30Z",
        results=[_sample_result(sha="b" * 64, store="Store A")],
        errors=[],
    )
    d2 = new_batch_dir(tmp_batch_root, "paddleocr-vl")
    write_batch(
        batch_dir=d2,
        pipeline_name="paddleocr-vl",
        started_at="2026-06-05T09:01:00Z",
        finished_at="2026-06-05T09:01:30Z",
        results=[
            _sample_result(sha="b" * 64, store="Store A re-ran"),  # dup sha → replace
            _sample_result(sha="c" * 64, store="Store B"),         # new
        ],
        errors=[],
    )
    stats = reindex(tmp_batch_root, tmp_db, verbose=False)
    assert stats["n_runs"] == 2
    # 3 receipts seen, but only 2 unique shas
    assert stats["n_receipts_seen"] == 3

    conn = sqlite3.connect(str(tmp_db))
    stores = sorted(r[0] for r in conn.execute("SELECT store_name FROM receipts"))
    assert stores == ["Store A re-ran", "Store B"]
    conn.close()


def test_to_jsonable_handles_misc_types(tmp_path: Path) -> None:
    from dataclasses import dataclass
    @dataclass
    class X:
        a: int
        b: Path
    out = _to_jsonable(X(a=1, b=tmp_path))
    assert out == {"a": 1, "b": str(tmp_path)}

    # set → sorted list
    assert _to_jsonable({1, 3, 2}) == [1, 2, 3]
