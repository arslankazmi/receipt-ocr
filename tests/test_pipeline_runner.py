"""Unit tests for pipeline.runner and pipeline.pipelines.

The runner has a hard dependency on comparator.app._run_one_model, which in
turn loads models. We monkey-patch _run_one_model so tests stay hermetic and
fast — the runner's *contract* (normalising the comparator output into
RunResult/RunError, sha hashing, latency, error capture) is what we verify.
"""
from __future__ import annotations

from pathlib import Path

import pytest

from pipeline.pipelines import PIPELINES, get


# ---------------------------------------------------------------------------
# Registry sanity
# ---------------------------------------------------------------------------

def test_registry_has_expected_pipelines() -> None:
    must_exist = {
        "paddleocr-vl",
        "claude-haiku-image",
        "claude-sonnet-image",
        "paddleocr+haiku",
        "paddleocr+ollama",
    }
    assert must_exist.issubset(PIPELINES.keys())


def test_paddleocr_vl_pinned_to_v16() -> None:
    p = get("paddleocr-vl")
    assert p.engine_version == "v1.6"


def test_get_unknown_pipeline_helpful_error() -> None:
    with pytest.raises(KeyError, match="Available:"):
        get("not-a-real-pipeline")


# ---------------------------------------------------------------------------
# Runner with a mocked dispatcher
# ---------------------------------------------------------------------------

@pytest.fixture
def fake_image(tmp_path: Path) -> Path:
    # A non-empty file — sha256_of just hashes the bytes, no real image needed
    p = tmp_path / "receipt.jpeg"
    p.write_bytes(b"\xff\xd8\xff\xe0\x00\x10JFIFfake")
    return p


def _patch_dispatcher(monkeypatch, return_value):
    """Replace _run_one_model on the comparator module."""
    from pipeline import runner as runner_mod
    # Touch the runner so it imports comparator.app once
    r = runner_mod.PipelineRunner()
    monkeypatch.setattr(r._comparator, "_run_one_model", lambda image, mid: return_value)
    return r


def test_runner_normalises_direct_schema_output(monkeypatch, fake_image: Path) -> None:
    payload = {
        "store": {"name": "Foo Mart", "branch": "Main"},
        "date": "2026-06-05",
        "currency": "PKR",
        "total": 999.5,
        "items": [{"name": "Bread", "quantity": 1, "total": 250}],
    }
    runner = _patch_dispatcher(monkeypatch, {"ok": True, "result": payload})
    out = runner.process(fake_image, "claude-haiku-image")
    from pipeline.runner import RunResult
    assert isinstance(out, RunResult)
    assert out.receipt_json is not None
    assert out.receipt_json["store"]["name"] == "Foo Mart"
    assert len(out.image_sha256) == 64  # any sha256 hex
    assert out.latency_ms >= 0


def test_runner_promotes_top_level_payload_when_no_receipt_json(monkeypatch, fake_image: Path) -> None:
    """When _run_one_model returns the schema fields directly (no wrapping)."""
    payload = {"store": {"name": "X"}, "items": [], "total": 0}
    runner = _patch_dispatcher(monkeypatch, payload)  # no {ok, result} wrapper
    out = runner.process(fake_image, "claude-haiku-image")
    from pipeline.runner import RunResult
    assert isinstance(out, RunResult)
    assert out.receipt_json == payload


def test_runner_picks_up_markdown_and_receipt_json(monkeypatch, fake_image: Path) -> None:
    """The paddleocr-vl path returns markdown + auto-augmented receipt_json."""
    payload = {
        "markdown": "## Servaid",
        "receipt_json": {"store": {"name": "Servaid Pharmacy"}, "items": []},
        "engine": "pp-vl",
    }
    runner = _patch_dispatcher(monkeypatch, {"ok": True, "result": payload})
    out = runner.process(fake_image, "paddleocr-vl")
    from pipeline.runner import RunResult
    assert isinstance(out, RunResult)
    assert out.markdown == "## Servaid"
    assert out.receipt_json["store"]["name"] == "Servaid Pharmacy"
    assert out.extras["engine"] == "pp-vl"


def test_runner_returns_runerror_on_dispatcher_exception(monkeypatch, fake_image: Path) -> None:
    from pipeline.runner import RunError
    runner = _patch_dispatcher(monkeypatch, None)
    # Override to raise instead
    def boom(*args, **kwargs):
        raise RuntimeError("model crashed")
    monkeypatch.setattr(runner._comparator, "_run_one_model", boom)
    out = runner.process(fake_image, "claude-haiku-image")
    assert isinstance(out, RunError)
    assert "model crashed" in out.error
    assert out.traceback and "model crashed" in out.traceback


def test_runner_returns_runerror_on_ok_false(monkeypatch, fake_image: Path) -> None:
    from pipeline.runner import RunError
    runner = _patch_dispatcher(monkeypatch, {"ok": False, "error": "401 unauthorized"})
    out = runner.process(fake_image, "claude-haiku-image")
    assert isinstance(out, RunError)
    assert "401" in out.error


def test_runner_returns_runerror_on_missing_image(tmp_path: Path, monkeypatch) -> None:
    from pipeline.runner import RunError, PipelineRunner
    runner = PipelineRunner()
    # Path that doesn't exist
    out = runner.process(tmp_path / "missing.jpg", "claude-haiku-image")
    assert isinstance(out, RunError)
    assert "cannot read image" in out.error


# ---------------------------------------------------------------------------
# discover_images
# ---------------------------------------------------------------------------

def test_discover_images_filters_suffixes(tmp_path: Path) -> None:
    from pipeline.runner import discover_images
    (tmp_path / "a.jpeg").write_bytes(b"x")
    (tmp_path / "b.png").write_bytes(b"x")
    (tmp_path / "c.txt").write_text("not an image")
    (tmp_path / ".hidden.jpg").write_bytes(b"x")  # excluded — leading dot
    out = discover_images(tmp_path)
    names = sorted(p.name for p in out)
    assert names == ["a.jpeg", "b.png"]


def test_discover_images_single_file(tmp_path: Path) -> None:
    from pipeline.runner import discover_images
    f = tmp_path / "one.jpg"
    f.write_bytes(b"x")
    out = discover_images(f)
    assert out == [f]


def test_discover_images_returns_empty_for_nonimage_file(tmp_path: Path) -> None:
    from pipeline.runner import discover_images
    f = tmp_path / "doc.txt"
    f.write_text("nope")
    assert discover_images(f) == []
