"""In-process tests for batch_runner/app.py endpoints.

Uses ``httpx.AsyncClient`` against the ASGI app directly — no real network,
no model downloads. The pipeline runner inside the worker is monkey-patched to
return a fixed payload so the test stays fast.
"""
from __future__ import annotations

import asyncio
import io
from pathlib import Path

import httpx
import pytest
from httpx import ASGITransport


@pytest.fixture
def configured_app(tmp_path: Path, monkeypatch):
    """Boot the app with isolated batch root + DB, and a stubbed worker."""
    import batch_runner.app as ba

    monkeypatch.setattr(ba, "BATCH_ROOT", tmp_path / "batch_runs")
    monkeypatch.setattr(ba, "DB_PATH", tmp_path / "receipts.db")
    (tmp_path / "batch_runs").mkdir(parents=True, exist_ok=True)

    # Force PipelineRunner.process to return a canned RunResult instead of
    # dispatching through comparator.
    from pipeline.runner import RunResult

    def fake_process(self, image_path: Path, pipeline_name: str):
        return RunResult(
            image=str(image_path),
            image_sha256="d" * 64,
            pipeline=pipeline_name,
            extracted_at="2026-06-05T10:00:00Z",
            latency_ms=42,
            markdown="## fake",
            receipt_json={
                "store": {"name": "Fake Store"},
                "currency": "PKR",
                "total": 100.0,
                "items": [{"line_number": 1, "name": "Bread", "quantity": 1, "total": 100.0}],
            },
            extras={},
        )

    from pipeline.runner import PipelineRunner
    monkeypatch.setattr(PipelineRunner, "process", fake_process)

    return ba.app


@pytest.mark.asyncio
async def test_pipelines_endpoint(configured_app) -> None:
    transport = ASGITransport(app=configured_app)
    async with httpx.AsyncClient(transport=transport, base_url="http://test") as client:
        r = await client.get("/api/pipelines")
    assert r.status_code == 200
    data = r.json()
    assert "paddleocr-vl" in data
    assert data["paddleocr-vl"]["engine_version"] == "v1.6"


@pytest.mark.asyncio
async def test_batch_endpoint_runs_and_persists(configured_app, tmp_path: Path) -> None:
    transport = ASGITransport(app=configured_app)
    async with httpx.AsyncClient(transport=transport, base_url="http://test") as client:
        # Upload 2 fake images
        files = [
            ("images", ("a.jpeg", b"\xff\xd8\xff\xe0fake-a", "image/jpeg")),
            ("images", ("b.jpeg", b"\xff\xd8\xff\xe0fake-b", "image/jpeg")),
        ]
        r = await client.post("/api/batch", data={"pipeline": "claude-haiku-image"}, files=files)
        assert r.status_code == 200, r.text
        body = r.json()
        assert body["n_images"] == 2
        batch_id = body["batch_id"]

        # Wait for the worker thread to finish — poll the status endpoint
        for _ in range(40):  # up to 4 seconds
            await asyncio.sleep(0.1)
            s = (await client.get(f"/api/batch/{batch_id}")).json()
            if s.get("finished"):
                break
        assert s["finished"] is True
        assert len(s["results"]) == 2
        assert len(s["errors"]) == 0

    # On-disk persistence check
    import batch_runner.app as ba
    runs = sorted(ba.BATCH_ROOT.iterdir())
    assert len(runs) == 1
    d = runs[0]
    assert (d / "manifest.json").exists()
    assert (d / "results.jsonl").exists()
    assert (d / "summary.csv").exists()
    lines = (d / "results.jsonl").read_text().splitlines()
    assert len(lines) == 2


@pytest.mark.asyncio
async def test_runs_endpoint_returns_past_batches(configured_app, tmp_path: Path) -> None:
    # Seed a fake past run on disk so /api/runs sees it.
    import batch_runner.app as ba
    import json
    d = ba.BATCH_ROOT / "2026-06-05_00-00-00_claude-haiku-image_aaaaaaaa"
    (d / "images").mkdir(parents=True)
    (d / "manifest.json").write_text(json.dumps({
        "pipeline": "claude-haiku-image",
        "started_at": "2026-06-05T00:00:00Z",
        "finished_at": "2026-06-05T00:01:00Z",
        "n_images": 3,
        "n_succeeded": 2,
        "n_failed": 1,
    }))
    (d / "results.jsonl").write_text("")
    (d / "errors.jsonl").write_text("")

    transport = ASGITransport(app=configured_app)
    async with httpx.AsyncClient(transport=transport, base_url="http://test") as client:
        r = await client.get("/api/runs")
    assert r.status_code == 200
    runs = r.json()
    assert len(runs) == 1
    assert runs[0]["pipeline"] == "claude-haiku-image"
    assert runs[0]["n_images"] == 3


@pytest.mark.asyncio
async def test_unknown_pipeline_returns_400(configured_app) -> None:
    transport = ASGITransport(app=configured_app)
    async with httpx.AsyncClient(transport=transport, base_url="http://test") as client:
        files = [("images", ("x.jpg", b"x", "image/jpeg"))]
        r = await client.post("/api/batch", data={"pipeline": "no-such-pipeline"}, files=files)
    assert r.status_code == 400


@pytest.mark.asyncio
async def test_batch_not_found_returns_404(configured_app) -> None:
    transport = ASGITransport(app=configured_app)
    async with httpx.AsyncClient(transport=transport, base_url="http://test") as client:
        r = await client.get("/api/batch/does-not-exist")
    assert r.status_code == 404
