"""Shared fixtures. Model inference is faked, so tests need no downloads."""

import sys
import time
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import app as app_module  # noqa: E402

SAMPLE = ROOT / "samples" / "clips" / "sample.mp4"


@pytest.fixture
def app(tmp_path, monkeypatch):
    monkeypatch.setattr(app_module, "UPLOAD_DIR", tmp_path)
    monkeypatch.setattr(app_module, "JOBS", {})
    monkeypatch.setattr(app_module, "transcribe_audio", lambda *a, **k: [
        {"start": 0.0, "end": 2.0, "text": "hello there", "words": []}])
    monkeypatch.setattr(app_module, "detect_audio_events", lambda *a: [])
    return app_module


@pytest.fixture
def client(app):
    return TestClient(app.app)


@pytest.fixture
def submit(app, client):
    def run(name="s.mp4", content=None, **data):
        response = client.post(
            "/api/submit", files={"video": (name, content or SAMPLE.read_bytes())},
            data={"skip_vision": "1", "fps": "1", **data})
        assert response.status_code == 200, response.text
        job_id = response.json()["job_id"]
        deadline = time.time() + 30
        while app.JOBS[job_id]["status"] in ("queued", "running"):
            assert time.time() < deadline, "job did not finish"
            time.sleep(0.05)
        return job_id
    return run
