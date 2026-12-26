import json
import time

import pytest
from conftest import SAMPLE


def test_job_produces_subtitles_and_survives_restart(app, client, submit):
    job_id = submit()
    assert "hello there" in client.get(f"/api/job/{job_id}/subtitles.srt").text
    path = app.UPLOAD_DIR / job_id / "job.json"
    deadline = time.time() + 5
    while not path.exists() and time.time() < deadline:
        time.sleep(0.05)
    app.JOBS.clear()
    app.load_jobs()
    assert client.get(f"/view/{job_id}").status_code == 200
    assert client.get(f"/frame/{job_id}/frame_000001.jpg").status_code == 200


def test_ollama_failure_keeps_transcript(app, client, submit, monkeypatch):
    def offline(*args, **kwargs):
        raise RuntimeError("Could not reach Ollama")
    monkeypatch.setattr(app, "describe_frames", offline)
    job_id = submit(skip_vision="0")
    assert app.JOBS[job_id]["status"] == "done"
    assert "hello there" in client.get(f"/api/job/{job_id}/subtitles.srt").text
    assert "Could not reach Ollama" in client.get(f"/view/{job_id}").text


def test_failed_job_page_stops_refreshing(client, submit):
    page = client.get(f"/view/{submit(content=b'not a video')}").text
    assert "Processing failed" in page
    assert "http-equiv" not in page


@pytest.mark.parametrize("name,data", [
    ("notes.txt", {}), ("..", {}), ("a.mp4", {"fps": "nan"}), ("a.mp4", {"fps": "abc"}),
    ("a.mp4", {"batch": "0"}), ("a.mp4", {"whisper_model": "../evil.pt"}),
])
def test_bad_submissions_are_rejected(app, client, name, data):
    response = client.post("/api/submit", files={"video": (name, b"x")}, data=data)
    assert response.status_code == 400 and response.json()["error"]
    assert not app.JOBS


def test_upload_limit(app, client, monkeypatch):
    monkeypatch.setattr(app, "MAX_UPLOAD_MB", 1)
    assert client.post("/api/submit", files={"video": ("a.mp4", SAMPLE.read_bytes())}).status_code == 413


def test_video_ranges(client, submit):
    url, size = f"/video/{submit()}", SAMPLE.stat().st_size
    tail = client.get(url, headers={"Range": "bytes=-500"})
    assert tail.status_code == 206 and tail.content == SAMPLE.read_bytes()[-500:]
    past_end = client.get(url, headers={"Range": "bytes=0-999999999999"})
    assert past_end.headers["content-range"] == f"bytes 0-{size - 1}/{size}"
    assert client.get(url, headers={"Range": f"bytes={size}-"}).status_code == 416


def test_frame_route_only_serves_frames(app, client):
    app.JOBS["q"] = {"id": "q", "status": "queued"}
    for name in ("app.py", "..%5Cjob.json", "..%2Fjob.json", "job.json"):
        assert client.get(f"/frame/q/{name}").status_code == 404


def test_delete(app, client, submit):
    job_id = submit()
    app.JOBS[job_id]["status"] = "running"
    assert client.delete(f"/api/job/{job_id}").status_code == 409
    app.JOBS[job_id]["status"] = "done"
    assert client.delete(f"/api/job/{job_id}").status_code == 200
    assert not (app.UPLOAD_DIR / job_id).exists()
    assert client.get("/api/jobs").json() == []


def test_corrupt_saved_job_is_ignored(app):
    for name, text in (("a", "{broken"), ("b", json.dumps([1])), ("c", json.dumps({"id": "x"}))):
        (app.UPLOAD_DIR / name).mkdir()
        (app.UPLOAD_DIR / name / "job.json").write_text(text)
    app.load_jobs()
    assert app.JOBS == {}


def test_pages_make_no_external_requests(client):
    for page in ("/", "/setup"):
        assert "googleapis" not in client.get(page).text
    for font in ("inter", "jetbrains-mono", "plus-jakarta-sans"):
        assert client.get(f"/static/fonts/{font}.woff2").content[:4] == b"wOF2"
