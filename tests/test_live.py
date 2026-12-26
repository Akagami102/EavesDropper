import http.server
import threading
import time

import pytest
import torch
from PIL import Image
from conftest import SAMPLE

import live_routes
import train_anomaly
from pipeline import anomaly, live

OPTS = {"whisper_model": "base", "language": "", "vision": "detect", "vision_model": "x", "sensitivity": "normal",
        "chunk_seconds": 5}
THEFT = {"category": "theft", "source": "video", "score": 0.9, "reason": "r"}
REPLIES = {}


@pytest.fixture(autouse=True)
def fake_models(monkeypatch):
    monkeypatch.setattr(live, "detect_audio_events", lambda path: [
        {"label": "Screaming", "start": 0, "end": 2, "score": 0.8}])
    monkeypatch.setattr(live, "transcribe_audio", lambda path, model, language: [
        {"start": 0, "end": 1, "text": "real words", "no_speech_prob": 0.1, "confidence": -0.3},
        {"start": 1, "end": 2, "text": "Thank you.", "no_speech_prob": 0.9, "confidence": -0.3},
        {"start": 1, "end": 2, "text": "noise", "no_speech_prob": 0.1, "confidence": -6}])
    monkeypatch.setattr(anomaly, "trained_alert", lambda frames: dict(THEFT))
    REPLIES.update(margin=-5, details='{"description": "A person walks past."}')
    monkeypatch.setattr(anomaly, "ask_ollama", fake_ollama)


def fake_ollama(payload):
    if isinstance(REPLIES["margin"], Exception):
        raise REPLIES["margin"]
    if "format" in payload:
        return {"response": REPLIES["details"]}
    return {"response": "No", "logprobs": [{"top_logprobs": [
        {"token": "Yes", "logprob": REPLIES["margin"] - 1}, {"token": "No", "logprob": -1}]}]}


@pytest.fixture
def webhook():
    received = []

    class Handler(http.server.BaseHTTPRequestHandler):
        def do_POST(self):
            received.append(self.rfile.read(int(self.headers["Content-Length"])).decode())
            self.send_response(200)
            self.end_headers()

        def log_message(self, *args):
            pass
    server = http.server.HTTPServer(("127.0.0.1", 0), Handler)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    yield f"http://127.0.0.1:{server.server_port}/", received
    server.shutdown()


@pytest.fixture
def clip(tmp_path):
    path = tmp_path / "short.mp4"
    live.run_tool(["ffmpeg", "-v", "error", "-i", str(SAMPLE), "-t", "3", "-c:v", "libx264",
                   "-preset", "ultrafast", str(path)])
    return path


def test_file_is_recorded_logged_and_alerted(client, clip, tmp_path, monkeypatch, webhook):
    url, received = webhook
    monkeypatch.setattr(live_routes, "RECORDINGS_DIR", tmp_path / "rec")
    monkeypatch.setattr(live_routes, "MONITORS", {})
    monkeypatch.setattr(live_routes, "WEBHOOK", url)
    started = client.post("/api/live", json={"name": "Front Door", "source": str(clip)})
    assert started.json()["id"] == "front-door", started.text
    assert client.post("/api/live", json={"name": "front door", "source": str(clip)}).status_code == 400
    # Read the live view until the camera finishes, as a browser would.
    view = client.get("/api/live/front-door/video").content.split(b"--frame")
    assert len(view) > 5 and view[-1].split(b"\r\n\r\n", 1)[1].startswith(b"\xff\xd8")
    live_routes.MONITORS["front-door"].join(30)
    assert client.get("/api/live/front-door/video").status_code == 404
    camera = client.get("/api/live").json()["cameras"][0]
    assert camera["status"] == "stopped" and camera["analysed"] == 1 and not camera["error"]

    record = client.get("/api/live/front-door/log").json()["records"][0]
    assert [s["text"] for s in record["speech"]] == ["real words"]
    assert record["description"] == "A person walks past."
    # The vision model overrules the trained classifier, but not a sound.
    assert [a["category"] for a in record["alerts"]] == ["screaming"]
    assert client.get(f"/api/live/front-door/clips/{record['clip']}").headers["content-type"] == "video/mp4"
    assert "ALERT screaming" in client.get("/api/live/front-door/transcript.txt").text
    assert len(received) == 1 and received[0].startswith("SCREAMING at Front Door")
    assert not (tmp_path / "rec" / "front-door" / "incoming").exists()


def categories(record):
    return [alert["category"] for alert in record["alerts"]]


def test_without_ollama_other_detectors_still_work(clip):
    REPLIES["margin"] = RuntimeError("Ollama offline")
    record = live.analyse_chunk(clip, OPTS)
    assert record["errors"] == ["vision model: Ollama offline"]
    assert categories(record) == ["theft", "screaming"] and record["speech"]


def test_vision_model_raises_an_alert(clip):
    REPLIES.update(margin=6, details='{"description": "Two men fight.", "category": "fighting"}')
    record = live.analyse_chunk(clip, OPTS)
    assert categories(record) == ["fighting", "screaming"]
    assert record["alerts"][0]["reason"] == "Two men fight." and record["alerts"][0]["score"] > 0.99


def test_alert_survives_a_broken_description(clip):
    REPLIES.update(margin=6, details='{"descr')
    record = live.analyse_chunk(clip, OPTS)
    assert categories(record) == ["other", "screaming"] and record["errors"][0].startswith("description")


def test_sensitivity(clip):
    REPLIES["margin"] = (anomaly.SENSITIVITY["normal"] + anomaly.SENSITIVITY["low"]) / 2
    found = {level: len(live.analyse_chunk(clip, {**OPTS, "sensitivity": level})["alerts"])
             for level in ("high", "normal", "low")}
    assert found == {"high": 2, "normal": 2, "low": 1}


def test_transcript_is_kept_when_the_vision_model_is_too_slow(clip):
    record = live.analyse_chunk(clip, OPTS, skip_vision=True)
    assert record["video_unchecked"] and record["speech"] and not record["description"]


def test_old_ollama_without_probabilities(monkeypatch):
    for answer, positive in (("Yes", True), ("No", False)):
        monkeypatch.setattr(anomaly, "ask_ollama", lambda payload: {"response": answer})
        assert (anomaly.screen_clip("", "m") > 0) is positive
    monkeypatch.setattr(anomaly, "ask_ollama", lambda payload: {"response": ""})
    with pytest.raises(ValueError, match="did not answer"):
        anomaly.screen_clip("", "m")


def test_motion_sees_a_small_figure(tmp_path):
    def frame(name, box):
        image = Image.new("RGB", (640, 360), (90, 90, 90))
        if box:
            image.paste((200, 200, 200), box)
        image.save(tmp_path / name)
        return {"path": str(tmp_path / name)}
    empty, person = frame("a.jpg", None), frame("b.jpg", (300, 150, 330, 230))
    assert anomaly.has_motion([empty, person]) and not anomaly.has_motion([empty, empty])


def test_repeat_alerts_notify_once(tmp_path, monkeypatch):
    sent = []
    monkeypatch.setattr(live, "send_notification", lambda *a: sent.append(a))
    monitor = live.CameraMonitor("a", str(SAMPLE), tmp_path, OPTS, "http://x")
    alerts = [dict(THEFT, time="t") for _ in range(3)]
    for alert in alerts:
        monitor._notify(alert, {"errors": []})
    assert len(sent) == 1 and [a["repeat"] for a in alerts] == [False, True, True]


def test_slow_live_camera_drops_oldest_chunks(tmp_path):
    monitor = live.CameraMonitor("a", "rtsp://u:secret@h/s", tmp_path, OPTS)
    monitor.chunks.mkdir(parents=True)
    for i in range(live.MAX_BACKLOG + 2):
        (monitor.chunks / f"1_{i:06d}.mkv").write_bytes(b"")
    done = []
    monitor._process = lambda chunk, skip_vision: (done.append(chunk.name), monitor.stop(), monitor._recording_done.set())
    monitor._analyse()
    assert monitor.skipped == 2 and done == ["1_000002.mkv"]
    assert "secret" not in str(monitor.snapshot())


def test_mjpeg_camera_runs_at_real_speed(tmp_path, monkeypatch):
    """A 5 fps MJPEG camera must fill a 4-second clip in about 4 seconds, not 20."""
    picture = tmp_path / "p.jpg"
    Image.effect_noise((320, 180), 60).convert("RGB").save(picture)

    class Camera(http.server.BaseHTTPRequestHandler):
        def do_GET(self):
            self.send_response(200)
            self.send_header("Content-Type", "multipart/x-mixed-replace; boundary=frame")
            self.end_headers()
            try:
                while True:
                    self.wfile.write(b"--frame\r\nContent-Type: image/jpeg\r\n\r\n" + picture.read_bytes() + b"\r\n")
                    time.sleep(0.2)
            except OSError:
                pass

        def log_message(self, *args):
            pass
    server = http.server.ThreadingHTTPServer(("127.0.0.1", 0), Camera)
    server.daemon_threads = True
    threading.Thread(target=server.serve_forever, daemon=True).start()

    lengths = []
    monkeypatch.setattr(live, "analyse_chunk", lambda path, opts, skip=False: lengths.append(
        live.extract_metadata(str(path))["duration"]) or {"duration": 4, "alerts": [], "errors": []})
    monitor = live.CameraMonitor("m", f"http://127.0.0.1:{server.server_port}/", tmp_path, {**OPTS, "chunk_seconds": 4})
    monitor.start()
    deadline = time.time() + 20
    while not lengths and time.time() < deadline:
        time.sleep(0.2)
    monitor.stop()
    monitor.join(10)
    server.shutdown()
    assert lengths and lengths[0] == pytest.approx(4, abs=1)


def test_preview_splits_frames_across_reads():
    frames = [b"\xff\xd8one\xff\xd9", b"\xff\xd8two\xff\xd9"]
    data = b"".join(frames)
    pipe = type("Pipe", (), {"parts": [data[:4], data[4:8], data[8:], b""],
                             "read1": lambda self, size: self.parts.pop(0)})()
    preview = live.Preview()
    preview.read(pipe)
    assert list(preview._waiting) == frames


@pytest.mark.parametrize("source", ["file:///etc/passwd", "concat:a|b", "/etc/passwd", "missing.mp4", ""])
def test_unsafe_sources_are_rejected(client, source):
    assert client.post("/api/live", json={"name": "a", "source": source}).status_code == 400


def test_unknown_or_unsafe_paths(client, tmp_path, monkeypatch):
    monkeypatch.setattr(live_routes, "RECORDINGS_DIR", tmp_path)
    (tmp_path / "cam" / "clips").mkdir(parents=True)
    for url in ("nope/log", "..%2F/log", "cam/clips/..%5C2026-01-01.jsonl", "cam/clips/x.mp4"):
        assert client.get(f"/api/live/{url}").status_code == 404


@pytest.mark.parametrize("text,expected", [
    ("Somebody help me!", 1), ("Stop him, thief!", 1), ("Can you help me with this form", 1), ("nice weather", 0)])
def test_speech_alerts(text, expected):
    assert len(anomaly.speech_alerts([{"text": text}])) == expected


def test_training_learns_and_round_trips(tmp_path, monkeypatch):
    torch.manual_seed(1)
    direction = torch.nn.functional.normalize(torch.randn(64), dim=0)
    items = []
    for i in range(120):
        windows = torch.nn.functional.normalize(torch.randn(12, 64), dim=1)
        if i % 2:   # one suspicious window hidden among eleven normal ones
            windows[i % 12] = direction
        items.append({"name": f"{i}.mp4", "label": i % 2, "windows": windows})
    held_out = {f"{i}.mp4" for i in range(30)}
    train, validation, test = train_anomaly.split(items, 0, held_out)
    names = [{item["name"] for item in part} for part in (train, validation, test)]
    assert names[2] == held_out and not names[0] & names[1] and not names[0] & held_out

    weight, bias = train_anomaly.fit(train, validation, 2, 40, 0)
    normal = torch.cat(train_anomaly.window_scores(weight, bias, [v for v in validation if not v["label"]]))
    threshold = train_anomaly.pick_threshold(normal, 1)
    metrics = train_anomaly.evaluate(train_anomaly.window_scores(weight, bias, test),
                                     [v["label"] for v in test], ["normal", "theft"], threshold)
    assert metrics["video_auc"] > 0.95 and metrics["incidents_caught"] > 0.8

    path = tmp_path / "head.pt"
    torch.save({"weight": weight, "bias": bias, "classes": ["normal", "theft"], "threshold": threshold,
                "clip_model": anomaly.CLIP_MODEL}, path)
    monkeypatch.setattr(anomaly, "_head", None)
    scores = anomaly.head_scores(anomaly.load_head(path), direction.repeat(20, 1))
    assert scores["theft"] > threshold
