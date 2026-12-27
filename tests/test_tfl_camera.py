"""Tests for tfl_camera.py. TfL and the app are both faked, so nothing is downloaded."""

import io
import json
import sys
import urllib.error

import pytest
from conftest import SAMPLE

import tfl_camera

CAMERA = "00001.07450"
APP = "http://localhost:8400"


class Response(io.BytesIO):
    def __init__(self, body: bytes, headers: dict | None = None):
        super().__init__(body)
        self.headers = headers or {}


def http_error(code: int, body: bytes = b""):
    return urllib.error.HTTPError("http://fake", code, "error", {}, io.BytesIO(body))


class FakeWeb:
    """Answers for TfL and the app. `clips` lists what each check of the camera finds."""

    def __init__(self):
        self.clips = []                 # (etag, body) or an exception
        self.statuses = ["live", "stopped"]     # what the app reports while a clip plays
        self.warning = ""
        self.refusal = None
        self.app_running = True
        self.played, self.etags_sent = [], []

    def __call__(self, request, timeout):
        url = request.full_url
        if url.startswith(APP):
            return self.app(request)
        if url.startswith(tfl_camera.CLIPS):
            return self.clip(request)
        if url.endswith("/Type/JamCam"):
            return self.json([{"id": "JamCams_00001.08858", "commonName": "Oxford St/Orchard St"},
                              {"id": "JamCams_00001.07450", "commonName": "Piccadilly Circus"}])
        if url.endswith(f"/JamCams_{CAMERA}"):
            return self.json({"commonName": "Piccadilly Circus"})
        raise http_error(404)

    @staticmethod
    def json(data):
        return Response(json.dumps(data).encode())

    def clip(self, request):
        etag = request.get_header("If-none-match")
        self.etags_sent.append(etag)
        assert self.clips, "the script asked for more clips than expected"
        clip = self.clips.pop(0)
        if isinstance(clip, BaseException):
            raise clip
        if clip[0] == etag:
            raise http_error(304)
        return Response(clip[1], {"ETag": clip[0]})

    def app(self, request):
        if not self.app_running:
            raise urllib.error.URLError("connection refused")
        if request.data is None:
            status = self.pending.pop(0) if self.played else "stopped"
            return self.json({"cameras": [{"id": "other", "status": "live"},
                                          {"id": "piccadilly-circus", "status": status, "warning": self.warning}]})
        if self.refusal:
            raise http_error(400, self.refusal)
        camera = json.loads(request.data)
        with open(camera["source"], "rb") as clip:
            self.played.append({**camera, "body": clip.read()})
        self.pending = list(self.statuses)
        return self.json({"id": "piccadilly-circus"})


@pytest.fixture
def web(monkeypatch):
    fake = FakeWeb()
    fake.sleeps = []
    monkeypatch.setattr(tfl_camera.urllib.request, "urlopen", fake)
    monkeypatch.setattr(tfl_camera.time, "sleep", fake.sleeps.append)
    # Test clips are a few bytes, so their length comes from their text: b"10 first" is 10 seconds.
    monkeypatch.setattr(tfl_camera, "duration", lambda path: float(path.read_bytes().split()[0]))
    return fake


@pytest.fixture
def run(monkeypatch, capsys):
    def start(*args):
        monkeypatch.setattr(sys, "argv", ["tfl_camera.py", *args])
        tfl_camera.main()
        return capsys.readouterr().out
    return start


def test_plays_each_new_clip_once(web, run):
    web.clips = [("a", b"10 first"), ("a", b"10 first"), ("b", b"10 second")]
    out = run("--clips", "2")
    assert [clip["body"] for clip in web.played] == [b"10 first", b"10 second"]
    assert web.etags_sent == [None, "a", "a"]
    assert web.sleeps.count(tfl_camera.POLL_SECONDS) == 1       # only after the unchanged clip
    assert "Powered by TfL Open Data" in out


def test_sends_name_and_vision_to_the_app(web, run):
    web.clips = [("a", b"10 first")]
    run("--clips", "1", "--vision", "detect")
    assert web.played[0]["name"] == "Piccadilly Circus"
    assert web.played[0]["vision"] == "detect"


def test_waits_until_the_clip_is_analysed(web, run):
    web.clips = [("a", b"10 first")]
    web.statuses = ["connecting", "live", "finishing", "stopped"]
    run("--clips", "1")
    assert web.sleeps == [1, 1, 1]


def test_shows_warnings_from_the_app(web, run):
    web.clips = [("a", b"10 first")]
    web.warning = "vision model: not found"
    assert "analysed: vision model: not found" in run("--clips", "1")


def test_skips_the_placeholder_of_an_unavailable_camera(web, run):
    web.clips = [("a", b"1 placeholder"), ("b", b"10 real")]
    assert "camera unavailable" in run("--clips", "1")
    assert [clip["body"] for clip in web.played] == [b"10 real"]


@pytest.mark.parametrize("problem", [urllib.error.URLError("no internet"), TimeoutError("timed out"), http_error(503)])
def test_keeps_trying_when_tfl_cannot_be_reached(web, run, problem):
    web.clips = [problem, ("a", b"10 first")]
    assert "could not fetch the clip" in run("--clips", "1")
    assert len(web.played) == 1


def test_ctrl_c_stops_cleanly(web, run):
    web.clips = [KeyboardInterrupt()]
    assert "Stopped." in run()


def test_reports_when_the_app_refuses_the_clip(web, run):
    web.clips = [("a", b"10 first")]
    web.refusal = b'{"error": "A camera with this name is already running."}'
    with pytest.raises(SystemExit, match="already running"):
        run("--clips", "1")


def test_reports_when_the_app_is_not_running(web, run):
    web.app_running = False
    with pytest.raises(SystemExit, match="not running"):
        run()


@pytest.mark.parametrize("camera, message", [
    ("abc", "look like"), ("../00001.07450", "look like"), ("00001.99999", "no camera")])
def test_rejects_bad_camera_ids(web, run, camera, message):
    with pytest.raises(SystemExit, match=message):
        run("--camera", camera)


def test_find_lists_matching_cameras(web, run):
    web.app_running = False     # searching must work without the app
    assert run("--find", "OXFORD") == "00001.08858 Oxford St/Orchard St\n"


def test_duration_reads_real_files(tmp_path):
    assert tfl_camera.duration(SAMPLE) == pytest.approx(14.2, abs=0.2)
    broken = tmp_path / "broken.mp4"
    broken.write_bytes(b"not a video")
    assert tfl_camera.duration(broken) == 0
