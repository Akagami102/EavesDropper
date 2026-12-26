"""Continuous monitoring of a camera stream.

ffmpeg records the stream into short chunks. Each finished chunk goes through the
same frame, speech and sound stages as an uploaded video, is scored for suspicious
activity, and is appended to a daily JSON-lines log.
"""

import json
import re
import shutil
import subprocess
import tempfile
import threading
import time
import urllib.request
import uuid
from collections import deque
from datetime import datetime
from pathlib import Path

from pipeline import anomaly
from pipeline.asr import transcribe_audio
from pipeline.audio_events import detect_audio_events
from pipeline.frames import extract_audio, extract_frames, extract_metadata, run_tool

STREAM_SCHEMES = ("rtsp://", "rtsps://", "http://", "https://")
VIDEO_EXTENSIONS = {".mp4", ".mov", ".mkv", ".avi", ".webm"}
VISION_BACKLOG = 1         # skip the slow vision check while more chunks than this are waiting
MAX_BACKLOG = 30           # drop the oldest chunks once analysis falls this far behind
STALL_SECONDS = 30         # reconnect when a stream delivers nothing for this long
NOTIFY_COOLDOWN = 60       # seconds between notifications for the same category
FPS = 2.0
PREVIEW_FPS = 10           # frame rate of the picture shown on the page
MIN_CONFIDENCE = -0.8      # Whisper scores clear speech around -0.3 and guesses below -0.8


def check_source(source: str) -> str:
    """Accept network streams and local video files; reject other ffmpeg protocols."""
    source = source.strip()
    if source.lower().startswith(STREAM_SCHEMES):
        return source
    path = Path(source)
    if path.suffix.lower() in VIDEO_EXTENSIONS and path.is_file():
        return str(path.resolve())
    raise ValueError("Source must be an rtsp:// or http(s):// stream, or an existing video file.")


def is_mjpeg(url: str) -> bool:
    """Tell whether a web stream is Motion JPEG, which carries no timing of its own."""
    try:
        result = subprocess.run(
            ["ffprobe", "-v", "error", "-select_streams", "v:0", "-show_entries", "stream=codec_name",
             "-of", "csv=p=0", url], capture_output=True, text=True, stdin=subprocess.DEVNULL, timeout=20)
    except subprocess.TimeoutExpired:
        return False
    return result.stdout.strip().startswith("mjpeg")


def hide_password(text: str) -> str:
    """Remove credentials from any URL inside the text."""
    return re.sub(r"(\w+://)[^/\s]*@", r"\1***@", text)


def slug(name: str) -> str:
    """Turn a camera name into a safe folder name."""
    value = re.sub(r"[^a-z0-9]+", "-", name.lower()).strip("-")[:40]
    if not value:
        raise ValueError("Camera name needs at least one letter or digit.")
    return value


def send_notification(url: str, camera: str, alert: dict):
    """Post an alert to a webhook: Discord's JSON format, otherwise plain text (ntfy.sh and similar)."""
    text = f"{alert['category'].upper()} at {camera}, {alert['time']}. {alert['reason']}"
    if "discord.com/api/webhooks" in url:
        body, kind = json.dumps({"content": text}).encode(), "application/json"
    else:
        body, kind = text.encode(), "text/plain; charset=utf-8"
    request = urllib.request.Request(url, data=body, headers={"Content-Type": kind, "User-Agent": "Eavesdropper"})
    urllib.request.urlopen(request, timeout=10).close()


def analyse_chunk(path: Path, opts: dict, skip_vision: bool = False) -> dict:
    """Transcribe, describe and score one recorded chunk. Failed stages are listed, not fatal."""
    info = extract_metadata(str(path))
    record = {"duration": round(info["duration"], 1), "speech": [], "sounds": [], "description": "",
              "alerts": [], "errors": []}

    def stage(name, run, default):
        try:
            return run()
        except Exception as exc:
            record["errors"].append(f"{name}: {exc}")
            return default

    with tempfile.TemporaryDirectory(prefix="eavesdropper-live-") as temp:
        frames = extract_frames(str(path), Path(temp) / "frames", fps=FPS)
        if info["has_audio"]:
            audio = extract_audio(str(path), Path(temp) / "audio.wav")
            record["sounds"] = stage("sounds", lambda: detect_audio_events(str(audio)), [])
            segments = stage("speech", lambda: transcribe_audio(audio, opts["whisper_model"], opts["language"] or None), [])
            # Whisper invents phrases on quiet audio, which is most of what a camera hears.
            record["speech"] = [{key: s[key] for key in ("start", "end", "text")}
                                for s in segments
                                if s["text"] and s["no_speech_prob"] < 0.6 and s["confidence"] > MIN_CONFIDENCE]
            record["alerts"] = anomaly.sound_alerts(record["sounds"]) + anomaly.speech_alerts(record["speech"])

        record["motion"] = anomaly.has_motion(frames)
        margin = None
        if opts["vision"] != "off" and record["motion"]:
            if skip_vision:
                record["video_unchecked"] = True
            else:
                margin = stage("vision model", lambda: _review(frames, record, opts), None)
        if margin is None:      # the vision model's answer wins over the simpler classifier
            alert = stage("trained classifier", lambda: anomaly.trained_alert(frames), None)
            if alert:
                record["alerts"].insert(0, alert)
    return record


def _review(frames: list[dict], record: dict, opts: dict) -> float:
    """Run the vision model on a clip, adding a description and any alert to the record."""
    model, grid = opts["vision_model"], anomaly.frame_grid(frames)
    margin = anomaly.screen_clip(grid, model)
    suspicious = margin >= anomaly.SENSITIVITY[opts["sensitivity"]]
    details = {}
    if suspicious or record["alerts"] or opts["vision"] == "describe":
        try:
            details = anomaly.describe_clip(grid, model, suspicious)
        except Exception as exc:    # never lose an alert because its description failed
            record["errors"].append(f"description: {exc}")
        record["description"] = details.get("description", "")
    if suspicious:
        record["alerts"].insert(0, anomaly.video_alert(margin, details))
    return margin


class Preview:
    """Holds the current picture of a camera for the web page.

    Web streams arrive in bursts of several seconds. Frames are therefore queued as
    ffmpeg delivers them and shown at a steady rate.
    """

    def __init__(self):
        self.frame, self.number = b"", 0
        self._waiting: deque[bytes] = deque(maxlen=PREVIEW_FPS * 20)

    def read(self, pipe):
        """Split ffmpeg's MJPEG output into frames until it ends."""
        buffer = b""
        while data := pipe.read1(65536):
            buffer += data
            *frames, buffer = buffer.split(b"\xff\xd9")     # the JPEG end marker
            self._waiting.extend(frame + b"\xff\xd9" for frame in frames)

    def play(self, stop: threading.Event):
        """Show queued frames at normal speed, a little faster when far behind."""
        while not stop.is_set():
            if self._waiting:
                self.frame = self._waiting.popleft()
                self.number += 1
            behind = len(self._waiting) > PREVIEW_FPS * 12
            stop.wait((0.8 if behind else 1) / PREVIEW_FPS)


class CameraMonitor:
    """Records and analyses one camera until stopped."""

    def __init__(self, name: str, source: str, root: Path, opts: dict, webhook: str = ""):
        self.id, self.name = slug(name), name.strip()
        self.source = check_source(source)
        self.is_file = not self.source.lower().startswith(STREAM_SCHEMES)
        self.dir = root / self.id
        self.opts, self.webhook = opts, webhook
        self.status, self.error = "connecting", ""
        self.warning = ""       # what is not working in the latest chunk
        self.analysed = self.skipped = self.unchecked = 0
        self.preview = Preview()
        self._stop = threading.Event()
        self._recording_done = threading.Event()
        self._session = ""      # chunk prefix ffmpeg is writing right now
        self._last_notified: dict[str, float] = {}
        self._threads: list[threading.Thread] = []

    @property
    def recording(self) -> bool:
        """Whether the camera is still being recorded, as opposed to only analysed."""
        return not self._stop.is_set() and not self._recording_done.is_set()

    @property
    def chunks(self) -> Path:
        return self.dir / "incoming"

    def start(self):
        """Begin recording and analysing in the background."""
        shutil.rmtree(self.chunks, ignore_errors=True)   # unfinished chunks from an earlier run
        self.chunks.mkdir(parents=True)
        (self.dir / "clips").mkdir(exist_ok=True)
        (self.dir / "camera.json").write_text(json.dumps({"name": self.name}), encoding="utf-8")
        self._threads = [threading.Thread(target=target, daemon=True) for target in (self._record, self._analyse)]
        threading.Thread(target=self.preview.play, args=(self._recording_done,), daemon=True).start()
        for thread in self._threads:
            thread.start()

    def stop(self):
        """Stop recording. The chunk being analysed is finished; later ones are discarded."""
        if self.recording:
            self.status = "stopping"
        self._stop.set()

    def join(self, timeout: float | None = None):
        """Wait for the background threads."""
        for thread in self._threads:
            thread.join(timeout)

    def snapshot(self) -> dict:
        """Return state for the UI, without credentials."""
        return {"id": self.id, "name": self.name, "source": hide_password(self.source), "status": self.status,
                "error": self.error, "warning": self.warning, "unchecked": self.unchecked, "analysed": self.analysed, "skipped": self.skipped,
                "backlog": len(self._finished_chunks())}

    # ── Recording ──

    def _command(self, session: str) -> list[str]:
        if self.is_file:
            source = ["-re", "-i", self.source]     # play files at normal speed, like a camera
        elif self.source.lower().startswith("rtsp"):
            source = ["-rtsp_transport", "tcp", "-i", self.source]
        elif is_mjpeg(self.source):
            # Without this ffmpeg assumes 25 fps, so slower cameras would play too fast.
            source = ["-use_wallclock_as_timestamps", "1", "-i", self.source]
        else:
            source = ["-i", self.source]
        return ["ffmpeg", "-nostdin", "-v", "error", *source, "-map", "0:v:0", "-map", "0:a:0?",
                "-c:v", "copy", "-c:a", "pcm_s16le", "-f", "segment", "-reset_timestamps", "1",
                "-segment_time", str(self.opts["chunk_seconds"]), str(self.chunks / f"{session}_%06d.mkv"),
                # Second output: small pictures for the live view.
                "-map", "0:v:0", "-vf", f"fps={PREVIEW_FPS},scale='min(960,iw)':-2", "-c:v", "mjpeg", "-q:v", "5",
                "-pix_fmt", "yuvj420p", "-f", "image2pipe", "pipe:1"]

    def _record(self):
        delay = 2
        try:
            while not self._stop.is_set():
                self._session = session = str(time.time_ns())
                with tempfile.TemporaryFile() as errors:
                    process = subprocess.Popen(self._command(session), stdin=subprocess.DEVNULL,
                                               stdout=subprocess.PIPE, stderr=errors)
                    reader = threading.Thread(target=self.preview.read, args=(process.stdout,), daemon=True)
                    reader.start()
                    try:
                        received, stalled = self._watch(process, session)
                    finally:
                        if process.poll() is None:
                            process.kill()
                        process.wait()
                        reader.join(5)
                        process.stdout.close()
                        self._session = ""
                    errors.seek(0)
                    lines = errors.read().decode("utf-8", "replace").strip().splitlines()
                if self._stop.is_set():
                    break
                message = "The stream stopped sending video." if stalled else (lines[-1] if lines else "")
                if self.is_file:
                    self.error = hide_password(message) if process.returncode else ""
                    break
                self.status = "reconnecting"
                self.error = hide_password(message or "The stream ended.")
                delay = 2 if received else min(delay * 2, 60)
                self._stop.wait(delay)
        except Exception as exc:
            self.error = hide_password(str(exc))
        finally:
            self.status = "stopping" if self._stop.is_set() else "finishing"
            self._recording_done.set()

    def _watch(self, process, session: str) -> tuple[bool, bool]:
        """Follow ffmpeg until it exits, stalls or is stopped. Returns (received, stalled)."""
        last_size, last_change = -1, time.monotonic()
        while process.poll() is None and not self._stop.wait(0.5):
            newest = max(self.chunks.glob(f"{session}_*.mkv"), default=None)
            try:
                size = (newest.name, newest.stat().st_size) if newest else -1
            except FileNotFoundError:   # analysed and removed since the listing
                continue
            if size != last_size:
                last_size, last_change = size, time.monotonic()
                self.error = ""
                if not self._stop.is_set():
                    self.status = "live"
            elif time.monotonic() - last_change > STALL_SECONDS:
                return last_size != -1, True
        return last_size != -1, False

    # ── Analysis ──

    def _finished_chunks(self) -> list[Path]:
        session = self._session     # read before listing, so a new session cannot be missed
        chunks = sorted(self.chunks.glob("*.mkv"))
        if session and chunks and chunks[-1].name.startswith(session):
            chunks.pop()            # still being written
        return chunks

    def _analyse(self):
        while not self._stop.is_set():
            done = self._recording_done.is_set()
            chunks = self._finished_chunks()
            if not chunks:
                if done:
                    break
                self._stop.wait(0.5)
                continue
            # A file can wait for analysis; a live camera cannot, so old chunks are dropped.
            if not self.is_file:
                for chunk in chunks[:-MAX_BACKLOG]:
                    self.skipped += 1
                    self._log({"time": self._time(chunk.stat().st_mtime), "skipped": True})
                    chunk.unlink()
                chunks = chunks[-MAX_BACKLOG:]
            # A slow vision model must not cost the transcript, so skip it while behind.
            self._process(chunks[0], skip_vision=not self.is_file and len(chunks) > VISION_BACKLOG + 1)
        self._recording_done.wait()
        shutil.rmtree(self.chunks, ignore_errors=True)
        self.status = "error" if self.error and not self._stop.is_set() else "stopped"

    def _process(self, chunk: Path, skip_vision: bool = False):
        ended = chunk.stat().st_mtime
        try:
            record = analyse_chunk(chunk, self.opts, skip_vision)
        except Exception as exc:
            record = {"duration": 0, "speech": [], "sounds": [], "description": "", "alerts": [], "errors": [str(exc)]}
        record["time"] = self._time(ended - record["duration"])
        if record["alerts"]:
            record["clip"] = self._save_clip(chunk, record)
        for alert in record["alerts"]:
            alert.update(id=uuid.uuid4().hex[:12], time=record["time"], clip=record.get("clip", ""))
            self._notify(alert, record)
        chunk.unlink(missing_ok=True)
        self._log(record)
        self.warning = "; ".join(record["errors"])
        self.unchecked += bool(record.get("video_unchecked"))
        self.analysed += 1

    @staticmethod
    def _time(timestamp: float) -> str:
        return datetime.fromtimestamp(timestamp).strftime("%Y-%m-%d %H:%M:%S")

    def _save_clip(self, chunk: Path, record: dict) -> str:
        name = f"{record['time'].replace(':', '').replace(' ', '_')}_{uuid.uuid4().hex[:4]}.mp4"
        try:
            # Re-encode, because browsers cannot play every camera's codec.
            run_tool(["ffmpeg", "-v", "error", "-i", str(chunk), "-c:v", "libx264", "-preset", "veryfast",
                      "-pix_fmt", "yuv420p", "-vf", "scale=trunc(iw/2)*2:trunc(ih/2)*2", "-c:a", "aac",
                      "-movflags", "+faststart", "-y", str(self.dir / "clips" / name)])
            return name
        except RuntimeError as exc:
            record["errors"].append(f"clip: {exc}")
            return ""

    def _notify(self, alert: dict, record: dict):
        now = time.monotonic()
        last = self._last_notified.get(alert["category"])
        alert["repeat"] = last is not None and now - last < NOTIFY_COOLDOWN
        if alert["repeat"]:
            return
        self._last_notified[alert["category"]] = now
        if self.webhook:
            try:
                send_notification(self.webhook, self.name, alert)
            except Exception as exc:
                record["errors"].append(f"notification: {exc}")

    def _log(self, record: dict):
        with open(self.dir / f"{record['time'][:10]}.jsonl", "a", encoding="utf-8") as log:
            log.write(json.dumps(record, ensure_ascii=False) + "\n")


def read_log(camera_dir: Path, date: str) -> list[dict]:
    """Return one day's records, oldest first."""
    path = camera_dir / f"{date}.jsonl"
    if not path.is_file():
        return []
    records = []
    for line in path.read_text(encoding="utf-8").splitlines():
        try:
            records.append(json.loads(line))
        except ValueError:
            continue    # a line cut short by a crash or still being written
    return records


def format_transcript(records: list[dict]) -> str:
    """Render records as a readable text log."""
    lines = []
    for record in records:
        lines.append(f"[{record['time']}]")
        if record.get("skipped"):
            lines.append("  (not analysed: the computer could not keep up)")
        if record.get("video_unchecked"):
            lines.append("  (picture not checked: the vision model could not keep up)")
        if record.get("description"):
            lines.append(f"  Scene: {record['description']}")
        lines.extend(f"  Speech +{s['start']:.1f}s: {s['text']}" for s in record.get("speech", []))
        if record.get("sounds"):
            lines.append("  Sounds: " + ", ".join(f"{s['label']} ({s['score']:.2f})" for s in record["sounds"]))
        lines.extend(f"  ALERT {a['category']}: {a['reason']}" for a in record.get("alerts", []))
        lines.extend(f"  Error in {error}" for error in record.get("errors", []))
    return "\n".join(lines) + ("\n" if lines else "")
