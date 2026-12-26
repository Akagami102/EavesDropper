"""HTTP routes for live camera monitoring."""

import asyncio
import json
import os
import re
import threading
from datetime import datetime
from pathlib import Path

from fastapi import APIRouter
from fastapi.responses import FileResponse, JSONResponse, PlainTextResponse, StreamingResponse
from pydantic import BaseModel, Field
from whisper.tokenizer import LANGUAGES

from pipeline.live import CameraMonitor, format_transcript, read_log, slug

RECORDINGS_DIR = Path(__file__).resolve().parent / "recordings"
WEBHOOK = os.environ.get("ALERT_WEBHOOK", "")

router = APIRouter(prefix="/api/live")
MONITORS: dict[str, CameraMonitor] = {}
_lock = threading.Lock()


class CameraRequest(BaseModel):
    name: str
    source: str
    whisper_model: str = Field("base", pattern=r"^(tiny|base|small|medium)(\.en)?$|^turbo$")
    language: str = Field("", pattern=f"^({'|'.join(LANGUAGES)})?$")
    vision: str = Field("detect", pattern="^(off|detect|describe)$")
    vision_model: str = "qwen3-vl:4b-instruct"
    sensitivity: str = Field("normal", pattern="^(high|normal|low)$")
    chunk_seconds: int = Field(10, ge=4, le=60)


def not_found() -> JSONResponse:
    return JSONResponse({"error": "not found"}, status_code=404)


def camera_dir(camera_id: str) -> Path | None:
    """Return a camera's folder, or None for unknown or unsafe ids."""
    path = RECORDINGS_DIR / camera_id
    return path if re.fullmatch(r"[a-z0-9-]+", camera_id) and path.is_dir() else None


def is_active(monitor: CameraMonitor) -> bool:
    return monitor.status not in ("stopped", "error")


def stop_all():
    """Stop every camera when the server shuts down, so no ffmpeg process is left running."""
    for monitor in MONITORS.values():
        monitor.stop()
    for monitor in MONITORS.values():
        monitor.join(timeout=5)


@router.get("")
def list_cameras():
    """List running cameras and those with saved logs."""
    cameras = {cid: monitor.snapshot() for cid, monitor in list(MONITORS.items())}
    for path in RECORDINGS_DIR.glob("*/camera.json"):
        if path.parent.name not in cameras:
            name = json.loads(path.read_text(encoding="utf-8"))["name"]
            cameras[path.parent.name] = {"id": path.parent.name, "name": name, "status": "stopped"}
    return {"cameras": sorted(cameras.values(), key=lambda c: c["id"]), "webhook": bool(WEBHOOK)}


@router.post("")
def start_camera(request: CameraRequest):
    """Start monitoring a camera."""
    try:
        with _lock:
            running = MONITORS.get(slug(request.name))
            if running and is_active(running):
                raise ValueError("A camera with this name is already running.")
            opts = request.model_dump(include={"whisper_model", "language", "vision", "vision_model", "sensitivity", "chunk_seconds"})
            monitor = CameraMonitor(request.name, request.source, RECORDINGS_DIR, opts, WEBHOOK)
            monitor.start()
            MONITORS[monitor.id] = monitor
    except ValueError as exc:
        return JSONResponse({"error": str(exc)}, status_code=400)
    return monitor.snapshot()


@router.post("/{camera_id}/stop")
def stop_camera(camera_id: str):
    """Stop monitoring a camera. Its log and alert clips are kept."""
    monitor = MONITORS.get(camera_id)
    if not monitor:
        return not_found()
    monitor.stop()
    return {"stopping": camera_id}


@router.get("/{camera_id}/video")
async def camera_video(camera_id: str):
    """Stream the live picture as Motion JPEG, which an <img> element can show."""
    monitor = MONITORS.get(camera_id)
    if not monitor or not monitor.recording:
        return not_found()

    async def frames():
        shown = 0
        while monitor.recording:
            if monitor.preview.number != shown:
                shown = monitor.preview.number
                yield b"--frame\r\nContent-Type: image/jpeg\r\n\r\n" + monitor.preview.frame + b"\r\n"
            await asyncio.sleep(0.05)
    return StreamingResponse(frames(), media_type="multipart/x-mixed-replace; boundary=frame",
                             headers={"Cache-Control": "no-store"})


def day(date: str) -> str:
    """Return a valid date string, defaulting to today."""
    return date if re.fullmatch(r"\d{4}-\d{2}-\d{2}", date) else datetime.now().strftime("%Y-%m-%d")


@router.get("/{camera_id}/log")
def camera_log(camera_id: str, date: str = "", limit: int = 200):
    """Return a day's records, newest first."""
    path = camera_dir(camera_id)
    return {"records": read_log(path, day(date))[::-1][:max(1, limit)]} if path else not_found()


@router.get("/{camera_id}/transcript.txt")
def camera_transcript(camera_id: str, date: str = ""):
    """Download a day's transcript as text."""
    path, date = camera_dir(camera_id), day(date)
    if not path:
        return not_found()
    return PlainTextResponse(format_transcript(read_log(path, date)), headers={
        "Content-Disposition": f'attachment; filename="{camera_id}-{date}.txt"'})


@router.get("/{camera_id}/clips/{filename}")
def camera_clip(camera_id: str, filename: str):
    """Serve the saved video for an alert."""
    path = camera_dir(camera_id)
    if not path or not re.fullmatch(r"[\w-]+\.mp4", filename) or not (path / "clips" / filename).is_file():
        return not_found()
    return FileResponse(path / "clips" / filename, media_type="video/mp4")
