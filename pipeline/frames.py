"""Video metadata inspection and ffmpeg frame/audio extraction utilities."""

import json
import os
import subprocess
from pathlib import Path


def run_tool(command: list[str]) -> subprocess.CompletedProcess:
    """Run ffmpeg/ffprobe and raise its own error text rather than a bare exit code."""
    try:
        return subprocess.run(
            command, capture_output=True, text=True, encoding="utf-8", errors="replace",
            stdin=subprocess.DEVNULL, check=True,
        )
    except FileNotFoundError as exc:
        raise RuntimeError(f"{command[0]} was not found. Install ffmpeg and add it to PATH.") from exc
    except subprocess.CalledProcessError as exc:
        detail = " ".join((exc.stderr or "").strip().splitlines()[-3:])
        raise RuntimeError(f"{command[0]} failed: {detail or f'exit code {exc.returncode}'}") from exc


def extract_metadata(video_path: str) -> dict:
    """Extract resolution, duration, and audio stream presence from video using ffprobe."""
    result = run_tool(
        ["ffprobe", "-v", "error", "-print_format", "json", "-show_format", "-show_streams", video_path]
    )
    probe = json.loads(result.stdout)
    vs = next((s for s in probe.get("streams", []) if s.get("codec_type") == "video"), None)
    as_ = next((s for s in probe.get("streams", []) if s.get("codec_type") == "audio"), None)
    if vs is None:
        raise ValueError("This file has no video stream.")
    duration = float(probe.get("format", {}).get("duration", 0))
    width, height = int(vs.get("width", 0)), int(vs.get("height", 0))
    has_audio = as_ is not None
    return {
        "path": video_path,
        "filename": os.path.basename(video_path),
        "duration": duration,
        "width": width,
        "height": height,
        "has_audio": has_audio,
    }


def extract_frames(video_path: str, frames_dir: Path, fps: float = 2.0) -> list[dict]:
    """Extract video frames as JPEG images at a given frame rate using ffmpeg."""
    frames_dir.mkdir(parents=True, exist_ok=True)
    # Cap the width at 1280 px, but never upscale smaller videos.
    run_tool(
        ["ffmpeg", "-v", "error", "-i", video_path, "-vf", f"fps={fps},scale='min(1280,iw)':-2",
         "-q:v", "2", "-y", str(frames_dir / "frame_%06d.jpg")]
    )
    frames = []
    for f in sorted(frames_dir.glob("frame_*.jpg")):
        idx = int(f.stem.split("_")[1]) - 1
        frames.append({"path": str(f), "timestamp": idx / fps, "index": idx})
    return frames


def extract_audio(video_path: str, audio_path: Path) -> Path:
    """Extract a 16kHz mono 16-bit PCM WAV audio track from the video using ffmpeg."""
    audio_path.parent.mkdir(parents=True, exist_ok=True)
    run_tool(
        ["ffmpeg", "-v", "error", "-i", video_path, "-vn", "-acodec", "pcm_s16le",
         "-ar", "16000", "-ac", "1", "-y", str(audio_path)]
    )
    return audio_path

