"""Eavesdropper multimodal video processing pipeline."""

from pipeline.frames import extract_metadata, extract_frames, extract_audio
from pipeline.asr import transcribe_audio
from pipeline.audio_events import detect_audio_events
from pipeline.visual import describe_frames, visual_check
from pipeline.fusion import merge_streams, correlate_audio_visual
from pipeline.subtitles import build_subtitles, fmt_time, fmt_subtitle_time

__all__ = [
    "extract_metadata",
    "extract_frames",
    "extract_audio",
    "transcribe_audio",
    "detect_audio_events",
    "describe_frames",
    "visual_check",
    "merge_streams",
    "correlate_audio_visual",
    "build_subtitles",
    "fmt_time",
    "fmt_subtitle_time",
]

