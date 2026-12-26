#!/usr/bin/env python3
"""Run the complete Eavesdropper multimodal pipeline on sample video clips."""

import argparse
import json
import os
import sys
import tempfile
import time
from pathlib import Path

from pipeline.frames import extract_metadata, extract_frames, extract_audio
from pipeline.asr import transcribe_audio
from pipeline.audio_events import detect_audio_events
from pipeline.visual import describe_frames, visual_check
from pipeline.fusion import merge_streams
from pipeline.subtitles import build_subtitles, fmt_time

VIDEO_EXTENSIONS = {".mp4", ".mov", ".mkv", ".avi", ".webm"}


def process_clip(clip_path: Path, opts: dict) -> dict:
    """Process a single video clip through the full Eavesdropper pipeline."""
    video_path = str(clip_path)
    print(f"\n--- Processing {clip_path.name} ---")

    metadata = extract_metadata(video_path)
    duration = metadata["duration"]
    has_audio = metadata["has_audio"]
    print(f"Metadata: {metadata['width']}x{metadata['height']}, {duration:.1f}s, audio={has_audio}")

    with tempfile.TemporaryDirectory(prefix="eavesdropper-sample-") as temp_dir:
        temp_path = Path(temp_dir)
        frames_dir = temp_path / "frames"
        audio_path = temp_path / "audio.wav"

        fps = float(opts.get("fps", 2.0))
        frames = extract_frames(video_path, frames_dir, fps=fps)
        print(f"Extracted {len(frames)} frames at {fps} fps")

        audio_segments = []
        if has_audio and not opts.get("skip_audio", False):
            extract_audio(video_path, audio_path)
            wm = opts.get("whisper_model", "base")
            print(f"Transcribing audio with Whisper '{wm}'...")
            audio_segments = transcribe_audio(audio_path, model_name=wm)
            print(f"Found {len(audio_segments)} speech segments")

        vision_results = []
        if not opts.get("skip_vision", False):
            vm = opts.get("vision_model", "qwen3-vl:4b")
            batch_size = int(opts.get("batch", 4))
            print(f"Generating visual captions with {vm} (batch={batch_size})...")
            try:
                vision_results = describe_frames(
                    frames, audio_segments, model_name=vm, batch_size=batch_size,
                    error_callback=lambda exc: print(f"Caption failed: {exc}"),
                )
                print(f"Generated {len(vision_results)} visual scene descriptions")
            except Exception as e:
                print(f"Visual captioning skipped or unavailable: {e}")

        merged = merge_streams(vision_results, audio_segments, frames, duration)
        print(f"Fused into {len(merged)} sequential segments")

        events = []
        if has_audio and not opts.get("skip_events", False):
            print("Detecting audio events with AST...")
            if not audio_path.exists():
                extract_audio(video_path, audio_path)
            try:
                raw_events = detect_audio_events(str(audio_path))
                print(f"Detected {len(raw_events)} raw audio events; performing CLIP visual check...")
                events = visual_check(raw_events, frames)
                print(f"Correlated {len(events)} events (audio-visual vs audio-only)")
            except Exception as e:
                print(f"Event detection skipped: {e}")

        srt, vtt, cues = build_subtitles(audio_segments)
        return {
            "clip": clip_path.name,
            "metadata": metadata,
            "segments": merged,
            "subtitles": {"cues": cues, "srt": srt, "vtt": vtt},
            "events": events,
        }


def main():
    """Parse CLI options and execute sample processing across video clips."""
    parser = argparse.ArgumentParser(description="Run Eavesdropper pipeline over sample clips.")
    parser.add_argument("folder", type=Path, nargs="?", default=Path("samples/clips"),
                        help="Folder containing sample clips (default: samples/clips)")
    parser.add_argument("--whisper-model", default="base", help="Whisper model size")
    parser.add_argument("--vision-model", default="qwen3-vl:4b", help="Ollama vision model")
    parser.add_argument("--fps", type=float, default=2.0, help="Frames per second")
    parser.add_argument("--batch", type=int, default=4, help="Frames per scene")
    parser.add_argument("--skip-vision", action="store_true", help="Skip vision model inference")
    parser.add_argument("--skip-audio", action="store_true", help="Skip Whisper ASR")
    parser.add_argument("--skip-events", action="store_true", help="Skip audio-visual events")
    args = parser.parse_args()

    clips = sorted(p for p in args.folder.iterdir() if p.suffix.lower() in VIDEO_EXTENSIONS) if args.folder.exists() else []
    if not clips:
        print(f"No video clips found in {args.folder}")
        sys.exit(1)

    print(f"Found {len(clips)} clip(s) in {args.folder}")
    opts = {
        "whisper_model": args.whisper_model,
        "vision_model": args.vision_model,
        "fps": args.fps,
        "batch": args.batch,
        "skip_vision": args.skip_vision,
        "skip_audio": args.skip_audio,
        "skip_events": args.skip_events,
    }

    results = []
    failed = []
    for clip in clips:
        try:
            results.append(process_clip(clip, opts))
        except Exception as e:
            print(f"Failed to process {clip.name}: {e}")
            failed.append(clip.name)

    results_dir = Path("samples")
    results_dir.mkdir(parents=True, exist_ok=True)
    out_json = results_dir / "results.json"
    with open(out_json, "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2)
    print(f"\nSaved results summary to {out_json}")
    if failed:
        print(f"{len(failed)} clip(s) failed: {', '.join(failed)}")
        sys.exit(1)


if __name__ == "__main__":
    main()

