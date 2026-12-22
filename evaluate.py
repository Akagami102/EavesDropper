#!/usr/bin/env python3
"""
Evaluate Whisper transcripts (WER) and audio event timing (Temporal IoU) for a dataset of clips.

Viva Concepts Covered:
1. Word Error Rate (WER):
   - Standard ASR (Automatic Speech Recognition) metric computed via jiwer:
     WER = (Substitutions + Deletions + Insertions) / N_reference_words
   - Compares Whisper model sizes (tiny, base, small) to quantify the accuracy vs. latency tradeoff.
2. Temporal Intersection-over-Union (t-IoU):
   - For an event interval [s1, e1] and ground truth [s2, e2]:
     Intersection = max(0, min(e1, e2) - max(s1, s2))
     Union = max(e1, e2) - min(s1, s2)
     t-IoU = Intersection / Union
3. Evaluation Criterion:
   - An event detection is considered a True Positive (Hit) if:
     predicted_label == ground_truth_label AND t-IoU >= 0.5
   - Precision = True_Positives / Total_Predicted
   - Recall = True_Positives / Total_Ground_Truth
"""

import argparse
import json
import subprocess
import tempfile
import time
from pathlib import Path

import whisper
from jiwer import wer

from pipeline.audio_events import detect_audio_events


VIDEO_EXTENSIONS = {".mp4", ".mov", ".mkv", ".avi", ".webm"}


def events_for_clip(annotations, clip: Path, clip_count: int) -> list[dict]:
    """Accept either filename-keyed annotations or one shared events list."""
    if isinstance(annotations, dict):
        for key in (clip.name, clip.stem):
            if key in annotations:
                value = annotations[key]
                return value.get("events", []) if isinstance(value, dict) else value
        if isinstance(annotations.get("events"), list):
            values = annotations["events"]
            clip_events = [event for event in values
                           if (event.get("video") or event.get("filename") or event.get("clip"))]
            if clip_events:
                selected = [
                    event for event in clip_events
                    if Path(event.get("video") or event.get("filename") or event.get("clip")).name
                    in (clip.name, clip.stem)
                ]
                return [nested for item in selected for nested in item.get("events", [item])]
            return values if clip_count == 1 else []
        if isinstance(annotations.get("clips"), list):
            for item in annotations["clips"]:
                filename = item.get("video") or item.get("filename") or item.get("clip")
                if filename and Path(filename).name in (clip.name, clip.stem):
                    return item.get("events", [])
    if isinstance(annotations, list):
        grouped = {}
        ungrouped = []
        for item in annotations:
            filename = item.get("video") or item.get("filename") or item.get("clip")
            if filename:
                grouped.setdefault(Path(filename).name, []).extend(item.get("events", [item]))
            else:
                ungrouped.append(item)
        if clip.name in grouped or clip.stem in grouped:
            return grouped.get(clip.name, grouped.get(clip.stem, []))
        if ungrouped and clip_count == 1:
            return ungrouped
    return []


def temporal_metrics(predicted: list[dict], expected: list[dict]) -> tuple[int, list[float]]:
    """Greedily match same-label events whose temporal IoU is at least 0.5."""
    pairs = []
    for pred_index, pred in enumerate(predicted):
        for truth_index, truth in enumerate(expected):
            if pred.get("label", "").lower() != truth.get("label", "").lower():
                continue
            intersection = max(0.0, min(pred["end"], truth["end"]) - max(pred["start"], truth["start"]))
            union = max(pred["end"], truth["end"]) - min(pred["start"], truth["start"])
            iou = intersection / union if union > 0 else 0.0
            if iou >= 0.5:
                pairs.append((iou, pred_index, truth_index))

    matched_predictions, matched_truth = set(), set()
    matched_ious = []
    for iou, pred_index, truth_index in sorted(pairs, reverse=True):
        if pred_index in matched_predictions or truth_index in matched_truth:
            continue
        matched_predictions.add(pred_index)
        matched_truth.add(truth_index)
        matched_ious.append(iou)
    return len(matched_ious), matched_ious


def main():
    parser = argparse.ArgumentParser(description="Evaluate Whisper WER and event timing.")
    parser.add_argument("folder", type=Path, help="Folder containing video clips and matching .txt references")
    args = parser.parse_args()
    folder = args.folder
    clips = sorted(path for path in folder.iterdir() if path.suffix.lower() in VIDEO_EXTENSIONS)
    truth_path = folder / "ground_truth.json"
    if not clips:
        parser.error(f"No video clips found in {folder}")
    if not truth_path.exists():
        parser.error(f"Missing {truth_path}")

    references = {}
    for clip in clips:
        reference_path = clip.with_suffix(".txt")
        if not reference_path.exists():
            parser.error(f"Missing transcript reference: {reference_path}")
        references[clip] = reference_path.read_text(encoding="utf-8").strip()
    annotations = json.loads(truth_path.read_text(encoding="utf-8"))

    whisper_rows = []
    for model_name in ("tiny", "base", "small"):
        started = time.perf_counter()
        model = whisper.load_model(model_name)
        reference_text, hypothesis_text = [], []
        for clip in clips:
            result = model.transcribe(str(clip))
            reference_text.append(references[clip])
            hypothesis_text.append(result.get("text", "").strip())
        score = wer(reference_text, hypothesis_text)
        whisper_rows.append((model_name, score, time.perf_counter() - started))

    predicted_count = expected_count = true_positives = 0
    matched_ious = []
    event_started = time.perf_counter()
    with tempfile.TemporaryDirectory(prefix="video-caption-eval-") as temp_dir:
        for index, clip in enumerate(clips):
            audio_path = Path(temp_dir) / f"{index}.wav"
            subprocess.run(
                ["ffmpeg", "-v", "error", "-i", str(clip), "-vn", "-acodec", "pcm_s16le",
                 "-ar", "16000", "-ac", "1", "-y", str(audio_path)],
                capture_output=True, check=True,
            )
            predicted = detect_audio_events(str(audio_path))
            expected = events_for_clip(annotations, clip, len(clips))
            hits, ious = temporal_metrics(predicted, expected)
            predicted_count += len(predicted)
            expected_count += len(expected)
            true_positives += hits
            matched_ious.extend(ious)
    event_runtime = time.perf_counter() - event_started
    precision = true_positives / predicted_count if predicted_count else 0.0
    recall = true_positives / expected_count if expected_count else 0.0
    mean_iou = sum(matched_ious) / len(matched_ious) if matched_ious else 0.0

    print("| Evaluation | WER | Runtime (s) | Mean IoU | Precision | Recall |")
    print("|---|---:|---:|---:|---:|---:|")
    for model_name, score, runtime in whisper_rows:
        print(f"| Whisper {model_name} | {score:.3f} | {runtime:.1f} | — | — | — |")
    print(
        f"| Audio events | — | {event_runtime:.1f} | {mean_iou:.3f} "
        f"| {precision:.3f} | {recall:.3f} |"
    )


if __name__ == "__main__":
    main()
