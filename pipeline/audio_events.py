"""Audio event detection using the Audio Spectrogram Transformer (AST)."""

import array
import wave
import torch
from transformers import pipeline

AUDIO_MODEL = "MIT/ast-finetuned-audioset-10-10-0.4593"

# ─── Filtering constants ────────────────────────────────────────────────────
MIN_SCORE = 0.3           # ignore per-window labels scoring below this
MIN_EVENT_SEC = 1.0       # drop merged events shorter than this (seconds)
IGNORE_LABELS = {         # generic / noisy labels to always discard
    "Vehicle", "Silence", "Noise", "Inside, small room",
}

_audio_classifier = None


def get_audio_classifier():
    """Lazily load and return the AST audio-classification pipeline."""
    global _audio_classifier
    if _audio_classifier is None:
        _audio_classifier = pipeline("audio-classification", model=AUDIO_MODEL)
    return _audio_classifier


def window_starts(total: int, window: int, hop: int) -> list[int]:
    """Return window start offsets that cover every sample, including the tail."""
    if total <= 0:
        return []
    if total <= window:
        return [0]
    starts = list(range(0, total - window + 1, hop))
    if starts[-1] + window < total:
        # Anchor one last full-length window to the end instead of dropping the tail.
        starts.append(total - window)
    return starts


def _finish_event(event: dict) -> dict:
    """Convert an in-progress event into its public form with an averaged score."""
    score = round(sum(event["_scores"]) / len(event["_scores"]), 3)
    return {
        "label": event["label"],
        "start": event["start"],
        "end": event["end"],
        "score": score,
        "audio_score": score,
    }


def detect_audio_events(audio_path: str) -> list[dict]:
    """Classify 2-second overlapping audio windows with AST and merge consecutive occurrences."""
    with wave.open(str(audio_path), "rb") as wav:
        sample_rate = wav.getframerate()
        channels = wav.getnchannels()
        sample_width = wav.getsampwidth()
        frame_count = wav.getnframes()
        raw = wav.readframes(frame_count)

    if sample_width != 2:
        raise ValueError("Event detection expects 16-bit PCM WAV audio.")

    samples = array.array("h")
    samples.frombytes(raw)
    if channels > 1:
        samples = array.array(
            "h",
            (round(sum(samples[i:i + channels]) / channels)
             for i in range(0, len(samples), channels)),
        )

    audio = torch.tensor(samples, dtype=torch.float32).div_(32768)
    target_rate = 16000
    if sample_rate != target_rate and audio.numel():
        new_length = round(audio.numel() * target_rate / sample_rate)
        audio = torch.nn.functional.interpolate(
            audio.view(1, 1, -1), size=new_length, mode="linear", align_corners=False
        ).view(-1)
        sample_rate = target_rate

    classifier = get_audio_classifier()
    window_samples = sample_rate * 2
    hop_samples = sample_rate

    active_events: dict[str, dict] = {}
    completed_events: list[dict] = []

    for start_sample in window_starts(audio.numel(), window_samples, hop_samples):
        end_sample = min(start_sample + window_samples, audio.numel())
        start_sec = start_sample / sample_rate
        end_sec = end_sample / sample_rate

        results = classifier({
            "raw": audio[start_sample:end_sample].numpy(),
            "sampling_rate": sample_rate,
        })

        detected: dict[str, float] = {}
        for item in results[:3]:
            score = float(item.get("score", 0.0))
            label = item.get("label", "")
            if score >= MIN_SCORE and label and label not in IGNORE_LABELS:
                detected[label] = score

        # Labels missing from this window have ended.
        for label in [name for name in active_events if name not in detected]:
            completed_events.append(_finish_event(active_events.pop(label)))

        for label, score in detected.items():
            event = active_events.setdefault(
                label, {"label": label, "start": start_sec, "end": end_sec, "_scores": []}
            )
            event["end"] = end_sec
            event["_scores"].append(score)

    completed_events.extend(_finish_event(event) for event in active_events.values())
    completed_events.sort(key=lambda x: (x["start"], x["end"], x["label"]))
    # Drop events shorter than MIN_EVENT_SEC (removes near-zero-length blips)
    return [e for e in completed_events if (e["end"] - e["start"]) >= MIN_EVENT_SEC]
