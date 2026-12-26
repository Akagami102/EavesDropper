"""Speech transcription using OpenAI Whisper."""

import threading
from pathlib import Path
import whisper

_model = None
_model_name = None
_lock = threading.Lock()   # Whisper models are not safe to share between threads


def get_whisper_model(model_name: str):
    """Load a Whisper model, reusing it while consecutive calls ask for the same size."""
    global _model, _model_name
    if _model_name != model_name:
        # Drop the old model first so two sizes are never held in memory at once.
        _model = _model_name = None
        _model = whisper.load_model(model_name)
        _model_name = model_name
    return _model


def transcribe_audio(audio_path: str | Path, model_name: str = "base", language: str | None = None) -> list[dict]:
    """Transcribe 16kHz mono audio into speech segments with per-word timestamps.

    The language is detected from the audio unless one is given.
    """
    with _lock:
        res = get_whisper_model(model_name).transcribe(str(audio_path), word_timestamps=True, language=language)
    audio_segments = []
    for seg in res.get("segments", []):
        audio_segments.append({
            "start": float(seg["start"]),
            "end": float(seg["end"]),
            "text": seg["text"].strip(),
            "no_speech_prob": float(seg.get("no_speech_prob", 0.0)),
            "confidence": float(seg.get("avg_logprob", 0.0)),
            "words": [
                {"word": w["word"], "start": float(w["start"]), "end": float(w["end"])}
                for w in seg.get("words", [])
            ],
        })
    return audio_segments
