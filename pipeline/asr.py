"""Speech transcription using OpenAI Whisper."""

from pathlib import Path
import whisper

_model = None
_model_name = None


def get_whisper_model(model_name: str):
    """Load a Whisper model, reusing it while consecutive calls ask for the same size."""
    global _model, _model_name
    if _model_name != model_name:
        # Drop the old model first so two sizes are never held in memory at once.
        _model = _model_name = None
        _model = whisper.load_model(model_name)
        _model_name = model_name
    return _model


def transcribe_audio(audio_path: str | Path, model_name: str = "base") -> list[dict]:
    """Transcribe 16kHz mono audio into speech segments with per-word timestamps."""
    res = get_whisper_model(model_name).transcribe(str(audio_path), word_timestamps=True)
    audio_segments = []
    for seg in res.get("segments", []):
        audio_segments.append({
            "start": float(seg["start"]),
            "end": float(seg["end"]),
            "text": seg["text"].strip(),
            "words": [
                {"word": w["word"], "start": float(w["start"]), "end": float(w["end"])}
                for w in seg.get("words", [])
            ],
        })
    return audio_segments
