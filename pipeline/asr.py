"""Speech transcription using OpenAI Whisper."""

from pathlib import Path
import whisper


def transcribe_audio(audio_path: str | Path, model_name: str = "base") -> list[dict]:
    """Transcribe 16kHz mono audio into timestamped speech segments using Whisper."""
    model = whisper.load_model(model_name)
    res = model.transcribe(str(audio_path), word_timestamps=True)
    audio_segments = []
    for seg in res.get("segments", []):
        audio_segments.append({
            "start": float(seg["start"]),
            "end": float(seg["end"]),
            "text": seg["text"].strip(),
        })
    return audio_segments

