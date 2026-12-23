# Changelog

All notable changes to Eavesdropper will be documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.1.0/).

## [Unreleased]

### Added
- Comprehensive open-source documentation in `README.md` covering architecture, verified API endpoints, CLI flags, configuration constants, testing/evaluation, security notes, and known limitations.
- Community and repository health files: `CONTRIBUTING.md`, `CODE_OF_CONDUCT.md`, `SECURITY.md`, `CHANGELOG.md`, `LICENSE` (MIT), GitHub issue templates, and pull request template.

## [0.1.0] - 2026-12-23

### Added
- Initial repository commit (`3ec7656`) for **Eavesdropper**.
- Modular local video analysis package (`pipeline/`):
  - `pipeline/frames.py`: `ffprobe` metadata reading and `ffmpeg` frame/audio extraction.
  - `pipeline/asr.py`: OpenAI Whisper speech transcription.
  - `pipeline/audio_events.py`: AST sliding-window sound event detection, label filtering, merging, and short-event pruning.
  - `pipeline/visual.py`: Ollama VLM scene captioning and CLIP distractor-based visual verification.
  - `pipeline/fusion.py`: Chronological multimodal stream alignment.
  - `pipeline/subtitles.py`: Character-proportional `.srt` and `.vtt` subtitle generation.
- FastAPI web server and embedded multi-lane timeline UI (`app.py`) with async background jobs, REST endpoints, video range streaming, and subtitle/JSON downloads.
- Headless CLI batch runner (`run_samples.py`) and WER / Temporal IoU evaluation harness (`evaluate.py`).
- Bundled sample clip (`samples/clips/sample.mp4`), reference transcript (`sample.txt`), and event annotations (`ground_truth.json`).
