# Changelog

All notable changes to Eavesdropper will be documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.1.0/).

## [Unreleased]

### Added
- Live camera monitoring at `/live`: live picture, daily transcripts, suspicious-activity alerts with saved clips, and browser or webhook notifications.
- `tfl_camera.py`, which plays public London street cameras (TfL Open Data) on the live page.
- `train_anomaly.py`, which trains an optional classifier on footage from your own cameras.
- Finished jobs survive a restart and can be deleted from the job list.
- Upload size limit (`--max-upload-mb`) and validation of file type, `fps`, `batch` and Whisper model.
- `pytest` suite.
- Comprehensive open-source documentation in `README.md` covering architecture, verified API endpoints, CLI flags, configuration constants, testing/evaluation, security notes, and known limitations.
- Community and repository health files: `CONTRIBUTING.md`, `CODE_OF_CONDUCT.md`, `SECURITY.md`, `CHANGELOG.md`, `LICENSE` (MIT), GitHub issue templates, and pull request template.

### Changed
- The server binds to `127.0.0.1` by default. Use `--host 0.0.0.0` for access from other devices.
- Uploaded videos are processed one at a time.
- Subtitle cues are timed from Whisper's word timestamps.
- Fonts are bundled, so the web UI makes no external requests.

### Fixed
- A missing or failing Ollama no longer discards the transcript and sound events.
- The page for a failed job shows the error instead of refreshing forever.
- `/frame/{job_id}/{filename}` could serve files outside the frames folder.
- Video `Range` requests with suffix or out-of-bounds ranges failed or returned wrong lengths.
- Speech between two scenes was missing from both, and speech near a boundary was repeated.
- Sounds in the last seconds of a video were ignored.
- Long sound events loaded every frame into memory at once.
- ffmpeg failures report the reason instead of an exit code.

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
