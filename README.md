# Eavesdropper

**Local, offline-first multimodal video analysis, audio-visual event localization, and subtitling.**

Eavesdropper is a self-hosted web application and modular Python pipeline that turns local video files into timestamped speech subtitles, detected non-speech sound events, visual scene descriptions, and audio-visual match checks—all displayed on a synchronized multi-lane timeline in your browser, with zero external API keys required for inference.

---

## Table of Contents

- [Problem Statement & Solution](#problem-statement--solution)
- [Key Features](#key-features)
- [Screenshots & Demo](#screenshots--demo)
- [Technology Stack](#technology-stack)
- [Architecture Overview](#architecture-overview)
- [Installation & Setup](#installation--setup)
- [Configuration & Environment Variables](#configuration--environment-variables)
- [Running the Project](#running-the-project)
- [Usage Examples](#usage-examples)
- [API Documentation](#api-documentation)
- [Project Directory Structure](#project-directory-structure)
- [Testing & Evaluation](#testing--evaluation)
- [Deployment Considerations](#deployment-considerations)
- [Security Considerations](#security-considerations)
- [Known Limitations](#known-limitations)
- [Roadmap](#roadmap)
- [Contributing](#contributing)
- [Issue Reporting & Pull Requests](#issue-reporting--pull-requests)
- [License](#license)
- [Author](#author)

---

## Problem Statement & Solution

**Problem:** Understanding and subtitling video content usually requires combining separate tools for speech transcription, sound-effect detection, and visual description. Most hosted solutions send media to cloud APIs, introducing API key management, recurring costs, and privacy concerns—and standard captions rarely indicate whether a detected sound actually originates from something visible on screen.

**Solution:** Eavesdropper runs four pretrained models locally inside a single FastAPI web application and CLI pipeline:

1. **OpenAI Whisper** transcribes spoken audio into timestamped cues exportable as `.srt`, `.vtt`, and `.json`.
2. **Audio Spectrogram Transformer (AST)** scans overlapping audio windows to detect non-speech sound events while filtering common noise labels.
3. **Qwen3-VL (via Ollama)** describes sampled frame batches using nearby speech as context.
4. **CLIP (`openai/clip-vit-base-patch32`)** compares each detected sound event's label against video frames from that time window to tag it as **audio-visual** or **audio-only**.

All streams are fused into sequential segments and rendered in an interactive browser timeline synchronized with video playback.

---

## Key Features

- **No API Keys for Inference:** Speech transcription, sound classification, visual verification, and scene captioning all run locally.
- **Timed Subtitle Export:** Generates character-proportional SubRip (`.srt`), WebVTT (`.vtt`), and JSON cues wrapped to 42 characters per line (2 lines per cue).
- **Non-Speech Sound Detection:** Runs AST over 2-second sliding windows (1-second hop), keeps top-3 predictions above the confidence threshold, removes ignored generic labels, merges contiguous occurrences, and drops short blips.
- **Audio-Visual Match Verification:** Uses CLIP image-text similarity with softmax scoring over a target prompt and five distractor prompts to label each sound event as `audio-visual` or `audio-only`.
- **Context-Aware Scene Captioning:** Batches frames (default: 4 frames per scene) and sends the middle frame—plus nearby transcribed speech—to a local Ollama vision-language model for 1–2 sentence descriptions.
- **Interactive Multi-Lane Web UI:** Upload videos via browser, toggle individual pipeline stages (`skip_audio`, `skip_vision`, `skip_events`), monitor live progress/logs, seek playback from a 3-lane timeline (speech, sound events, visual matches), and download outputs.
- **CLI Batch Runner & Evaluation Harness:** Process clips headlessly with `run_samples.py` and compute Word Error Rate (WER) and Temporal IoU with `evaluate.py`.
- **Modular Python Pipeline:** Core logic is cleanly separated inside `pipeline/` for independent import or extension.

---

## Screenshots & Demo

No screenshots or recorded demo GIFs are currently committed to this repository.

A sample test video clip is included at [`samples/clips/sample.mp4`](samples/clips/sample.mp4) along with a reference transcript ([`samples/clips/sample.txt`](samples/clips/sample.txt)) and event annotations ([`samples/clips/ground_truth.json`](samples/clips/ground_truth.json)) so you can run the UI locally right away.

---

## Technology Stack

| Layer | Technology | Version / Model (Verified) | Purpose |
|---|---|---|---|
| Web Framework | FastAPI | `0.141.1` | REST endpoints, file uploads, HTML responses |
| ASGI Server | Uvicorn | `0.52.1` | Serves web app locally (default port `8400`) |
| Multipart Uploads | python-multipart | `0.0.32` | Parses video upload form data |
| Speech Recognition | `openai-whisper` | `20250625` (default: `base`) | Timestamped speech transcription |
| Deep Learning Runtime | PyTorch | `2.8.0` | Local inference for Whisper, AST, and CLIP |
| Model Pipelines | Hugging Face `transformers` | `4.53.0` | Loads AST and CLIP pretrained weights |
| Image Loading | Pillow | `12.2.0` | Reads extracted JPEG frames for CLIP |
| Audio Event Model | AST (`MIT/ast-finetuned-audioset-10-10-0.4593`) | Pretrained | Sliding-window sound classification |
| Vision-Language Grounding | CLIP (`openai/clip-vit-base-patch32`) | Pretrained | Audio-visual match verification |
| Scene Captioning | Ollama + Vision Model | Default: `qwen3-vl:4b` | Local HTTP VLM API at `localhost:11434` |
| Media Processing | `ffmpeg` / `ffprobe` | System binary | Metadata, JPEG frame extraction, 16 kHz mono WAV |
| Evaluation Metric | `jiwer` | `4.0.0` | Word Error Rate (WER) calculation |
| Frontend | Embedded HTML / CSS / JS | Served from `app.py` | Upload form, job queue, synced timeline viewer |

---

## Architecture Overview

```mermaid
flowchart TD
    V[Uploaded Video File] --> M["pipeline/frames.py<br/>ffprobe metadata + ffmpeg extraction"]
    M --> F["JPEG Frames<br/>(scaled 1280px wide, default 2 fps)"]
    M --> A["Audio Track<br/>(16 kHz mono 16-bit PCM WAV)"]

    A --> W["pipeline/asr.py<br/>Whisper ASR"]
    A --> AST["pipeline/audio_events.py<br/>AST (2s window, 1s hop)"]

    F --> Q["pipeline/visual.py<br/>Ollama VLM (qwen3-vl:4b)"]
    W -. nearby speech context .-> Q

    F --> C["pipeline/visual.py<br/>CLIP visual_check"]
    AST --> C

    W --> FU["pipeline/fusion.py<br/>merge_streams"]
    Q --> FU

    W --> S["pipeline/subtitles.py<br/>build_subtitles (.srt / .vtt / cues)"]

    FU --> UI["app.py (FastAPI)<br/>Web UI, Timeline & JSON Downloads"]
    C --> UI
    S --> UI
```

### Processing Pipeline (`run_pipeline` in `app.py`)

1. **Metadata (`pipeline/frames.py`):** Reads resolution, duration, and audio stream presence via `ffprobe`.
2. **Frame Extraction (`pipeline/frames.py`):** Extracts JPEG frames scaled to 1280 px wide at the configured `fps` (default: `2.0`).
3. **Audio Transcription (`pipeline/asr.py`):** Extracts 16 kHz mono WAV audio and transcribes timestamped speech segments with Whisper (if `skip_audio` is off and audio exists).
4. **Scene Description (`pipeline/visual.py`):** Groups frames into batches (default: `4`) and sends the middle frame with up to 300 characters of nearby speech (±10 s) to Ollama's `/api/generate` endpoint.
5. **Multimodal Fusion & Event Localization (`pipeline/fusion.py`, `pipeline/audio_events.py`, `pipeline/visual.py`):**
   - Merges scene descriptions and speech into chained chronological segments.
   - Detects audio events with AST, filters generic/low-confidence labels, merges consecutive windows, and drops short events.
   - Verifies each event's frames with CLIP against the mapped label prompt plus five distractor prompts (`an empty room`, `a landscape`, `text on a screen`, `a person sitting silently`, `something else`).
6. **Subtitle Generation (`pipeline/subtitles.py`):** Builds `.srt`, `.vtt`, and JSON cue arrays using character-proportional timing across wrapped lines.

---

## Installation & Setup

### Prerequisites

- **Python** 3.10+ (uses PEP 604 union type hints such as `str | Path`)
- **`ffmpeg` and `ffprobe`** installed and available on `PATH`
- **Ollama** installed and running locally (required for visual scene descriptions unless `skip_vision` is enabled)

### 1. Clone the Repository

```bash
git clone https://github.com/Akagami102/Eavesdropper.git
cd Eavesdropper
```

### 2. Create a Virtual Environment (Recommended)

```bash
python -m venv .venv
```

Activate it:

- **Windows (PowerShell):** `.venv\Scripts\Activate.ps1`
- **macOS / Linux:** `source .venv/bin/activate`

### 3. Install Python Dependencies

```bash
pip install -r requirements.txt
```

> **Note:** On first execution, Whisper, AST, and CLIP automatically download their pretrained weights from OpenAI / Hugging Face caches.

### 4. Install External Tools

- **ffmpeg:**
  - Windows: `winget install ffmpeg`
  - macOS: `brew install ffmpeg`
  - Ubuntu/Debian: `sudo apt install ffmpeg`
- **Ollama + vision model** (optional if you skip visual scene descriptions):
  - Install from [ollama.com/download](https://ollama.com/download)
  - Pull the default model:
    ```bash
    ollama pull qwen3-vl:4b
    ```

---

## Configuration & Environment Variables

Eavesdropper does **not** require a `.env` file or any API key environment variables. Configuration is controlled through:

1. **CLI flags** (`app.py` and `run_samples.py`)
2. **Form parameters** on `POST /api/submit`
3. **Module-level constants** in the pipeline source files

### Key Module Constants

| File | Constant | Default Value | Purpose |
|---|---|---|---|
| `pipeline/audio_events.py` | `AUDIO_MODEL` | `MIT/ast-finetuned-audioset-10-10-0.4593` | Hugging Face AST model ID |
| `pipeline/audio_events.py` | `MIN_SCORE` | `0.3` | Minimum per-window score to keep a label |
| `pipeline/audio_events.py` | `MIN_EVENT_SEC` | `1.0` | Minimum duration (s) for merged events |
| `pipeline/audio_events.py` | `IGNORE_LABELS` | `{"Vehicle", "Silence", "Noise", "Inside, small room"}` | Generic labels discarded during filtering |
| `pipeline/visual.py` | `CLIP_MODEL` | `openai/clip-vit-base-patch32` | Hugging Face CLIP model ID |
| `pipeline/visual.py` | `AV_THRESHOLD` | `0.4` | Mean softmax probability cutoff for `audio-visual` |
| `pipeline/visual.py` | `LABEL_PROMPT_MAP` | Maps `Speech`, `Music`, `Singing` | Custom visual prompts for specific sound labels |
| `pipeline/visual.py` | `DISTRACTORS` | 5 generic visual descriptions | Negative candidate prompts for CLIP softmax |
| `app.py` | `UPLOAD_DIR` | `<tempdir>/video-caption-uploads` | Temporary storage for uploaded videos & frames |

Hardcoded local service URL:
- Ollama API base: `http://localhost:11434` (`/api/tags` for health/model discovery, `/api/generate` for captioning).

On Windows, `app.py` reads `PATH` (including registry PATH entries and `LOCALAPPDATA` winget/common locations) automatically to locate `ffmpeg` if it is not yet on the current shell's `PATH`.

---

## Running the Project

### Start the Web Application

```bash
python app.py
```

Optional flags:

```bash
python app.py --host 127.0.0.1 --port 8400
```

| Flag | Default | Description |
|---|---|---|
| `--host` | `0.0.0.0` | Interface address to bind |
| `--port` | `8400` | HTTP port to listen on |

Open `http://localhost:8400` in your browser. Visit `http://localhost:8400/setup` for the built-in dependency setup guide.

### Run the CLI Batch Runner

```bash
python run_samples.py
```

By default, `run_samples.py` processes all `.mp4`, `.mov`, `.mkv`, `.avi`, and `.webm` clips in `samples/clips/` and writes the combined JSON output to `samples/results.json`.

---

## Usage Examples

### 1. Web UI Workflow

1. Open `http://localhost:8400`.
2. Select or drag-and-drop a video file (`.mp4`, `.mov`, `.mkv`, `.avi`, `.webm`).
3. Choose the Whisper model, Ollama vision model, frame rate (`fps`), frames per scene (`batch`), and optional skip toggles.
4. Click **Start captioning**.
5. When processing finishes, open the results page (`/view/{job_id}`) to scrub the synchronized timeline and download `.srt`, `.vtt`, or `.json` files.

### 2. CLI Runner with Options

```bash
python run_samples.py samples/clips \
  --whisper-model base \
  --vision-model qwen3-vl:4b \
  --fps 2.0 \
  --batch 4
```

Skip visual captioning (useful if Ollama is not running):

```bash
python run_samples.py samples/clips --skip-vision
```

All `run_samples.py` flags:

| Flag | Default | Description |
|---|---|---|
| `folder` (positional) | `samples/clips` | Directory containing video clips |
| `--whisper-model` | `base` | Whisper model size (`tiny`, `base`, `small`, etc.) |
| `--vision-model` | `qwen3-vl:4b` | Ollama vision model name |
| `--fps` | `2.0` | Frame extraction rate |
| `--batch` | `4` | Frames grouped per scene description |
| `--skip-vision` | `False` | Skip Ollama scene captioning |
| `--skip-audio` | `False` | Skip Whisper speech transcription |
| `--skip-events` | `False` | Skip AST + CLIP audio-visual event localization |

### 3. Submitting a Job via `curl`

```bash
curl -X POST http://localhost:8400/api/submit \
  -F "video=@samples/clips/sample.mp4" \
  -F "whisper_model=base" \
  -F "vision_model=qwen3-vl:4b" \
  -F "fps=2" \
  -F "batch=4" \
  -F "skip_vision=1"
```

Poll status and download subtitles:

```bash
curl http://localhost:8400/api/job/<job_id>
curl -O http://localhost:8400/api/job/<job_id>/subtitles.srt
curl -O http://localhost:8400/api/job/<job_id>/subtitles.vtt
curl -O http://localhost:8400/api/job/<job_id>/data.json
```

---

## API Documentation

### Web Views

| Method | Path | Description |
|---|---|---|
| `GET` | `/` | Home page, dependency status checks, upload form, and job queue |
| `GET` | `/view/{job_id}` | Processing progress page (auto-refreshes) or interactive results timeline |
| `GET` | `/setup` | Built-in installation guide for ffmpeg, Whisper, and Ollama |

### JSON & File Endpoints

| Method | Path | Response / Purpose |
|---|---|---|
| `POST` | `/api/submit` | Uploads video via `multipart/form-data`, starts background thread, returns `{"job_id", "filename"}` |
| `GET` | `/api/jobs` | Lists all in-memory jobs with status, progress, creation time, and last log line |
| `GET` | `/api/job/{job_id}` | Returns job metadata, `status`, `step` (0–5), `progress` (0–100), `last_log`, and `error` (`404` if missing) |
| `GET` | `/api/job/{job_id}/log` | Returns `{"log": [...]}` execution log lines |
| `GET` | `/api/job/{job_id}/subtitles.srt` | Downloads generated SubRip subtitles (`application/x-subrip`) |
| `GET` | `/api/job/{job_id}/subtitles.vtt` | Downloads generated WebVTT subtitles (`text/vtt`) |
| `GET` | `/api/job/{job_id}/data.json` | Downloads complete job JSON (`video`, `segments`, `subtitles`, `speech_segments`, `events`, optional `event_error`) |
| `GET` | `/video/{job_id}` | Streams the uploaded video with HTTP `Range` (`206 Partial Content`) support |
| `GET` | `/frame/{job_id}/{filename}` | Serves an extracted JPEG frame image |

#### `POST /api/submit` Form Fields

| Field | Required | Default | Notes |
|---|---|---|---|
| `video` | Yes | — | Video file upload |
| `video_type` | No | `"general"` | UI video category option |
| `vision_model` | No | `"qwen3-vl:4b"` | Ollama model identifier |
| `whisper_model` | No | `"base"` | Whisper model size |
| `fps` | No | `"2"` | Frame extraction rate (parsed as `float`) |
| `batch` | No | `"4"` | Frames per scene batch (parsed as `int`) |
| `skip_audio` | No | `"0"` | `"1"` to skip Whisper ASR |
| `skip_vision` | No | `"0"` | `"1"` to skip Ollama captioning |
| `skip_events` | No | `"0"` | `"1"` to skip AST + CLIP event localization |

---

## Project Directory Structure

```text
Eavesdropper/
├── .github/
│   ├── ISSUE_TEMPLATE/
│   │   ├── bug_report.yml          # Structured bug report template
│   │   └── feature_request.yml     # Structured feature request template
│   └── PULL_REQUEST_TEMPLATE.md    # Pull request checklist
├── pipeline/
│   ├── __init__.py                 # Package exports
│   ├── asr.py                      # Whisper speech transcription
│   ├── audio_events.py             # AST sliding-window detection & merging
│   ├── frames.py                   # ffprobe metadata & ffmpeg extraction
│   ├── fusion.py                   # Multimodal stream alignment
│   ├── subtitles.py                # SRT / VTT cue builder & time formatting
│   └── visual.py                   # Ollama scene captioning & CLIP visual check
├── samples/
│   └── clips/
│       ├── ground_truth.json       # Reference sound event intervals
│       ├── sample.mp4              # Sample video clip (~2.1 MB)
│       └── sample.txt              # Reference transcript for WER
├── app.py                          # FastAPI server, worker threads & web UI
├── evaluate.py                     # WER (Whisper tiny/base/small) & t-IoU benchmark
├── run_samples.py                  # Headless CLI batch runner
├── requirements.txt                # Pinned Python dependencies
├── .gitignore
├── CHANGELOG.md
├── CODE_OF_CONDUCT.md
├── CONTRIBUTING.md
├── SECURITY.md
└── README.md
```

---

## Testing & Evaluation

This repository does **not** currently include an automated unit test suite (such as `pytest`). You can verify syntax, run end-to-end sample processing, and run the evaluation script directly:

### Syntax Check

```bash
python -m py_compile app.py evaluate.py run_samples.py pipeline/*.py
```

### End-to-End Sample Run

```bash
python run_samples.py samples/clips
```

This writes `samples/results.json`.

### Quantitative Evaluation (`evaluate.py`)

```bash
python evaluate.py samples/clips
```

`evaluate.py` expects a folder containing:
- Video clips (`.mp4`, `.mov`, `.mkv`, `.avi`, `.webm`)
- Matching `<clip_name>.txt` reference transcripts
- `ground_truth.json` event interval annotations (`label`, `start`, `end`)

It prints a Markdown table containing:
- **Word Error Rate (WER)** and runtime for Whisper `tiny`, `base`, and `small` (via `jiwer`)
- **Mean Temporal IoU**, **Precision**, **Recall**, and runtime for AST audio event detection (a prediction counts as a true positive when the label matches case-insensitively and `t-IoU >= 0.5`).

> **Note:** No benchmark scores are committed in this repository; results depend on the test clips and hardware used.

---

## Deployment Considerations

Eavesdropper is designed for **local single-user execution**. There is no `Dockerfile`, reverse-proxy config, or cloud deployment manifest in the repository.

If you run it on a trusted LAN machine, bind only to the intended interface and keep the following architectural facts in mind:
- Jobs are held in an **in-memory dictionary** (`JOBS`) and vanish when the process restarts.
- Uploaded videos and extracted frames persist in the system temp directory (`<tempdir>/video-caption-uploads/`) with no automatic eviction.
- Background jobs run on **daemon threads** without a bounded worker pool or job concurrency limit.

---

## Security Considerations

- **No authentication or authorization:** Anyone who can reach the bound port (`0.0.0.0:8400` by default) can upload videos, inspect jobs, and download outputs. Prefer `--host 127.0.0.1` for strictly local use.
- **No upload size limit or cleanup:** `POST /api/submit` streams files directly to disk without enforcing a maximum size or scheduled cleanup.
- **Frame endpoint path handling:** `/frame/{job_id}/{filename}` joins the filename directly with the job's frames directory via `os.path.join`; do not expose the server directly to untrusted networks.
- **External web fonts in HTML UI:** Although all AI inference runs locally without API keys, the HTML pages include a `<link>` to Google Fonts (`fonts.googleapis.com`).
- **No secrets stored:** The repository contains no API keys, tokens, or credential files.

See [SECURITY.md](SECURITY.md) for vulnerability reporting instructions and full details.

---

## Known Limitations

- **CPU inference latency:** Running Whisper, AST, CLIP, and a 4B vision-language model on CPU is slow, especially on longer videos.
- **Speech transcription errors:** Whisper `base` can mishear domain-specific vocabulary or noisy speech.
- **Acoustic false positives:** AST can assign ambient noise or room acoustics to specific AudioSet classes despite `MIN_SCORE`, `MIN_EVENT_SEC`, and `IGNORE_LABELS` filtering.
- **Approximate visual grounding:** CLIP measures image-to-text similarity rather than physical sound emission (for example, a visible silent instrument can still score highly against its prompt).
- **External Ollama dependency:** Scene descriptions require a running local Ollama instance with the selected vision model pulled (use `--skip-vision` / `skip_vision=1` to bypass).
- **Final short audio window skipped:** `pipeline/audio_events.py` skips trailing audio segments shorter than 2 seconds.
- **No speaker diarization or live streaming:** The pipeline transcribes spoken text offline without identifying individual speakers.
- **In-memory job state:** Restarting `app.py` clears the job queue history.

---

## Roadmap

Planned improvements (not yet implemented):

- Automated unit tests for `pipeline/` modules and API routes (e.g., `pytest`)
- Hardening `/frame/{job_id}/{filename}` path validation, upload size limits, and automatic temp-file cleanup
- Local font fallback so the web UI has zero external network requests when offline
- Optional GPU device selection and batch-size controls for faster inference
- Persistent job storage (e.g., SQLite) across server restarts
- Committed demo screenshots and reproducible benchmark results on a multi-clip evaluation set
- Optional speaker diarization support

---

## Contributing

Contributions are welcome—especially documentation improvements, bug fixes, automated tests, and evaluation clips. Please read [CONTRIBUTING.md](CONTRIBUTING.md) and our [Code of Conduct](CODE_OF_CONDUCT.md) before opening a pull request.

---

## Issue Reporting & Pull Requests

- **Report a bug:** Open an issue using the [Bug Report template](.github/ISSUE_TEMPLATE/bug_report.yml).
- **Request a feature:** Open an issue using the [Feature Request template](.github/ISSUE_TEMPLATE/feature_request.yml).
- **Submit a pull request:** Fork the repository, create a focused branch, follow the checklist in [`.github/PULL_REQUEST_TEMPLATE.md`](.github/PULL_REQUEST_TEMPLATE.md), and clearly note how you verified your changes.

---

## License

No `LICENSE` file is currently included in this repository. All rights remain reserved by the author until a license is formally added.

> **Recommended license:** **MIT License** (simple, permissive, and standard for open-source Python tools). Approval from the repository owner is required before adding a `LICENSE` file.

---

## Author

- **Aditya** ([@Akagami102](https://github.com/Akagami102))
- **Email:** [adityastark60@gmail.com](mailto:adityastark60@gmail.com)
