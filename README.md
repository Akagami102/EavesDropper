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
- [Live Camera Monitoring](#live-camera-monitoring)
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

- **Live Camera Monitoring:** Watches RTSP/HTTP cameras, keeps a daily transcript, and raises alerts for suspicious activity. See [Live Camera Monitoring](#live-camera-monitoring).
- **No API Keys for Inference:** Speech transcription, sound classification, visual verification, and scene captioning all run locally.
- **Timed Subtitle Export:** Generates word-timed SubRip (`.srt`), WebVTT (`.vtt`), and JSON cues wrapped to 42 characters per line (2 lines per cue).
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
| Frontend | Embedded HTML / CSS / JS | Served from `app.py` and `static/` | Upload form, job queue, synced timeline viewer |

---

## Architecture Overview

```mermaid
flowchart TD
    V[Uploaded Video File] --> M["pipeline/frames.py<br/>ffprobe metadata + ffmpeg extraction"]
    M --> F["JPEG Frames<br/>(up to 1280px wide, default 2 fps)"]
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
2. **Frame Extraction (`pipeline/frames.py`):** Extracts JPEG frames, at most 1280 px wide, at the configured `fps` (default: `2.0`).
3. **Audio Transcription (`pipeline/asr.py`):** Extracts 16 kHz mono WAV audio and transcribes timestamped speech segments with Whisper (if `skip_audio` is off and audio exists).
4. **Scene Description (`pipeline/visual.py`):** Groups frames into batches (default: `4`) and sends the middle frame with up to 300 characters of nearby speech (±10 s) to Ollama's `/api/generate` endpoint.
5. **Multimodal Fusion & Event Localization (`pipeline/fusion.py`, `pipeline/audio_events.py`, `pipeline/visual.py`):**
   - Merges scene descriptions and speech into chained chronological segments.
   - Detects audio events with AST, filters generic/low-confidence labels, merges consecutive windows, and drops short events.
   - Verifies each event's frames with CLIP against the mapped label prompt plus five distractor prompts (`an empty room`, `a landscape`, `text on a screen`, `a person sitting silently`, `something else`).
6. **Subtitle Generation (`pipeline/subtitles.py`):** Builds `.srt`, `.vtt`, and JSON cue arrays timed from Whisper's word timestamps, falling back to character-proportional timing.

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
| `--host` | `127.0.0.1` | Interface address to bind. Use `0.0.0.0` to allow other devices on your network |
| `--port` | `8400` | HTTP port to listen on |
| `--max-upload-mb` | `4096` | Largest accepted upload |
| `--alert-webhook` | `ALERT_WEBHOOK` env var | URL that receives camera alerts |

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

## Live Camera Monitoring

Open `http://localhost:8400/live`, name the camera and enter its address, for example `rtsp://user:password@192.168.1.20:554/stream`. A path to a video file also works and plays at normal speed, which is the easiest way to try it.

Finding incidents in the picture needs [Ollama](https://ollama.com/download) and the instruct version of the model:

```bash
ollama pull qwen3-vl:4b-instruct
```

The page shows the live picture of the selected camera, without sound. For every clip of roughly 10 seconds, Eavesdropper:

1. Transcribes speech, detects sounds and logs both with the time.
2. Flags alarming sounds (gunshot, scream, breaking glass, alarm) and phrases ("help me", "stop him").
3. If something moved, shows the vision model six frames and asks whether they show an incident.
4. Describes the scene for every alert, or for every clip with movement if you choose that option.
5. Saves the clip when there is an alert, and deletes it otherwise.

Without Ollama, steps 1 and 2 still work and the page says that the picture is not being checked. The same happens when the vision model is slower than the camera: the clip is still transcribed, and the log notes that its picture was not checked.

Everything is stored in `recordings/<camera>/`: one `.jsonl` log per day, plus alert clips. Nothing there is deleted automatically.

**Alerts on your phone:** install the [ntfy](https://ntfy.sh) app, subscribe to a topic with a hard-to-guess name, then run:

```bash
python app.py --alert-webhook https://ntfy.sh/<your-topic>
```

Discord webhook URLs work too. Only the alert text is sent, never video or audio, but it does leave your computer and may quote what was said. Without a webhook, alerts appear on the page and as browser notifications while it is open.

### Accuracy

Measured with `qwen3-vl:4b-instruct` (Q4) in Ollama on 124 ten-second clips from the UCF-Crime test videos, using the same frames and question as the app:

| "Video alerts" setting | Incident clips flagged | Normal clips wrongly flagged |
|---|---:|---:|
| More alerts | 33 of 41 (80%) | 1 of 53 |
| Balanced (default) | 29 of 41 (71%) | 0 of 53 |
| Only when very sure | 24 of 41 (59%) | 0 of 53 |

- **Shoplifting is mostly missed** (2 of 7 at the default setting). Explosions, fires, road accidents and robberies are caught most often.
- 53 normal clips are only about 9 minutes of footage, too little to predict false alarms per day. Expect some, and more in busy scenes.
- Calm clips taken from the crime videos were flagged 11 times out of 30. Some show the moments just before or after the incident.
- Only videos up to 20 MB were tested, and your camera will differ.

**Speed:** each check took about 28 seconds on a 4-core CPU, and describing an alert takes longer. To check every 10-second clip you need a GPU, otherwise many pictures go unchecked while the transcript continues.

**Memory:** plan for 16 GB of RAM. During long runs Ollama's prompt cache can grow by several GB. To turn it off, set the environment variable `LLAMA_ARG_CACHE_RAM=0` before starting Ollama.

### Training on your own footage

```bash
python train_anomaly.py data/
```

This trains an optional small classifier that is used when the vision model is off or unavailable. `data/` needs one folder per class, with ordinary footage in a folder starting with `Normal`, and at least 5 videos per class (use far more in practice).

**All classes must be filmed by the same cameras.** Otherwise the classifier learns to tell the places apart instead of spotting incidents, and still reports excellent results. Trained on UCF-Crime it reached 0.96 AUC on held-out videos, yet told incidents from calm moments of the same videos no better than chance. For that reason no trained classifier is included.

### Trying it with London street cameras

No camera at hand? `tfl_camera.py` plays public street cameras from Transport for London (TfL). It needs an internet connection. With the app running, open a second terminal:

```bash
python tfl_camera.py                        # Piccadilly Circus
python tfl_camera.py --find "oxford st"     # list cameras and their ids
python tfl_camera.py --camera 00001.08858   # another camera
```

TfL publishes a clip of about 10 seconds every few minutes, not a continuous stream, so the picture disappears between clips. Descriptions stay in the transcript. Stop the script with Ctrl+C: the page's Stop button only ends the current clip.

| Flag | Default | Description |
|---|---|---|
| `--camera` | `00001.07450` | TfL camera id |
| `--find` | – | List cameras whose name contains this text, then exit |
| `--vision` | `describe` | `off`, `detect` (incidents only) or `describe` |
| `--clips` | `0` | Stop after this many clips; `0` means never |
| `--app` | `http://localhost:8400` | Address of the running app |

**Credit:** Powered by TfL Open Data. Contains OS data © Crown copyright and database rights 2016 and Geomni UK Map data © and database rights [2019]. The clips are covered by [TfL's licence](https://tfl.gov.uk/corporate/terms-and-conditions/transport-data-service), not by this project's MIT License. Keep this credit wherever you show or share them. The licence does not cover personal data, so do not use the clips to identify people.

### Before you use it

- Treat alerts as a prompt to look at the clip, never as proof that someone did something.
- It is not a replacement for an alarm system or for calling emergency services.
- Recording people, and especially their conversations, is regulated in many places. Check your local rules and put up a notice.

---

## API Documentation

### Web Views

| Method | Path | Description |
|---|---|---|
| `GET` | `/` | Home page, dependency status checks, upload form, and job queue |
| `GET` | `/view/{job_id}` | Processing progress page (auto-refreshes) or interactive results timeline |
| `GET` | `/live` | Live cameras, alerts and transcripts |
| `GET` | `/setup` | Built-in installation guide for ffmpeg, Whisper, and Ollama |

### JSON & File Endpoints

| Method | Path | Response / Purpose |
|---|---|---|
| `POST` | `/api/submit` | Uploads video via `multipart/form-data`, queues the job, returns `{"job_id", "filename"}` |
| `GET` | `/api/jobs` | Lists all in-memory jobs with status, progress, creation time, and last log line |
| `GET` | `/api/job/{job_id}` | Returns job metadata, `status`, `step` (0–5), `progress` (0–100), `last_log`, and `error` (`404` if missing) |
| `DELETE` | `/api/job/{job_id}` | Deletes a job, its video and its results (`409` while running) |
| `GET` | `/api/job/{job_id}/log` | Returns `{"log": [...]}` execution log lines |
| `GET` | `/api/job/{job_id}/subtitles.srt` | Downloads generated SubRip subtitles (`application/x-subrip`) |
| `GET` | `/api/job/{job_id}/subtitles.vtt` | Downloads generated WebVTT subtitles (`text/vtt`) |
| `GET` | `/api/job/{job_id}/data.json` | Downloads complete job JSON (`video`, `segments`, `subtitles`, `speech_segments`, `events`, optional `event_error` and `vision_error`) |
| `GET` | `/video/{job_id}` | Streams the uploaded video with HTTP `Range` (`206 Partial Content`) support |
| `GET` | `/frame/{job_id}/{filename}` | Serves an extracted JPEG frame image |
| `GET` | `/api/live` | Lists cameras and their status |
| `POST` | `/api/live` | Starts a camera. JSON: `name`, `source`, optional `whisper_model`, `vision` (`off`, `alerts`, `all`), `vision_model`, `chunk_seconds` |
| `POST` | `/api/live/{camera_id}/stop` | Stops a camera and keeps its log |
| `GET` | `/api/live/{camera_id}/video` | Live picture as Motion JPEG, for use in an `<img>` |
| `GET` | `/api/live/{camera_id}/log?date=YYYY-MM-DD` | One day of records, newest first |
| `GET` | `/api/live/{camera_id}/transcript.txt?date=YYYY-MM-DD` | Downloads a day's transcript |
| `GET` | `/api/live/{camera_id}/clips/{filename}` | Plays the clip saved for an alert |

#### `POST /api/submit` Form Fields

| Field | Required | Default | Notes |
|---|---|---|---|
| `video` | Yes | — | Video file upload |
| `video_type` | No | `"general"` | UI video category option |
| `vision_model` | No | `"qwen3-vl:4b"` | Ollama model identifier |
| `whisper_model` | No | `"base"` | Whisper model size |
| `fps` | No | `"2"` | Frame extraction rate, 0.1 to 30 |
| `batch` | No | `"4"` | Frames per scene batch, 1 to 64 |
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
│   ├── anomaly.py                  # Incident detection
│   ├── live.py                     # Camera recording, analysis & logging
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
├── static/                         # Live camera page and bundled fonts
├── tests/                          # pytest suite (models are faked)
├── live_routes.py                  # Live camera API
├── tfl_camera.py                   # Plays public London street cameras on the live page
├── train_anomaly.py                # Trains an optional incident classifier
├── app.py                          # FastAPI server, worker threads & web UI
├── evaluate.py                     # WER (Whisper tiny/base/small) & t-IoU benchmark
├── run_samples.py                  # Headless CLI batch runner
├── requirements.txt                # Pinned Python dependencies
├── .gitignore
├── CHANGELOG.md
├── CODE_OF_CONDUCT.md
├── CONTRIBUTING.md
├── LICENSE
├── SECURITY.md
└── README.md
```

---

## Testing & Evaluation

### Automated Tests

```bash
pip install -r requirements-dev.txt
python -m pytest
```

The tests need `ffmpeg` but download no models, because inference is faked.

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
- Finished jobs are saved next to their video and reload on restart. Queued and running jobs are lost.
- Uploaded videos and extracted frames persist in the system temp directory (`<tempdir>/video-caption-uploads/`) until you delete the job.
- Uploaded videos are processed **one at a time**. Live cameras run alongside them, each in its own thread.

---

## Security Considerations

- **No authentication or authorization:** Anyone who can reach the bound port can upload videos, inspect jobs, watch camera alerts and download outputs. The default `127.0.0.1` limits this to your computer.
- **No scheduled cleanup:** Uploads and camera recordings stay on disk until you delete them.
- **Camera passwords:** Stream addresses are kept in memory only, and passwords are hidden in the UI and logs.
- **No secrets stored:** The repository contains no API keys, tokens, or credential files.

See [SECURITY.md](SECURITY.md) for vulnerability reporting instructions and full details.

---

## Known Limitations

- **CPU inference latency:** Running Whisper, AST, CLIP, and a 4B vision-language model on CPU is slow, especially on longer videos.
- **Speech transcription errors:** Whisper `base` can mishear domain-specific vocabulary or noisy speech.
- **Acoustic false positives:** AST can assign ambient noise or room acoustics to specific AudioSet classes despite `MIN_SCORE`, `MIN_EVENT_SEC`, and `IGNORE_LABELS` filtering.
- **Approximate visual grounding:** CLIP measures image-to-text similarity rather than physical sound emission (for example, a visible silent instrument can still score highly against its prompt).
- **External Ollama dependency:** Scene descriptions require a running local Ollama instance with the selected vision model pulled (use `--skip-vision` / `skip_vision=1` to bypass).
- **No speaker diarization:** Speech is transcribed without identifying individual speakers.
- **Restarts:** Restarting `app.py` drops queued and running jobs, and cameras must be started again.
- **Live monitoring speed:** If analysis falls behind a camera, the oldest clips are skipped and marked in the log.

---

## Roadmap

Planned improvements (not yet implemented):

- Optional GPU device selection and batch-size controls for faster inference
- Automatic deletion of old recordings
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

This project is licensed under the [MIT License](LICENSE). Copyright (c) 2026 Aditya.

Street camera clips played by `tfl_camera.py` are not part of this project: [see the credit and licence](#trying-it-with-london-street-cameras).

---

## Author

- **Aditya** ([@Akagami102](https://github.com/Akagami102))
- **Email:** [adityastark60@gmail.com](mailto:adityastark60@gmail.com)
