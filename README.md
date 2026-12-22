# Eavesdropper: Audio-Visual Event Localization & Subtitling

Eavesdropper is a local web application for automated video analysis and subtitling. You upload a video file, and the app transcribes speech, detects sound events, and generates scene descriptions. It also checks whether detected sounds appear visually in the video frames. All results are displayed on a synchronized interactive timeline and can be exported as subtitle files.

---

## Features

- **Speech Subtitles:** Transcribes spoken audio into timed subtitles exportable as SRT, VTT, and JSON.
- **Sound Event Detection:** Identifies non-speech sounds (such as music or singing) across the audio track.
- **Audio-Visual Verification:** Checks whether heard sounds are visibly present in the video frames.
- **Scene Descriptions:** Generates natural language summaries of what happens in each video scene.
- **Interactive Timeline:** Displays speech, sound, and visual match lanes synced with video playback.
- **Web Interface:** Lets you upload videos, toggle pipeline steps, monitor progress, and search transcripts.

---

## How It Works

```
Video File
    │
    ├──► ffmpeg ──► Video Frames
    │                 │
    └──► ffmpeg ──► Audio Track
                      │
          ┌───────────┼───────────────┐
          ▼           ▼               ▼
       Whisper       AST           Ollama VLM
      (speech)    (sound events)  (scene captions)
          │           │               │
          │           ▼               │
          │     CLIP visual check     │
          │           │               │
          └───────────┼───────────────┘
                      ▼
              Multimodal Fusion
                      │
               ┌──────┴──────┐
               ▼              ▼
          SRT / VTT       Timeline & Web UI
```

1. **Extraction:** ffmpeg extracts video frames and the audio track from the uploaded video.
2. **Speech Transcription:** Whisper converts spoken audio into timestamped text segments.
3. **Sound Detection:** AST scans the audio track to detect sound events and filters out background noise.
4. **Scene Description:** An Ollama vision model describes what is happening in groups of video frames.
5. **Visual Verification:** CLIP checks whether detected sounds are visible on screen and flags audio-visual matches.
6. **Fusion & Subtitles:** Merges speech and visual descriptions into aligned segments and exports SRT and VTT subtitles.

---

## Models Used

| Model | Used For |
|---|---|
| **Whisper (base)** | Transcribing speech into timestamped text |
| **Audio Spectrogram Transformer (AST)** | Detecting sound events from audio spectrograms |
| **CLIP (ViT-B/32)** | Checking if detected sounds are visible in video frames |
| **Qwen3-VL 4B (via Ollama)** | Generating visual descriptions of video scenes |

---

## Project Structure

```
Eavesdropper/
├── app.py               # FastAPI web server and user interface
├── evaluate.py          # Script to benchmark speech and audio event accuracy
├── run_samples.py       # Command-line runner for sample clips
├── requirements.txt     # Python dependencies
├── README.md            # Project documentation
├── pipeline/            # Core processing pipeline
│   ├── frames.py        # Frame and audio extraction with ffmpeg
│   ├── asr.py           # Speech transcription with Whisper
│   ├── audio_events.py  # Sound event detection with AST
│   ├── visual.py        # Scene captioning and CLIP visual verification
│   ├── fusion.py        # Multimodal alignment of speech and vision
│   └── subtitles.py     # Subtitle generation (SRT, VTT)
└── samples/             # Sample video clips and reference annotations
```

---

## Setup and How to Use

### Prerequisites
- Python 3.10+
- ffmpeg installed and on your system PATH
- Ollama installed and running (for scene descriptions)

### Setup
```bash
# 1. Install Python dependencies
pip install -r requirements.txt

# 2. Pull the vision model
ollama pull qwen3-vl:4b

# 3. Start the application
python app.py
```

### How to Use
1. Open `http://localhost:8400` in your web browser.
2. Drag and drop a video file into the upload box.
3. Choose your settings and click **Start captioning**.
4. Inspect results on the interactive timeline and download your subtitles.

---

## Evaluation

Evaluation scripts are included (`evaluate.py`); results depend on the test clip used.

---

## Limitations

- **Slow on CPU:** Running speech, audio, and vision models without a GPU takes noticeable processing time.
- **Speech transcription errors:** Whisper can mishear words when audio contains heavy background noise or rare terms.
- **Acoustic false positives:** The audio classifier can mistake room acoustics or background noise for specific sound events.
- **Approximate visual grounding:** CLIP checks image-to-text similarity rather than physical sound generation, making visual matches best-effort estimates.

---

## Author

- **Aditya** ([@Akagami102](https://github.com/Akagami102)) • [adityastark60@gmail.com](mailto:adityastark60@gmail.com)
