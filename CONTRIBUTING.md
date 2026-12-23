# Contributing to Eavesdropper

Thank you for your interest in contributing to Eavesdropper! Whether you are fixing a bug, improving documentation, adding tests, or proposing a new feature, your help is appreciated.

By participating in this project, you agree to abide by the [Code of Conduct](CODE_OF_CONDUCT.md).

## Getting Started

1. Fork the repository on GitHub and clone your fork locally.
2. Create a virtual environment and install dependencies:
   ```bash
   python -m venv .venv
   pip install -r requirements.txt
   ```
3. Ensure `ffmpeg` and `ffprobe` are installed on your `PATH`.
4. Install [Ollama](https://ollama.com/download) and run `ollama pull qwen3-vl:4b` if you are working on scene captioning (`pipeline/visual.py`).

## Project Layout

- `app.py`: FastAPI web server, background job orchestration, and embedded web UI.
- `pipeline/`: Core modular processing stages (`frames.py`, `asr.py`, `audio_events.py`, `visual.py`, `fusion.py`, `subtitles.py`).
- `run_samples.py`: CLI batch runner for local sample clips.
- `evaluate.py`: Evaluation script computing Whisper WER and audio event Temporal IoU.
- `samples/clips/`: Small sample video and reference files used for manual runs and evaluation.

## Making Changes

1. Create a new branch from `main` with a descriptive name:
   ```bash
   git checkout -b fix/short-description
   # or
   git checkout -b feat/short-description
   ```
2. Keep changes focused and minimal—avoid unrelated refactoring or formatting churn.
3. Preserve existing local-first behavior: do not introduce mandatory cloud services or hardcoded API keys/secrets.
4. Update `README.md` (and `CHANGELOG.md` if user-facing behavior changes) when adding flags, endpoints, or configuration options.

## Code Guidelines

- Target **Python 3.10+**.
- Keep new processing logic inside `pipeline/` modules rather than expanding `app.py` unnecessarily.
- Add concise docstrings to new public functions and keep inline comments focused on *why*, not *what*.
- Do not commit large media outputs, model weights, virtual environments, or local cache files.

## Verification

There is currently no automated unit test suite (e.g., `pytest`) in this repository. Before opening a pull request, run the checks that apply to your change:

```bash
# 1. Syntax check across Python modules
python -m py_compile app.py evaluate.py run_samples.py pipeline/*.py

# 2. Optional: run the CLI pipeline on the bundled sample clip
python run_samples.py samples/clips --skip-vision

# 3. Optional: run the evaluation harness (downloads Whisper models if missing)
python evaluate.py samples/clips
```

Note in your pull request description which commands you ran and what environment (OS, Python version, CPU/GPU) you tested on. If you add new tests, document how to run them.

## Reporting Issues

- Use the [Bug Report template](.github/ISSUE_TEMPLATE/bug_report.yml) for defects, including reproduction steps, logs, and environment details.
- Use the [Feature Request template](.github/ISSUE_TEMPLATE/feature_request.yml) for enhancements.
- For security vulnerabilities, **do not** open a public issue—follow [SECURITY.md](SECURITY.md) instead.

## Pull Request Process

1. Push your branch to your fork and open a pull request against `main`.
2. Fill out the checklist in [`.github/PULL_REQUEST_TEMPLATE.md`](.github/PULL_REQUEST_TEMPLATE.md).
3. Respond to review feedback promptly and keep commit history clear.
