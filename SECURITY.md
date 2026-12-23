# Security Policy

## Supported Versions

Eavesdropper is currently in early development (`main` branch). Security fixes are applied directly to the latest commit on `main`.

| Version / Branch | Supported |
|---|---|
| `main` (latest) | Yes |
| Older snapshots | No |

## Deployment Scope & Security Model

Eavesdropper is designed as a **local, single-user web application**—it is **not** hardened for direct exposure to the public internet.

Please be aware of the following verified behaviors in the current implementation:

- **Default network binding:** `app.py` binds to `0.0.0.0:8400` by default. Use `python app.py --host 127.0.0.1` when running on shared networks so only your local machine can reach it.
- **No authentication or authorization:** All routes (`/`, `/api/*`, `/view/*`, `/video/*`, `/frame/*`) are unauthenticated.
- **No upload size limits or automatic cleanup:** Uploaded videos and extracted frames are written under `<system temp dir>/video-caption-uploads/<job_id>/` and remain there until manually deleted.
- **Frame serving path handling:** `/frame/{job_id}/{filename}` serves files using `os.path.join(j.get("frames_dir", ""), filename)` without explicit basename restriction. Do not expose the server to untrusted users.
- **No API keys required:** All model inference runs locally (Whisper, AST, CLIP via PyTorch/Transformers, and Ollama at `http://localhost:11434`). Model weights are downloaded on first use from OpenAI / Hugging Face / Ollama.
- **External fonts:** While media processing and AI inference stay local, the HTML templates link to Google Fonts (`fonts.googleapis.com`).

## Reporting a Vulnerability

If you discover a security vulnerability in Eavesdropper, please report it **privately** instead of opening a public GitHub issue:

- **Email:** [adityastark60@gmail.com](mailto:adityastark60@gmail.com)
- **Subject line:** `[SECURITY] Eavesdropper: <brief summary>`

Please include:
1. A clear description of the issue and potential impact.
2. Minimal steps to reproduce (or a proof of concept).
3. Your environment details (OS, Python version, commit hash).

You can expect an acknowledgment from the maintainer as soon as practical, and coordinated disclosure will be discussed once a fix is ready.

## Recommendations for Users

- Run locally with `--host 127.0.0.1`.
- Do not process untrusted videos from unknown sources on a privileged machine without isolation.
- Periodically clear `<system temp dir>/video-caption-uploads/` if disk space is a concern.
- Keep `ffmpeg`, Python packages, and Ollama up to date.
