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

- **Default network binding:** `app.py` binds to `127.0.0.1:8400`, so only your computer can reach it. `--host 0.0.0.0` opens it to your network.
- **No authentication or authorization:** All routes (`/`, `/live`, `/api/*`, `/view/*`, `/video/*`, `/frame/*`) are unauthenticated.
- **No automatic cleanup:** Camera recordings are kept in `recordings/`. Uploaded videos and extracted frames are written under `<system temp dir>/video-caption-uploads/<job_id>/` and remain there until the job is deleted.
- **Camera alerts:** With `--alert-webhook`, the alert text (which may quote speech) is sent to that URL. Nothing is sent otherwise.
- **No API keys required:** All model inference runs locally (Whisper, AST, CLIP via PyTorch/Transformers, and Ollama at `http://localhost:11434`). Model weights are downloaded on first use from OpenAI / Hugging Face / Ollama.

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

- Keep the default `--host 127.0.0.1` unless you need access from other devices.
- Do not process untrusted videos from unknown sources on a privileged machine without isolation.
- Periodically clear `<system temp dir>/video-caption-uploads/` if disk space is a concern.
- Keep `ffmpeg`, Python packages, and Ollama up to date.
