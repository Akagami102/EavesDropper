#!/usr/bin/env python3
"""
Eavesdropper: Audio-Visual Event Localization & Subtitling
Upload a video, extract frames + audio, transcribe with Whisper, caption with Ollama vision,
and perform audio-visual event localization.
Run: python app.py  (then open http://localhost:8400)
"""

import html, json, math, mimetypes, os, queue, re, shutil, subprocess
import sys, tempfile, time, threading, uuid
from contextlib import asynccontextmanager
from pathlib import Path

if hasattr(sys.stdout, "reconfigure"):
    try: sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    except Exception: pass
if hasattr(sys.stderr, "reconfigure"):
    try: sys.stderr.reconfigure(encoding="utf-8", errors="replace")
    except Exception: pass
from fastapi import FastAPI, File, Form, Request, UploadFile
from fastapi.responses import HTMLResponse, FileResponse, JSONResponse
from starlette.responses import Response
from starlette.staticfiles import StaticFiles
import uvicorn

import live_routes


@asynccontextmanager
async def lifespan(_app):
    """Restore finished jobs on start, and stop cameras on shutdown."""
    load_jobs()
    yield
    live_routes.stop_all()


app = FastAPI(lifespan=lifespan)
app.mount("/static", StaticFiles(directory=Path(__file__).parent / "static"), name="static")
app.include_router(live_routes.router)

UPLOAD_DIR = Path(tempfile.gettempdir()) / "video-caption-uploads"
UPLOAD_DIR.mkdir(exist_ok=True)
JOBS: dict = {}
JOB_QUEUE: queue.Queue = queue.Queue()
_worker_lock = threading.Lock()
_worker = None

VIDEO_EXTENSIONS = {".mp4", ".mov", ".mkv", ".avi", ".webm"}
WHISPER_MODELS = {"tiny", "base", "small", "medium", "large", "turbo"}
MAX_UPLOAD_MB = 4096

# ─── Shared CSS (theme.css tokens + component styles) ─────────────────────────
THEME_CSS = """
*,*::before,*::after{box-sizing:border-box;margin:0;padding:0}
:root{
  --pine:#06100c;
  --sur:#0b1a14;
  --sur2:#10241b;
  --bd:#1c3a2d;
  --bd2:#2a5a44;
  --mint:#10b981;
  --mint2:#34d399;
  --lime:#a3e635;
  --tx:#e2f5ec;
  --mu:#7fa393;
  --amber:#fbbf24;
  --cyan:#22d3ee;
  --danger:#f87171;
  --ink:#04110b;
  --aglow:rgba(16,185,129,.25);
  /* Legacy aliases so nothing else breaks */
  --bg:var(--pine);
  --ac:var(--mint);
  --ac2:var(--mint2);
}
::-webkit-scrollbar{width:5px;height:5px}
::-webkit-scrollbar-track{background:var(--pine)}
::-webkit-scrollbar-thumb{background:var(--bd2);border-radius:3px}
::-webkit-scrollbar-thumb:hover{background:var(--mint)}
body{
  font-family:'Inter',sans-serif;
  background:var(--pine);
  color:var(--tx);
  min-height:100vh;
}
a{color:var(--mint2);text-decoration:none}
"""

FONT_LINK = """<style>
@font-face{font-family:'Inter';src:url(/static/fonts/inter.woff2) format('woff2');font-weight:100 900;font-display:swap}
@font-face{font-family:'JetBrains Mono';src:url(/static/fonts/jetbrains-mono.woff2) format('woff2');font-weight:100 800;font-display:swap}
@font-face{font-family:'Plus Jakarta Sans';src:url(/static/fonts/plus-jakarta-sans.woff2) format('woff2');font-weight:200 800;font-display:swap}
</style>"""


from pipeline.frames import extract_metadata, extract_frames, extract_audio
from pipeline.asr import transcribe_audio
from pipeline.audio_events import detect_audio_events
from pipeline.visual import describe_frames, visual_check
from pipeline.fusion import merge_streams
from pipeline.subtitles import build_subtitles, fmt_time


def ensure_windows_path():
    """Ensure Windows PATH includes ffmpeg from standard installation locations."""
    if sys.platform == "win32":
        try:
            import winreg
            paths = []
            for hkey, subkey in [
                (winreg.HKEY_LOCAL_MACHINE, r"SYSTEM\CurrentControlSet\Control\Session Manager\Environment"),
                (winreg.HKEY_CURRENT_USER, r"Environment")
            ]:
                try:
                    with winreg.OpenKey(hkey, subkey) as k:
                        val, _ = winreg.QueryValueEx(k, "Path")
                        paths.extend(val.split(";"))
                except Exception:
                    pass
            local_appdata = os.environ.get("LOCALAPPDATA", "")
            if local_appdata:
                winget_pkg = Path(local_appdata) / "Microsoft" / "WinGet" / "Packages"
                if winget_pkg.exists():
                    for p in winget_pkg.glob("**/ffmpeg.exe"):
                        paths.append(str(p.parent))
            for p in paths:
                p_clean = p.strip()
                if p_clean and p_clean not in os.environ.get("PATH", ""):
                    os.environ["PATH"] = p_clean + os.pathsep + os.environ.get("PATH", "")
        except Exception:
            pass

ensure_windows_path()


def check_ffmpeg() -> bool:
    """Check whether ffmpeg executable is available on the system PATH."""
    ensure_windows_path()
    try: subprocess.run(["ffmpeg", "-version"], capture_output=True, check=True); return True
    except Exception: return False


def check_ollama() -> bool:
    """Check whether the local Ollama daemon is running and reachable."""
    try:
        import urllib.request
        return urllib.request.urlopen("http://localhost:11434/api/tags", timeout=2).status == 200
    except Exception: return False


def check_whisper() -> bool:
    """Check whether the openai-whisper library is installed."""
    try: import whisper; return True
    except ImportError: return False


def get_ollama_models() -> list:
    """Fetch installed model names from the local Ollama service."""
    try:
        import urllib.request
        data = json.loads(urllib.request.urlopen("http://localhost:11434/api/tags", timeout=3).read())
        return [m["name"] for m in data.get("models", [])]
    except Exception: return []


# ─── Job storage & queue ─────────────────────────────────────────────────────

def save_job(job: dict):
    """Write a finished job to disk so it survives a restart."""
    path = UPLOAD_DIR / job["id"] / "job.json"
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(job), encoding="utf-8")
    tmp.replace(path)


def load_jobs():
    """Restore finished jobs saved by earlier runs, oldest first."""
    found = []
    for path in UPLOAD_DIR.glob("*/job.json"):
        try:
            job = json.loads(path.read_text(encoding="utf-8"))
            if job["id"] == path.parent.name and job["status"] in ("done", "error"):
                found.append((path.stat().st_mtime, job))
        except (OSError, ValueError, KeyError, TypeError) as exc:
            print(f"Ignoring unreadable job {path}: {exc}")
    for _, job in sorted(found, key=lambda item: item[0]):
        JOBS.setdefault(job["id"], job)


def _work():
    while True:
        job_id, video_path, opts = JOB_QUEUE.get()
        if job_id in JOBS:  # deleted while it was still queued
            run_pipeline(job_id, video_path, opts)


def enqueue(job_id: str, video_path: str, opts: dict):
    """Queue a job. One worker runs them in order so models never compete for memory."""
    global _worker
    with _worker_lock:
        if _worker is None:
            _worker = threading.Thread(target=_work, daemon=True)
            _worker.start()
    JOB_QUEUE.put((job_id, video_path, opts))


# ─── Pipeline Execution ──────────────────────────────────────────────────────

def run_pipeline(job_id: str, video_path: str, opts: dict):
    """Execute the multimodal captioning and event localization pipeline."""
    job = JOBS.get(job_id)
    if job is None:
        return
    log = job["log"]

    def emit(msg):
        log.append(msg); job["last_log"] = msg; print(f"[{job_id}] {msg}")

    try:
        job["status"] = "running"
        work_dir = UPLOAD_DIR / job_id / "work"
        frames_dir = work_dir / "frames"
        audio_path = work_dir / "audio.wav"
        work_dir.mkdir(parents=True, exist_ok=True)
        frames_dir.mkdir(parents=True, exist_ok=True)

        # 1. Video metadata
        emit("📹 [1/5] Reading video metadata...")
        job["step"] = 1
        video_info = extract_metadata(video_path)
        duration = video_info["duration"]
        has_audio = video_info["has_audio"]
        emit(f"   {video_info['width']}x{video_info['height']}, {duration:.1f}s, audio={'yes' if has_audio else 'no'}")

        # 2. Extract frames
        fps = float(opts.get("fps", 2.0))
        emit(f"🎞️  [2/5] Extracting frames at {fps} fps...")
        job["step"] = 2
        frames = extract_frames(video_path, frames_dir, fps=fps)
        emit(f"   Extracted {len(frames)} frames")

        # 3. Audio transcription
        audio_segments = []
        skip_audio = opts.get("skip_audio", False) or not has_audio
        if not skip_audio:
            emit("🎤 [3/5] Transcribing audio with Whisper...")
            job["step"] = 3
            extract_audio(video_path, audio_path)
            wm = opts.get("whisper_model", "base")
            emit(f"   Loading Whisper '{wm}' (first run downloads model)...")
            emit("   Transcribing...")
            audio_segments = transcribe_audio(audio_path, model_name=wm)
            emit(f"   Got {len(audio_segments)} speech segments")
        else:
            emit("🔇 [3/5] Skipping audio"); job["step"] = 3

        # 4. Vision analysis
        vision_results = []
        vision_error = ""
        skip_vision = opts.get("skip_vision", False)
        if not skip_vision:
            model_name = opts.get("vision_model", "qwen3-vl:4b")
            batch_size = int(opts.get("batch", 4))
            total = len(frames)
            emit(f"🤖 [4/5] Analyzing {total} frames with {model_name}...")
            job["step"] = 4

            def on_progress(fn, tot, ts):
                emit(f"   Frame {fn}/{tot} ({fmt_time(ts)})...")
                job["progress"] = round(fn / tot * 100)

            def on_caption_error(exc):
                nonlocal vision_error
                vision_error = f"Some scenes have no description: {exc}"
                emit(f"   Caption failed: {exc}")

            # Captions are optional: without Ollama, still deliver subtitles and events.
            try:
                vision_results = describe_frames(
                    frames, audio_segments, model_name=model_name, batch_size=batch_size,
                    progress_callback=on_progress, error_callback=on_caption_error
                )
            except Exception as exc:
                vision_error = f"Scene descriptions unavailable: {exc}"
                emit(f"   {vision_error}")
        else:
            emit("👁️  [4/5] Skipping vision"); job["step"] = 4

        # Merge
        emit("🔀 Merging streams...")
        merged = merge_streams(vision_results, audio_segments, frames, duration)

        # Event localization
        events = []
        event_error = ""
        job["step"] = 5
        if not opts.get("skip_events", False) and has_audio:
            emit("🔎 [5/5] Event localization...")
            if not audio_path.exists():
                extract_audio(video_path, audio_path)
            try:
                raw_events = detect_audio_events(str(audio_path))
                events = visual_check(raw_events, frames)
                emit(f"   Found {len(events)} audio events")
            except Exception as exc:
                event_error = str(exc)
                emit(f"   Event localization unavailable: {exc}")
        else:
            emit("🔎 [5/5] Skipping event localization")

        subtitles_srt, subtitles_vtt, subtitle_cues = build_subtitles(audio_segments)
        job["data"] = {
            "video": video_info, "segments": merged, "generated_at": time.strftime("%Y-%m-%d %H:%M:%S"),
            "subtitles": {"srt": subtitles_srt, "vtt": subtitles_vtt, "cues": subtitle_cues},
            "speech_segments": audio_segments, "events": events,
        }
        if event_error:
            job["data"]["event_error"] = event_error
        if vision_error:
            job["data"]["vision_error"] = vision_error
        emit(f"✅ Done! {len(merged)} segments generated.")
        job["progress"] = 100; job["status"] = "done"
    except Exception as e:
        import traceback
        job["error"] = str(e)
        emit(f"❌ Error: {e}\n{traceback.format_exc()}")
        job["status"] = "error"
    try:
        save_job(job)
    except OSError as e:
        print(f"[{job_id}] Could not save job: {e}")


# ─── Routes ──────────────────────────────────────────────────────────────────

@app.get("/", response_class=HTMLResponse)
def index():
    """Render the Eavesdropper home and upload interface."""
    ffmpeg_ok = check_ffmpeg()
    whisper_ok = check_whisper()
    ollama_ok = check_ollama()
    models = get_ollama_models() if ollama_ok else []

    # Status pills
    def pill(ok, label):
        dot_cls = "ok" if ok else "err"
        return f'<div class="status-pill"><span class="dot {dot_cls}"></span>{label}</div>'

    status_pills = (
        pill(ffmpeg_ok, "ffmpeg is installed" if ffmpeg_ok else "ffmpeg missing") +
        pill(whisper_ok, "Whisper is ready" if whisper_ok else "Whisper not installed") +
        pill(ollama_ok, "Ollama is running" if ollama_ok else "Ollama offline")
    )

    preferred = next((m for m in models if "qwen" in m), None)
    models_html = "".join(
        f'<option value="{html.escape(m)}"{" selected" if m == preferred else ""}>{html.escape(m)}</option>'
        for m in models) \
        if models else '<option value="qwen3-vl:4b">qwen3-vl:4b (start Ollama first)</option>'

    return HTMLResponse(f"""<!DOCTYPE html>
<html lang="en">
<head>
  <meta charset="utf-8">
  <meta name="viewport" content="width=device-width, initial-scale=1">
  <title>Eavesdropper</title>
  {FONT_LINK}
  <style>
    {THEME_CSS}
    body{{
      background-image:
        radial-gradient(ellipse 65% 50% at 0% 0%,rgba(16,185,129,.13),transparent),
        radial-gradient(ellipse 55% 45% at 100% 100%,rgba(163,230,53,.07),transparent);
      background-attachment:fixed;
    }}
    /* Layout: left hero + right form */
    .outer{{display:grid;grid-template-columns:1fr 1fr;min-height:100vh;gap:0}}
    .left-col{{padding:3.5rem 3rem 3rem;display:flex;flex-direction:column;justify-content:center;gap:2rem}}
    .right-col{{padding:3rem 2.5rem 3rem 2rem;display:flex;flex-direction:column;justify-content:center;gap:0}}

    /* Logo */
    .logo{{display:flex;align-items:center;gap:.55rem;font-family:'Plus Jakarta Sans',sans-serif;font-weight:800;font-size:1rem;color:var(--tx);margin-bottom:.5rem}}
    .logo-mark{{width:28px;height:20px;display:flex;flex-direction:column;gap:3px}}
    .logo-mark span{{display:block;border-radius:2px;background:var(--mint2)}}
    .logo-mark span:nth-child(1){{height:4px;width:100%}}
    .logo-mark span:nth-child(2){{height:4px;width:70%;background:var(--lime)}}
    .logo-mark span:nth-child(3){{height:4px;width:85%}}

    /* Hero text */
    .hero-headline{{font-family:'Plus Jakarta Sans',sans-serif;font-size:3.2rem;font-weight:800;line-height:1.1;color:var(--tx);margin-bottom:1rem}}
    .hero-sub{{color:var(--mu);font-size:.92rem;line-height:1.65;max-width:380px;margin-bottom:1.5rem}}

    /* Mini timeline illustration */
    .mini-timeline{{display:flex;flex-direction:column;gap:5px;margin-bottom:1.5rem}}
    .mt-row{{display:flex;gap:5px;align-items:center}}
    .mt-bar{{border-radius:3px;height:10px}}
    .mt-bar.speech{{background:var(--mint2)}}
    .mt-bar.sound{{background:var(--amber)}}
    .mt-bar.match{{background:var(--mint);opacity:.7}}
    .mini-timeline-label{{font-size:.72rem;color:var(--mu);margin-top:.3rem}}

    /* Status pills */
    .status-row{{display:flex;flex-direction:column;gap:.45rem}}
    .status-pill{{display:flex;align-items:center;gap:.5rem;font-size:.82rem;color:var(--mu)}}
    @keyframes pulseDot{{
      0%{{box-shadow:0 0 0 0 rgba(16,185,129,.7)}}
      70%{{box-shadow:0 0 0 5px rgba(16,185,129,0)}}
      100%{{box-shadow:0 0 0 0 rgba(16,185,129,0)}}
    }}
    .dot{{width:8px;height:8px;border-radius:50%;flex-shrink:0}}
    .dot.ok{{background:var(--mint);animation:pulseDot 2s infinite}}
    .dot.err{{background:var(--danger)}}

    /* Upload card */
    .upload-card{{background:var(--sur);border:1px solid var(--bd);border-radius:18px;padding:1.7rem 1.6rem;box-shadow:0 8px 40px rgba(0,0,0,.4)}}

    /* Dropzone */
    @keyframes floatIcon{{0%,100%{{transform:translateY(0)}} 50%{{transform:translateY(-5px)}}}}
    .dz{{border:2px dashed var(--bd2);border-radius:12px;padding:2rem 1.5rem;text-align:center;cursor:pointer;transition:all .2s ease;position:relative;margin-bottom:1.1rem}}
    .dz:hover,.dz.over{{border-color:var(--mint2);background:rgba(16,185,129,.06);box-shadow:0 0 20px rgba(16,185,129,.12)}}
    .dz input{{position:absolute;inset:0;opacity:0;cursor:pointer;width:100%;height:100%}}
    .dz.has-file input{{pointer-events:none}}
    .dz.has-file{{cursor:default;padding:1.1rem 1rem}}
    .dz-icon{{font-size:2rem;margin-bottom:.5rem;display:inline-block;animation:floatIcon 3s ease-in-out infinite;color:var(--mint2)}}
    .dz-title{{font-family:'Plus Jakarta Sans',sans-serif;font-size:.95rem;font-weight:700;color:var(--tx);margin-bottom:.25rem}}
    .dz-sub{{font-size:.76rem;color:var(--mu)}}
    #preview-video{{width:100%;max-height:220px;border-radius:8px;object-fit:contain;background:#000;display:block;margin:0 auto .65rem}}
    .dz-preview-meta{{font-size:.78rem;color:var(--mu);font-family:'JetBrains Mono',monospace;line-height:1.4}}
    .dz-preview-meta a{{color:var(--mint2);text-decoration:underline;cursor:pointer;font-family:'Inter',sans-serif;font-weight:500;margin-left:.25rem}}
    .dz-preview-meta a:hover{{color:var(--lime)}}

    /* Video type segmented control */
    .seg-ctrl{{display:flex;background:var(--sur2);border:1px solid var(--bd);border-radius:9px;padding:3px;margin-bottom:1.1rem;gap:2px}}
    .seg-ctrl label{{flex:1;text-align:center;padding:.42rem .6rem;font-size:.82rem;font-weight:600;font-family:'Plus Jakarta Sans',sans-serif;cursor:pointer;border-radius:7px;color:var(--mu);transition:all .2s ease;user-select:none}}
    .seg-ctrl input{{display:none}}
    .seg-ctrl input:checked+label{{background:var(--bd2);color:var(--tx);box-shadow:0 2px 6px rgba(0,0,0,.25)}}

    /* Form rows */
    .form-row{{display:grid;grid-template-columns:1fr 1fr;gap:.8rem;margin-bottom:1rem}}
    .form-group{{display:flex;flex-direction:column;gap:.3rem}}
    .form-label{{font-size:.73rem;color:var(--mu);font-weight:600;letter-spacing:.02em}}
    .form-select{{background:var(--sur2);border:1px solid var(--bd2);border-radius:8px;color:var(--tx);padding:.47rem .7rem;font-size:.84rem;font-family:inherit;outline:none;transition:border-color .2s,box-shadow .2s;width:100%;appearance:none;background-image:url("data:image/svg+xml,%3Csvg xmlns='http://www.w3.org/2000/svg' width='12' height='12' viewBox='0 0 24 24' fill='none' stroke='%237fa393' stroke-width='2'%3E%3Cpath d='M6 9l6 6 6-6'/%3E%3C/svg%3E");background-repeat:no-repeat;background-position:right .7rem center;padding-right:2rem}}
    .form-select:focus{{border-color:var(--mint2);box-shadow:0 0 0 2px rgba(52,211,153,.2)}}

    /* Include in results toggles */
    .section-label{{font-size:.8rem;font-weight:700;color:var(--tx);margin:.1rem 0 .7rem;font-family:'Plus Jakarta Sans',sans-serif}}
    .toggle-row{{display:flex;align-items:center;justify-content:space-between;padding:.6rem 0;border-bottom:1px solid var(--bd)}}
    .toggle-row:last-child{{border-bottom:0}}
    .toggle-info strong{{display:block;font-size:.83rem;font-weight:600;color:var(--tx);margin-bottom:.1rem}}
    .toggle-info span{{font-size:.74rem;color:var(--mu)}}
    .toggle-wrap{{position:relative;flex-shrink:0}}
    .toggle-wrap input{{position:absolute;opacity:0;width:0;height:0}}
    .toggle-track{{display:block;width:42px;height:24px;background:var(--bd2);border-radius:100px;cursor:pointer;transition:background .2s ease;position:relative}}
    .toggle-track::after{{content:'';position:absolute;top:3px;left:3px;width:18px;height:18px;background:#fff;border-radius:50%;transition:transform .2s ease;box-shadow:0 1px 4px rgba(0,0,0,.3)}}
    .toggle-wrap input:checked+.toggle-track{{background:var(--mint)}}
    .toggle-wrap input:checked+.toggle-track::after{{transform:translateX(18px)}}
    .toggles-section{{margin-bottom:1.15rem}}

    /* Submit button */
    .btn-submit{{width:100%;padding:.9rem;background:var(--mint2);border:none;border-radius:11px;color:var(--ink);font-family:'Plus Jakarta Sans',sans-serif;font-size:.95rem;font-weight:800;cursor:pointer;transition:all .2s ease;box-shadow:0 6px 20px rgba(16,185,129,.3);letter-spacing:.01em}}
    .btn-submit:hover{{filter:brightness(1.07);transform:translateY(-1px);box-shadow:0 10px 28px rgba(16,185,129,.38)}}
    .btn-submit:active{{transform:none}}
    .btn-submit:disabled{{opacity:.5;cursor:not-allowed;transform:none;filter:none}}

    /* Jobs section */
    .recent-section{{margin-top:1.8rem;padding-top:1.6rem;border-top:1px solid var(--bd)}}
    .recent-title{{font-size:.82rem;color:var(--mu);font-weight:600;text-transform:uppercase;letter-spacing:.08em;margin-bottom:.85rem}}
    .recent-job{{display:flex;align-items:center;justify-content:space-between;padding:.75rem 0;border-bottom:1px solid var(--bd)}}
    .recent-job:last-child{{border-bottom:0}}
    .rj-name{{font-size:.85rem;font-weight:600;color:var(--tx);white-space:nowrap;overflow:hidden;text-overflow:ellipsis}}
    .rj-meta{{font-size:.72rem;color:var(--mu);margin-top:.1rem}}
    .job-progress-bar{{height:3px;background:var(--bd2);border-radius:2px;overflow:hidden;margin:.4rem 0 .25rem}}
    .job-progress-fill{{height:100%;background:var(--mint);width:0%;transition:width .3s ease}}
    .job-log-text{{font-size:.72rem;color:var(--mu);font-family:'JetBrains Mono',monospace;overflow:hidden;text-overflow:ellipsis;white-space:nowrap}}
    .job-open-link{{font-size:.8rem;font-weight:600;color:var(--mint2);white-space:nowrap;transition:color .2s}}
    .job-open-link:hover{{color:var(--lime)}}
    .job-del{{background:none;border:0;color:var(--mu);cursor:pointer;font-size:.8rem;padding:.2rem .3rem;margin-left:.5rem}}
    .job-del:hover{{color:var(--danger)}}
    .job-status-badge{{font-size:.72rem;padding:.2rem .5rem;border-radius:5px;font-weight:600;white-space:nowrap}}
    .job-status-badge.running{{background:rgba(16,185,129,.15);color:var(--mint2)}}
    .job-status-badge.queued{{background:rgba(251,191,36,.12);color:var(--amber)}}
    .job-status-badge.error{{background:rgba(248,113,113,.12);color:var(--danger)}}

    @media(max-width:800px){{
      .outer{{grid-template-columns:1fr}}
      .left-col{{padding:2rem 1.5rem 1rem;justify-content:flex-start}}
      .right-col{{padding:1rem 1.5rem 2rem}}
      .hero-headline{{font-size:2.2rem}}
    }}
  </style>
</head>
<body>
<div class="outer">
  <!-- Left: hero -->
  <div class="left-col">
    <div class="logo">
      <div class="logo-mark"><span></span><span></span><span></span></div>
      Eavesdropper
    </div>

    <div>
      <div class="hero-headline">Subtitles,<br>sounds and<br>scenes from<br>one video.</div>
      <p class="hero-sub">Drop in a clip and get subtitles you can download, a list of what is heard and seen, and a timeline that shows where each thing happens. It all runs on this computer.</p>

      <!-- Mini timeline illustration -->
      <div class="mini-timeline">
        <div class="mt-row">
          <div class="mt-bar speech" style="width:80px"></div>
          <div class="mt-bar speech" style="width:50px"></div>
          <div class="mt-bar speech" style="width:100px"></div>
          <div class="mt-bar speech" style="width:60px"></div>
        </div>
        <div class="mt-row">
          <div class="mt-bar sound" style="width:160px"></div>
          <div class="mt-bar sound" style="width:120px"></div>
        </div>
        <div class="mt-row">
          <div class="mt-bar match" style="width:140px"></div>
          <div class="mt-bar match" style="width:100px"></div>
        </div>
        <div class="mini-timeline-label">Speech, sounds and the moments where a sound is also visible on screen.</div>
      </div>
    </div>

    <a href="/live" class="job-open-link">Monitor a live camera →</a>

    <!-- Status pills -->
    <div class="status-row">{status_pills}</div>
  </div>

  <!-- Right: form -->
  <div class="right-col">
    <div class="upload-card">
      <form id="form" onsubmit="submitJob(event)">
        <!-- Dropzone -->
        <div class="dz" id="dz">
          <input type="file" id="vf" name="video" accept="video/*" onchange="onFile(this)">
          
          <div class="dz-prompt" id="dz-prompt">
            <div class="dz-icon">📹</div>
            <div class="dz-title">Drop a video here</div>
            <div class="dz-sub">or choose a file. MP4, MOV, MKV, AVI and WebM work.</div>
          </div>

          <div class="dz-preview" id="dz-preview" style="display:none;">
            <video id="preview-video" controls muted playsinline></video>
            <div class="dz-preview-meta">
              <span id="preview-info"></span> · 
              <a href="javascript:void(0)" onclick="chooseAnotherFile(event)">Choose another file</a>
            </div>
          </div>
        </div>

        <!-- Model selects -->
        <div class="form-row">
          <div class="form-group">
            <label class="form-label" for="vision_model">Vision model</label>
            <select class="form-select" id="vision_model" name="vision_model">{models_html}</select>
          </div>
          <div class="form-group">
            <label class="form-label" for="whisper_model">Whisper model</label>
            <select class="form-select" id="whisper_model" name="whisper_model">
              <option value="tiny">tiny: fast</option>
              <option value="base" selected>base: balanced</option>
              <option value="small">small: accurate</option>
              <option value="medium">medium: best, slow</option>
            </select>
          </div>
        </div>

        <!-- Frame settings -->
        <div class="form-row">
          <div class="form-group">
            <label class="form-label" for="fps">Frames per second</label>
            <select class="form-select" id="fps" name="fps">
              <option value="0.5">0.5 fps</option>
              <option value="1">1 fps</option>
              <option value="2" selected>2 fps</option>
              <option value="4">4 fps</option>
            </select>
          </div>
          <div class="form-group">
            <label class="form-label" for="batch">Frames per scene</label>
            <select class="form-select" id="batch" name="batch">
              <option value="1">1 frame</option>
              <option value="2">2 frames</option>
              <option value="4" selected>4 frames</option>
            </select>
          </div>
        </div>

        <!-- Include in results toggles -->
        <!-- Switch ON = include (skip=false). The JS inverts before submission. -->
        <div class="toggles-section">
          <div class="section-label">Include in results</div>
          <div class="toggle-row">
            <div class="toggle-info">
              <strong>Speech subtitles</strong>
              <span>Transcribe what is said with Whisper</span>
            </div>
            <label class="toggle-wrap">
              <input type="checkbox" id="include_audio" checked>
              <span class="toggle-track"></span>
            </label>
          </div>
          <div class="toggle-row">
            <div class="toggle-info">
              <strong>Scene descriptions</strong>
              <span>Describe the frames with the vision model</span>
            </div>
            <label class="toggle-wrap">
              <input type="checkbox" id="include_vision" checked>
              <span class="toggle-track"></span>
            </label>
          </div>
          <div class="toggle-row">
            <div class="toggle-info">
              <strong>Sound events</strong>
              <span>Find sounds and check if they are visible</span>
            </div>
            <label class="toggle-wrap">
              <input type="checkbox" id="include_events" checked>
              <span class="toggle-track"></span>
            </label>
          </div>
        </div>

        <!-- Hidden skip fields — set by JS -->
        <input type="hidden" id="skip_audio" name="skip_audio" value="0">
        <input type="hidden" id="skip_vision" name="skip_vision" value="0">
        <input type="hidden" id="skip_events" name="skip_events" value="0">

        <button type="submit" class="btn-submit" id="subBtn">Start captioning</button>
      </form>

      <div class="recent-section">
        <h3 class="recent-title">Jobs</h3>
        <div id="jobs-list">
          <div class="jobs-empty" style="color:var(--mu);font-size:0.8rem;padding:0.5rem 0;">Loading jobs...</div>
        </div>
      </div>
    </div>
  </div>
</div>

<script>
  let currentObjectURL = null;

  function clearVideoPreview() {{
    if (currentObjectURL) {{
      URL.revokeObjectURL(currentObjectURL);
      currentObjectURL = null;
    }}
    const vid = document.getElementById('preview-video');
    if (vid) {{
      vid.pause();
      vid.removeAttribute('src');
      vid.load();
    }}
    document.getElementById('dz-prompt').style.display = 'block';
    document.getElementById('dz-preview').style.display = 'none';
    document.getElementById('dz').classList.remove('has-file');
  }}

  function showVideoPreview(file) {{
    if (currentObjectURL) {{
      URL.revokeObjectURL(currentObjectURL);
      currentObjectURL = null;
    }}
    currentObjectURL = URL.createObjectURL(file);
    const vid = document.getElementById('preview-video');
    vid.src = currentObjectURL;

    const sizeMB = (file.size / (1024 * 1024)).toFixed(1);
    document.getElementById('preview-info').textContent = file.name + ', ' + sizeMB + ' MB';

    document.getElementById('dz-prompt').style.display = 'none';
    document.getElementById('dz-preview').style.display = 'block';
    document.getElementById('dz').classList.add('has-file');
  }}

  function resetDropzone() {{
    const fi = document.getElementById('vf');
    if (fi) fi.value = '';
    clearVideoPreview();
  }}

  function chooseAnotherFile(e) {{
    if (e) {{
      e.preventDefault();
      e.stopPropagation();
    }}
    document.getElementById('vf').click();
  }}

  function onFile(inp) {{
    const f = inp.files?.[0];
    if (!f) return;
    showVideoPreview(f);
  }}

  // Drag & drop
  const dz = document.getElementById('dz');
  dz.addEventListener('dragover', e => {{ e.preventDefault(); dz.classList.add('over'); }});
  dz.addEventListener('dragleave', () => dz.classList.remove('over'));
  dz.addEventListener('drop', e => {{
    e.preventDefault();
    dz.classList.remove('over');
    const f = e.dataTransfer.files?.[0];
    if (f) {{
      document.getElementById('vf').files = e.dataTransfer.files;
      showVideoPreview(f);
    }}
  }});

  function escapeHtml(str) {{
    if (!str) return '';
    return String(str)
      .replace(/&/g, '&amp;')
      .replace(/</g, '&lt;')
      .replace(/>/g, '&gt;')
      .replace(/"/g, '&quot;')
      .replace(/'/g, '&#39;');
  }}

  function updateJobElement(j) {{
    let el = document.getElementById('job-' + j.id);
    const isDone = j.status === 'done';
    const isErr = j.status === 'error';
    const pct = Math.max(0, Math.min(100, j.progress || 0));

    let actionHtml = '';
    let statusHtml = '';

    if (isDone) {{
      actionHtml = `<a href="/view/${{j.id}}" class="job-open-link">Open results</a>`;
    }} else if (isErr) {{
      statusHtml = `<div class="job-error-text" style="color:var(--danger);font-size:0.75rem;margin-top:0.3rem;">${{escapeHtml(j.error || 'Error occurred')}}</div>`;
    }} else {{
      statusHtml = `
        <div class="job-progress-bar"><div class="job-progress-fill" style="width:${{pct}}%"></div></div>
        <div class="job-log-text">${{escapeHtml(j.last_log || 'Queued...')}}</div>
      `;
    }}

    if (isErr) {{
      actionHtml = `<a href="/view/${{j.id}}" class="job-open-link">View log</a>`;
    }}
    if (j.status !== 'running') {{
      actionHtml += `<button type="button" class="job-del" title="Delete job and files" aria-label="Delete job" onclick="deleteJob('${{j.id}}')">✕</button>`;
    }}

    const metaHtml = j.created ? `<div class="rj-meta">${{escapeHtml(j.created)}}</div>` : '';

    const inner = `
      <div class="rj-info" style="flex:1;min-width:0;margin-right:0.75rem;">
        <div class="rj-name" title="${{escapeHtml(j.filename || j.id)}}">${{escapeHtml(j.filename || j.id)}}</div>
        ${{metaHtml}}
        <div class="job-status-area">${{statusHtml}}</div>
      </div>
      <div class="job-action-area" style="flex-shrink:0;">${{actionHtml}}</div>
    `;

    if (!el) {{
      el = document.createElement('div');
      el.id = 'job-' + j.id;
      el.className = 'recent-job';
      el.innerHTML = inner;
      return el;
    }} else {{
      el.innerHTML = inner;
      return el;
    }}
  }}

  const activePollTimers = {{}};

  async function deleteJob(jobId) {{
    if (!confirm('Delete this job, its video and its results?')) return;
    const res = await fetch('/api/job/' + jobId, {{ method: 'DELETE' }});
    if (!res.ok && res.status !== 404) {{
      const d = await res.json();
      alert('Could not delete: ' + (d.error || 'unknown'));
      return;
    }}
    clearInterval(activePollTimers[jobId]);
    delete activePollTimers[jobId];
    document.getElementById('job-' + jobId)?.remove();
  }}

  function startPollingJob(jobId) {{
    if (activePollTimers[jobId]) return;

    const poll = async () => {{
      try {{
        const res = await fetch('/api/job/' + jobId);
        if (!res.ok) return;
        const data = await res.json();
        updateJobElement(data);
        if (data.status === 'done' || data.status === 'error') {{
          clearInterval(activePollTimers[jobId]);
          delete activePollTimers[jobId];
        }}
      }} catch (e) {{}}
    }};

    activePollTimers[jobId] = setInterval(poll, 2000);
  }}

  async function submitJob(e) {{
    e.preventDefault();
    const fi = document.getElementById('vf');
    if (!fi.files || !fi.files.length) {{
      alert('Please select a video file first.');
      return;
    }}
    const btn = document.getElementById('subBtn');
    btn.disabled = true;
    btn.textContent = '⏳ Uploading...';

    // Map include toggles -> skip flags (include ON = skip 0)
    document.getElementById('skip_audio').value  = document.getElementById('include_audio').checked  ? '0' : '1';
    document.getElementById('skip_vision').value = document.getElementById('include_vision').checked ? '0' : '1';
    document.getElementById('skip_events').value = document.getElementById('include_events').checked ? '0' : '1';

    const fd = new FormData(e.target);

    try {{
      const r = await fetch('/api/submit', {{ method: 'POST', body: fd }});
      const d = await r.json();
      if (d.job_id) {{
        const newJob = {{
          id: d.job_id,
          filename: d.filename || 'video.mp4',
          status: 'queued',
          progress: 0,
          last_log: 'Queued...',
          created: 'Just now'
        }};
        const listEl = document.getElementById('jobs-list');
        const emptyNotice = listEl.querySelector('.jobs-empty');
        if (emptyNotice) emptyNotice.remove();
        const row = updateJobElement(newJob);
        listEl.prepend(row);
        startPollingJob(d.job_id);

        resetDropzone();
      }} else {{
        alert('Error: ' + (d.error || 'unknown'));
      }}
    }} catch(err) {{
      alert('Upload failed: ' + err);
    }} finally {{
      btn.disabled = false;
      btn.textContent = 'Start captioning';
    }}
  }}

  async function loadExistingJobs() {{
    try {{
      const r = await fetch('/api/jobs');
      if (!r.ok) return;
      const jobs = await r.json();
      const listEl = document.getElementById('jobs-list');
      listEl.innerHTML = '';
      const reversed = [...jobs].reverse();
      if (!reversed.length) {{
        listEl.innerHTML = '<div class="jobs-empty" style="color:var(--mu);font-size:0.8rem;padding:0.5rem 0;">No jobs yet.</div>';
        return;
      }}
      reversed.forEach(j => {{
        const row = updateJobElement(j);
        listEl.appendChild(row);
        if (j.status === 'running' || j.status === 'queued') {{
          startPollingJob(j.id);
        }}
      }});
    }} catch (err) {{
      console.error('Failed to load jobs', err);
    }}
  }}
  loadExistingJobs();
</script>
</body>
</html>""")


def too_large() -> JSONResponse:
    """Response for uploads over the size limit."""
    return JSONResponse({"error": f"Video is larger than the {MAX_UPLOAD_MB} MB limit."}, status_code=413)


@app.middleware("http")
async def limit_upload_size(request: Request, call_next):
    """Reject oversized uploads from their declared length, before reading the body."""
    length = request.headers.get("content-length", "")
    if request.method == "POST" and length.isdigit() and int(length) > MAX_UPLOAD_MB * 1024 * 1024:
        return too_large()
    return await call_next(request)


def parse_options(fps: str, batch: str, whisper_model: str) -> tuple[float, int]:
    """Validate form values, raising ValueError with a message the user can act on."""
    try:
        fps_value, batch_value = float(fps), int(batch)
    except ValueError:
        raise ValueError("fps and batch must be numbers.") from None
    if not math.isfinite(fps_value) or not 0.1 <= fps_value <= 30:
        raise ValueError("fps must be between 0.1 and 30.")
    if not 1 <= batch_value <= 64:
        raise ValueError("batch must be between 1 and 64.")
    if whisper_model.split(".")[0].split("-")[0] not in WHISPER_MODELS or re.search(r"[^\w.\-]", whisper_model):
        raise ValueError(f"Unknown Whisper model: {whisper_model}")
    return fps_value, batch_value


@app.post("/api/submit")
def submit_job(
    video: UploadFile = File(...),
    video_type: str = Form("general"),
    vision_model: str = Form("qwen3-vl:4b"),
    whisper_model: str = Form("base"),
    fps: str = Form("2"),
    batch: str = Form("4"),
    skip_audio: str = Form("0"),
    skip_vision: str = Form("0"),
    skip_events: str = Form("0"),
):
    """Accept video file upload and launch asynchronous pipeline processing."""
    safe_name = re.sub(r'[^\w.\-]', '_', video.filename or "video.mp4")
    try:
        if Path(safe_name).suffix.lower() not in VIDEO_EXTENSIONS:
            raise ValueError("Unsupported file type. Use MP4, MOV, MKV, AVI or WebM.")
        fps_value, batch_value = parse_options(fps, batch, whisper_model)
    except ValueError as exc:
        return JSONResponse({"error": str(exc)}, status_code=400)
    if (video.size or 0) > MAX_UPLOAD_MB * 1024 * 1024:
        return too_large()

    job_id = str(uuid.uuid4())[:8]
    job_dir = UPLOAD_DIR / job_id
    job_dir.mkdir(parents=True, exist_ok=True)
    video_path = job_dir / safe_name
    with open(video_path, "wb") as f:
        shutil.copyfileobj(video.file, f)
    JOBS[job_id] = {
        "id": job_id, "filename": safe_name, "status": "queued",
        "step": 0, "progress": 0, "log": [], "last_log": "Queued...",
        "data": None, "created": time.strftime("%Y-%m-%d %H:%M"),
    }
    opts = {
        "video_type": video_type, "vision_model": vision_model, "whisper_model": whisper_model,
        "fps": fps_value, "batch": batch_value,
        "skip_audio": skip_audio == "1", "skip_vision": skip_vision == "1",
        "skip_events": skip_events == "1",
    }
    enqueue(job_id, str(video_path), opts)
    return JSONResponse({"job_id": job_id, "filename": safe_name})


@app.get("/api/jobs")
async def list_jobs():
    """Return a JSON summary of all registered processing jobs."""
    return JSONResponse([{
        "id": jid, "filename": j.get("filename", ""), "status": j.get("status", "queued"),
        "progress": j.get("progress", 0), "created": j.get("created", ""), "last_log": j.get("last_log", ""),
        "error": j.get("error", ""),
    } for jid, j in list(JOBS.items())])


@app.get("/api/job/{job_id}")
async def get_job(job_id: str):
    """Return real-time status and logs for a specific job."""
    j = JOBS.get(job_id)
    if not j:
        return JSONResponse({"error": "not found"}, status_code=404)
    return JSONResponse({
        "id": job_id, "filename": j.get("filename", ""), "status": j.get("status", "queued"),
        "step": j.get("step", 0), "progress": j.get("progress", 0),
        "created": j.get("created", ""), "last_log": j.get("last_log", ""), "error": j.get("error", ""),
    })


@app.delete("/api/job/{job_id}")
def delete_job(job_id: str):
    """Delete a job together with its uploaded video, frames and results."""
    j = JOBS.get(job_id)
    if not j:
        return JSONResponse({"error": "not found"}, status_code=404)
    if j.get("status") == "running":
        return JSONResponse({"error": "This job is still running."}, status_code=409)
    JOBS.pop(job_id, None)
    # Remove the record first: if a file is locked (Windows), the job still stays deleted.
    (UPLOAD_DIR / job_id / "job.json").unlink(missing_ok=True)
    shutil.rmtree(UPLOAD_DIR / job_id, ignore_errors=True)
    return JSONResponse({"deleted": job_id})


@app.get("/api/job/{job_id}/log")
async def get_log(job_id: str):
    """Return execution log entries for a specific job."""
    j = JOBS.get(job_id)
    return JSONResponse({"log": j.get("log", []) if j else []})


@app.get("/api/job/{job_id}/subtitles.srt")
async def download_subtitles_srt(job_id: str):
    """Download SubRip (.srt) subtitle cues file for a completed job."""
    j = JOBS.get(job_id)
    if not j or not j.get("data"):
        return JSONResponse({"error": "not found"}, status_code=404)
    content = j["data"].get("subtitles", {}).get("srt", "")
    return Response(content, media_type="application/x-subrip",
                    headers={"Content-Disposition": f'attachment; filename="{job_id}.srt"'})


@app.get("/api/job/{job_id}/subtitles.vtt")
async def download_subtitles_vtt(job_id: str):
    """Download WebVTT (.vtt) subtitle cues file for a completed job."""
    j = JOBS.get(job_id)
    if not j or not j.get("data"):
        return JSONResponse({"error": "not found"}, status_code=404)
    content = j["data"].get("subtitles", {}).get("vtt", "WEBVTT\n\n")
    return Response(content, media_type="text/vtt",
                    headers={"Content-Disposition": f'attachment; filename="{job_id}.vtt"'})


@app.get("/api/job/{job_id}/data.json")
async def download_job_json(job_id: str):
    """Download full multimodal JSON data for a completed job."""
    j = JOBS.get(job_id)
    if not j or not j.get("data"):
        return JSONResponse({"error": "not found"}, status_code=404)
    return JSONResponse(j["data"], headers={
        "Content-Disposition": f'attachment; filename="{job_id}.json"'
    })


@app.get("/view/{job_id}", response_class=HTMLResponse)
async def view_job(job_id: str):
    """Render processing status view or interactive results playback view."""
    j = JOBS.get(job_id)
    if not j:
        return HTMLResponse("<h1>Job not found</h1>", 404)

    # ── Processing page ──────────────────────────────────────────────────────
    if j["status"] != "done":
        failed = j["status"] == "error"
        log_text = "\n".join(j.get("log", [])[-20:])
        pct = j.get("progress", 0)
        step = j.get("step", 0)
        stage = 1 if step <= 2 else min(4, step - 1)
        labels = ["Video info", "Transcribe", "Caption", "Events"]
        steps_html = ""
        for i, label in enumerate(labels, 1):
            cls = "done" if i < stage else ("active" if i == stage else "")
            check = "✓" if i < stage else str(i)
            steps_html += f'<li class="step-item {cls}"><span class="step-dot">{check}</span><span class="step-label">{label}</span></li>'
        if failed:
            status_html = (f'<div class="proc-error">{html.escape(j.get("error") or "Unknown error")}</div>'
                           '<p class="proc-back"><a href="/">← Back to upload</a></p>')
        else:
            status_html = (f'<ol class="step-list">{steps_html}</ol>'
                           '<div class="prog-bar"><div class="prog-fill"></div></div>'
                           f'<div class="prog-label">{pct}% complete &nbsp;·&nbsp; page auto-refreshes</div>')
        return HTMLResponse(f"""<!DOCTYPE html>
<html lang="en">
<head>
  <meta charset="utf-8">{'' if failed else '<meta http-equiv="refresh" content="2">'}
  <meta name="viewport" content="width=device-width,initial-scale=1">
  <title>{'Failed' if failed else 'Processing…'} – Eavesdropper</title>
  {FONT_LINK}
  <style>
    {THEME_CSS}
    body{{
      display:flex;align-items:center;justify-content:center;
      background-image:radial-gradient(ellipse 65% 50% at 20% 0%,rgba(16,185,129,.12),transparent),
                       radial-gradient(ellipse 50% 40% at 85% 95%,rgba(163,230,53,.06),transparent);
    }}
    .proc-card{{max-width:560px;width:100%;padding:2.5rem 2rem;text-align:center}}
    .spinner{{width:52px;height:52px;border:3px solid var(--bd);border-top-color:var(--mint);border-radius:50%;animation:spin 1s linear infinite;margin:0 auto 1.6rem}}
    @keyframes spin{{to{{transform:rotate(360deg)}}}}
    .proc-title{{font-family:'Plus Jakarta Sans',sans-serif;font-size:1.3rem;font-weight:800;color:var(--tx);margin-bottom:.3rem}}
    .proc-file{{font-size:.82rem;color:var(--mu);margin-bottom:1.5rem;font-family:'JetBrains Mono',monospace;overflow:hidden;text-overflow:ellipsis;white-space:nowrap}}
    .step-list{{list-style:none;display:flex;gap:0;margin:0 auto 1.5rem;justify-content:center;position:relative}}
    .step-list::before{{content:'';position:absolute;top:14px;left:10%;right:10%;height:1px;background:var(--bd);z-index:0}}
    .step-item{{display:flex;flex-direction:column;align-items:center;gap:.4rem;flex:1;position:relative;z-index:1}}
    .step-dot{{width:28px;height:28px;border-radius:50%;border:1px solid var(--bd2);background:var(--sur2);color:var(--mu);display:grid;place-items:center;font-size:.72rem;font-family:'JetBrains Mono',monospace;transition:all .3s}}
    .step-label{{font-size:.68rem;color:var(--mu);font-weight:600;font-family:'Plus Jakarta Sans',sans-serif;white-space:nowrap}}
    .step-item.done .step-dot{{background:rgba(16,185,129,.2);border-color:var(--mint);color:var(--mint2);box-shadow:0 0 10px rgba(16,185,129,.2)}}
    .step-item.done .step-label{{color:var(--mint2)}}
    .step-item.active .step-dot{{background:rgba(16,185,129,.15);border-color:var(--mint2);color:var(--lime);box-shadow:0 0 14px rgba(16,185,129,.3)}}
    .step-item.active .step-label{{color:var(--tx)}}
    .prog-bar{{height:5px;background:var(--bd);border-radius:3px;overflow:hidden;margin-bottom:.7rem}}
    .prog-fill{{height:100%;background:linear-gradient(90deg,var(--mint),var(--mint2),var(--lime));width:{pct}%;transition:width .5s;border-radius:3px}}
    .prog-label{{font-size:.78rem;color:var(--mu);margin-bottom:1.4rem}}
    .proc-error{{color:var(--danger);font-size:.86rem;line-height:1.5;margin-bottom:1rem;overflow-wrap:anywhere}}
    .proc-back{{font-size:.82rem;margin-bottom:1.4rem}}
    .log-box{{background:var(--sur2);border:1px solid var(--bd);border-radius:12px;padding:1rem 1.2rem;text-align:left;max-height:220px;overflow-y:auto;font-size:.72rem;color:var(--tx);font-family:'JetBrains Mono',monospace;white-space:pre-wrap}}
  </style>
</head>
<body>
  <div class="proc-card">
    {'' if failed else '<div class="spinner"></div>'}
    <div class="proc-title">{'Processing failed' if failed else 'Processing video'}</div>
    <div class="proc-file">{html.escape(j['filename'])}</div>
    {status_html}
    <div class="log-box">{html.escape(log_text)}</div>
  </div>
</body>
</html>""")

    # ── Results page ─────────────────────────────────────────────────────────
    data = j.get("data", {})
    vi = data.get("video", {})
    segs = data.get("segments", [])
    fname = vi.get("filename", "Video")
    dur = vi.get("duration", 0)
    res = f"{vi.get('width','?')}×{vi.get('height','?')}"
    speech_segments = data.get("speech_segments", [])
    events = data.get("events", [])

    def text_block(value):
        value = str(value or "")
        escaped = html.escape(value)
        if len(value) > 126:
            return f'<div class="clamp-text">{escaped}</div><button class="more" onclick="toggleMore(this,event)">Show more</button>'
        return f'<div class="clamp-text">{escaped}</div>'

    # Build transcript rows (subtitle cues) for the right panel
    subtitles_cues = data.get("subtitles", {}).get("cues", [])
    if not subtitles_cues and speech_segments:
        _, _, subtitles_cues = build_subtitles(speech_segments)

    transcript_rows = ""
    for cue in subtitles_cues:
        t = float(cue["start"])
        ts_label = fmt_time(t)
        transcript_rows += (
            f'<div class="tr-row" data-t="{t}" onclick="seekTo({t},this)">'
            f'<span class="tr-time">{ts_label}</span>'
            f'<span class="tr-text">{html.escape(cue.get("text",""))}</span>'
            f'</div>'
        )
    if not transcript_rows:
        transcript_rows = '<div class="tr-empty">No transcript available.</div>'

    # Build scenes rows
    scenes_html = ""
    for i, seg in enumerate(segs):
        ts = seg["timestamp_start"]
        te = seg["timestamp_end"]
        visual = seg.get("visual", "")
        speech_t = seg.get("speech", "")
        thumbs = "".join(
            f'<img src="/frame/{job_id}/{os.path.basename(fp)}" loading="lazy">'
            for fp in seg.get("frame_paths", [])[:4]
        )
        sp_block = f'<div class="seg-speech">🔊 {html.escape(speech_t)}</div>' if speech_t else ""
        vis_block = f'<div class="seg-visual">{html.escape(visual)}</div>' if visual else ""
        search_val = html.escape(f'{visual} {speech_t}'.lower(), quote=True)
        scenes_html += f"""<div class="scene-row" data-t="{ts}" data-search="{search_val}" onclick="seekTo({ts},this)">
  <div class="scene-hdr"><span class="scene-id">Scene {i+1}</span><span class="scene-ts">{fmt_time(ts)} – {fmt_time(te)}</span></div>
  {('<div class="scene-thumbs">'+thumbs+'</div>') if thumbs else ''}
  {sp_block}{vis_block}
</div>"""
    if not scenes_html:
        scenes_html = '<div class="tr-empty">No scenes available.</div>'

    # Events tab
    events_html = ""
    for event in events:
        ev_type = event.get("type", "audio-only")
        ev_start = float(event.get("start", 0))
        ev_end = float(event.get("end", 0))
        ev_label = html.escape(event.get("label", ""))
        ev_type_esc = html.escape(ev_type)
        ev_badge_text = ev_type.upper().replace("-", " ")
        ev_audio_score = event.get("audio_score", event.get("score", 0))
        ev_visual_score = event.get("visual_score", 0)
        events_html += (
            f'<div class="ev-row" onclick="seekTo({ev_start},this)">'
            f'<span class="ev-badge {ev_type_esc}">{ev_badge_text}</span>'
            f'<strong class="ev-label">{ev_label}</strong>'
            f'<span class="ev-time">{fmt_time(ev_start)} \u2013 {fmt_time(ev_end)}</span>'
            f'<span class="ev-score">Audio {ev_audio_score:.2f} \u00b7 Visual {ev_visual_score:.2f}</span>'
            f'</div>'
        )
    if not events_html:
        events_html = '<div class="tr-empty">No events detected.</div>'
    if data.get("event_error"):
        events_html = f'<div class="ev-note">Event detection skipped: {html.escape(data["event_error"])}</div>' + events_html

    if data.get("vision_error"):
        scenes_html = f'<div class="ev-note">{html.escape(data["vision_error"])}</div>' + scenes_html

    # Timeline data for JS
    timeline_speech = [{k: s[k] for k in ("start", "end", "text")} for s in speech_segments]
    timeline_data = (json.dumps({"speech": timeline_speech, "events": events})
                     .replace("<", "\\u003c").replace(">", "\\u003e").replace("&", "\\u0026"))

    n_scenes = len(segs)
    n_cues = len(subtitles_cues)
    n_events = len(events)

    return HTMLResponse(f"""<!DOCTYPE html>
<html lang="en">
<head>
  <meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
  <title>{html.escape(fname)} – Eavesdropper</title>
  {FONT_LINK}
  <style>
    {THEME_CSS}
    /* Full-viewport layout: topbar / main(video+panel) / timeline dock */
    html,body{{height:100%;overflow:hidden}}
    body{{display:flex;flex-direction:column;background:var(--pine)}}

    /* ── Top bar ── */
    .topbar{{
      display:flex;align-items:center;justify-content:space-between;
      padding:.6rem 1.4rem;background:var(--sur);border-bottom:1px solid var(--bd);
      flex-shrink:0;gap:1rem;min-height:52px;
    }}
    .tb-left{{display:flex;align-items:center;gap:.9rem;min-width:0}}
    .logo-small{{display:flex;align-items:center;gap:.45rem;font-family:'Plus Jakarta Sans',sans-serif;font-weight:800;font-size:.88rem;color:var(--tx);white-space:nowrap}}
    .logo-mark{{width:22px;height:16px;display:flex;flex-direction:column;gap:2px}}
    .logo-mark span{{display:block;border-radius:2px;background:var(--mint2)}}
    .logo-mark span:nth-child(1){{height:3px;width:100%}}
    .logo-mark span:nth-child(2){{height:3px;width:70%;background:var(--lime)}}
    .logo-mark span:nth-child(3){{height:3px;width:85%}}
    .tb-divider{{width:1px;height:20px;background:var(--bd);flex-shrink:0}}
    .tb-file{{font-size:.84rem;font-weight:600;color:var(--tx);white-space:nowrap;overflow:hidden;text-overflow:ellipsis;max-width:320px}}
    .tb-meta{{font-size:.73rem;color:var(--mu);white-space:nowrap}}
    .tb-right{{display:flex;align-items:center;gap:.4rem;flex-shrink:0}}
    .dl-btn{{
      display:inline-flex;align-items:center;padding:.3rem .75rem;
      background:transparent;border:1px solid var(--bd2);border-radius:7px;
      font-size:.78rem;font-weight:600;color:var(--mint2);cursor:pointer;
      text-decoration:none;transition:all .18s ease;white-space:nowrap;
    }}
    .dl-btn:hover{{border-color:var(--mint);background:rgba(16,185,129,.1);color:var(--tx)}}
    .dl-btn.new{{border-color:var(--bd2);color:var(--mu)}}
    .dl-btn.new:hover{{color:var(--tx);border-color:var(--bd2);background:rgba(255,255,255,.05)}}

    /* ── Main area ── */
    .main{{display:grid;grid-template-columns:1fr 420px;flex:1;overflow:hidden;min-height:0}}

    /* ── Video side ── */
    .vid-col{{display:flex;flex-direction:column;overflow:hidden;background:var(--sur2);border-right:1px solid var(--bd)}}
    .vid-wrap{{flex:1;min-height:0;display:flex;align-items:center;justify-content:center;background:#000;position:relative}}
    .vid-wrap video{{max-width:100%;max-height:100%;width:100%;height:100%;object-fit:contain}}

    /* ── Panel side (transcript/scenes/events) ── */
    .panel-col{{display:flex;flex-direction:column;overflow:hidden}}
    .tabbar{{display:flex;gap:.35rem;padding:.6rem .9rem;background:var(--sur);border-bottom:1px solid var(--bd);flex-shrink:0}}
    .tab-btn{{
      padding:.38rem .9rem;border-radius:100px;background:transparent;border:1px solid transparent;
      font-family:'Plus Jakarta Sans',sans-serif;font-size:.74rem;font-weight:700;color:var(--mu);
      cursor:pointer;transition:all .18s ease;
    }}
    .tab-btn:hover{{color:var(--tx)}}
    .tab-btn.active{{background:rgba(16,185,129,.12);border-color:rgba(52,211,153,.35);color:var(--mint2)}}
    .search-wrap{{padding:.6rem .9rem .3rem;flex-shrink:0}}
    .search-box{{
      width:100%;padding:.52rem .8rem;background:var(--sur);border:1px solid var(--bd2);
      border-radius:9px;color:var(--tx);font:inherit;font-size:.82rem;outline:none;
      transition:border-color .2s,box-shadow .2s;
    }}
    .search-box:focus{{border-color:var(--mint2);box-shadow:0 0 0 2px rgba(52,211,153,.18)}}
    .panel-scroll{{flex:1;overflow-y:auto;padding:.6rem .9rem}}
    .tab-pane[hidden]{{display:none!important}}

    /* ── Transcript rows ── */
    .tr-row{{
      display:flex;align-items:baseline;gap:.75rem;padding:.55rem .55rem;margin-bottom:2px;
      cursor:pointer;border-radius:8px;border-left:3px solid transparent;transition:all .18s ease;
    }}
    .tr-row:hover{{background:rgba(16,185,129,.06)}}
    .tr-row.active{{background:rgba(16,185,129,.1);border-left-color:var(--mint2)}}
    .tr-time{{font-size:.74rem;color:var(--mu);font-family:'JetBrains Mono',monospace;white-space:nowrap;min-width:32px}}
    .tr-row.active .tr-time{{color:var(--mint2)}}
    .tr-text{{font-size:.84rem;color:var(--tx);line-height:1.5}}
    .tr-empty{{text-align:center;color:var(--mu);padding:2rem;font-size:.83rem}}

    /* ── Scene rows ── */
    .scene-row{{
      border:1px solid var(--bd);border-radius:11px;padding:.8rem .95rem;
      background:var(--sur2);cursor:pointer;margin-bottom:.55rem;
      transition:all .18s ease;position:relative;
    }}
    .scene-row:hover{{border-color:var(--bd2);background:var(--sur);transform:translateY(-1px);box-shadow:0 3px 12px rgba(0,0,0,.22)}}
    .scene-row.active{{border-color:var(--bd2);border-left:3px solid var(--mint2);background:rgba(16,185,129,.08)}}
    .scene-hdr{{display:flex;justify-content:space-between;align-items:center;margin-bottom:.45rem}}
    .scene-id{{font-size:.62rem;text-transform:uppercase;letter-spacing:.1em;color:var(--mu);font-weight:700;font-family:'Plus Jakarta Sans',sans-serif}}
    .scene-ts{{font-size:.72rem;color:var(--lime);font-family:'JetBrains Mono',monospace;font-weight:600}}
    .scene-thumbs{{display:flex;gap:.3rem;margin-bottom:.5rem;overflow-x:auto}}
    .scene-thumbs img{{height:52px;border-radius:5px;border:1px solid var(--bd);flex-shrink:0}}
    .scene-speech{{font-size:.78rem;color:#c7f9e5;padding:.38rem .65rem;background:rgba(16,185,129,.08);border-radius:6px;margin-bottom:.4rem;border-left:2px solid var(--mint2);line-height:1.5}}
    .scene-visual{{font-size:.78rem;line-height:1.6;color:#cde4d9}}
    .clamp-text{{display:-webkit-box;-webkit-box-orient:vertical;-webkit-line-clamp:3;overflow:hidden;white-space:pre-wrap;overflow-wrap:anywhere}}
    .clamp-text.expanded{{display:block}}
    .more{{display:inline-block;margin-top:.25rem;background:none;border:0;color:var(--mint2);font:inherit;font-size:.7rem;font-weight:600;cursor:pointer}}

    /* ── Event rows ── */
    .ev-row{{
      display:flex;flex-direction:column;gap:.3rem;padding:.75rem .9rem;
      margin-bottom:.5rem;border:1px solid var(--bd);border-radius:10px;background:var(--sur2);
      cursor:pointer;transition:all .18s ease;font-size:.8rem;
    }}
    .ev-row:hover{{border-color:var(--bd2);background:var(--sur);transform:translateY(-1px)}}
    .ev-badge{{align-self:flex-start;padding:.18rem .48rem;border-radius:4px;font-size:.62rem;font-weight:700;letter-spacing:.05em;text-transform:uppercase;background:rgba(251,191,36,.14);color:var(--amber);border:1px solid rgba(251,191,36,.3)}}
    .ev-badge.audio-visual{{background:rgba(16,185,129,.14);color:var(--mint2);border-color:rgba(16,185,129,.3)}}
    .ev-label{{font-weight:600;color:var(--tx)}}
    .ev-time{{font-size:.7rem;color:var(--lime);font-family:'JetBrains Mono',monospace}}
    .ev-score{{font-size:.7rem;color:var(--mu);font-family:'JetBrains Mono',monospace}}
    .ev-note{{padding:.6rem .8rem;margin-bottom:.5rem;background:rgba(251,191,36,.07);border:1px solid rgba(251,191,36,.22);border-radius:8px;color:var(--amber);font-size:.74rem}}

    /* ── Timeline dock (bottom) ── */
    .timeline-dock{{
      flex-shrink:0;background:var(--sur);border-top:1px solid var(--bd);
      padding:.6rem 1.2rem .65rem;
    }}
    .tl-header{{display:flex;align-items:center;justify-content:space-between;margin-bottom:.4rem}}
    .tl-title{{font-size:.73rem;font-weight:700;color:var(--tx);font-family:'Plus Jakarta Sans',sans-serif}}
    .tl-legend{{display:flex;gap:1rem;align-items:center}}
    .leg{{display:flex;align-items:center;gap:.3rem;font-size:.67rem;color:var(--mu)}}
    .leg-dot{{width:7px;height:7px;border-radius:2px}}
    .leg-dot.speech{{background:var(--mint2)}}
    .leg-dot.sound{{background:var(--amber)}}
    .leg-dot.match{{background:var(--cyan)}}
    .tl-ruler{{position:relative;height:16px;margin-bottom:.25rem}}
    .tl-tick{{position:absolute;font-size:.6rem;color:var(--mu);font-family:'JetBrains Mono',monospace;transform:translateX(-50%)}}
    .tl-lane{{display:grid;grid-template-columns:64px 1fr;align-items:center;gap:.5rem;margin-bottom:.25rem}}
    .tl-lname{{font-size:.62rem;color:var(--mu);white-space:nowrap;font-weight:500;text-align:right}}
    .tl-track{{position:relative;height:12px;background:#040d08;border:1px solid var(--bd);border-radius:3px;overflow:visible}}
    .tl-block{{
      position:absolute;top:1px;height:9px;border-radius:2px;min-width:3px;cursor:pointer;
      border:0;padding:0;font-size:0;transition:filter .15s,transform .15s;
    }}
    .tl-block:hover{{filter:brightness(1.3);transform:scaleY(1.25);z-index:5}}
    .tl-block.speech{{background:var(--mint2)}}
    .tl-block.sound{{background:var(--amber)}}
    .tl-block.match{{background:var(--cyan)}}
    .tl-playhead{{position:absolute;z-index:10;top:-4px;bottom:-4px;width:2px;background:#fff;box-shadow:0 0 7px rgba(255,255,255,.85);pointer-events:none;border-radius:1px}}

    /* Responsive */
    @media(max-width:740px){{
      html,body{{height:auto;overflow:auto}}
      .main{{grid-template-columns:1fr;overflow:visible}}
      .vid-col{{height:56vw;min-height:220px}}
      .panel-col{{height:55vh;min-height:260px}}
    }}
  </style>
</head>
<body>
  <!-- Top bar -->
  <div class="topbar">
    <div class="tb-left">
      <div class="logo-small">
        <div class="logo-mark"><span></span><span></span><span></span></div>
        Eavesdropper
      </div>
      <div class="tb-divider"></div>
      <div>
        <div class="tb-file">{html.escape(fname)}</div>
        <div class="tb-meta">{fmt_time(dur)}, {res}, {n_scenes} scenes</div>
      </div>
    </div>
    <div class="tb-right">
      <a href="/api/job/{job_id}/subtitles.srt" class="dl-btn" download>SRT</a>
      <a href="/api/job/{job_id}/subtitles.vtt" class="dl-btn" download>VTT</a>
      <a href="/api/job/{job_id}/data.json" class="dl-btn" download>JSON</a>
      <a href="/" class="dl-btn new">New video</a>
    </div>
  </div>

  <!-- Main: video + panel -->
  <div class="main">
    <!-- Video column -->
    <div class="vid-col">
      <div class="vid-wrap">
        <video id="player" controls preload="metadata">
          <source src="/video/{job_id}">
          <track kind="subtitles" srclang="en" default src="/api/job/{job_id}/subtitles.vtt">
        </video>
      </div>
    </div>

    <!-- Panel column -->
    <div class="panel-col">
      <div class="tabbar">
        <button class="tab-btn active" data-tab="transcript">Transcript <span class="tab-count">{n_cues}</span></button>
        <button class="tab-btn" data-tab="scenes">Scenes <span class="tab-count">{n_scenes}</span></button>
        <button class="tab-btn" data-tab="events">Events <span class="tab-count">{n_events}</span></button>
      </div>
      <div class="search-wrap">
        <input class="search-box" id="panel-search" type="search" placeholder="Search the transcript and scenes">
      </div>
      <div class="panel-scroll">
        <section class="tab-pane" id="tab-transcript">{transcript_rows}</section>
        <section class="tab-pane" id="tab-scenes" hidden>{scenes_html}</section>
        <section class="tab-pane" id="tab-events" hidden>{events_html}</section>
      </div>
    </div>
  </div>

  <!-- Timeline dock -->
  <div class="timeline-dock">
    <div class="tl-header">
      <span class="tl-title">Timeline</span>
      <div class="tl-legend">
        <span class="leg"><span class="leg-dot speech"></span>Speech</span>
        <span class="leg"><span class="leg-dot sound"></span>Heard only</span>
        <span class="leg"><span class="leg-dot match"></span>Heard and seen</span>
      </div>
    </div>
    <!-- Time ruler injected by JS -->
    <div class="tl-ruler" id="tl-ruler"></div>
    <div class="tl-lane"><span class="tl-lname">Speech</span><div class="tl-track" id="tl-speech"></div></div>
    <div class="tl-lane"><span class="tl-lname">Sound</span><div class="tl-track" id="tl-sound"></div></div>
    <div class="tl-lane"><span class="tl-lname">Match</span><div class="tl-track" id="tl-match"></div></div>
  </div>

  <script>
    const TL = {timeline_data};
    const DUR = Math.max({float(dur or 0)}, 1);
    const player = document.getElementById('player');

    // ── Seek helper ──
    function seekTo(t, el) {{
      player.currentTime = t; player.play();
    }}

    // ── Tab switching ──
    document.querySelectorAll('.tab-btn').forEach(btn => btn.addEventListener('click', () => {{
      document.querySelectorAll('.tab-btn').forEach(b => b.classList.toggle('active', b === btn));
      document.querySelectorAll('.tab-pane').forEach(p => p.hidden = (p.id !== 'tab-' + btn.dataset.tab));
      applySearch();
    }}));

    // ── Search ──
    function applySearch() {{
      const q = document.getElementById('panel-search').value.toLowerCase();
      document.querySelectorAll('.tr-row').forEach(r => r.hidden = !!(q && !r.querySelector('.tr-text').textContent.toLowerCase().includes(q)));
      document.querySelectorAll('.scene-row').forEach(r => r.hidden = !!(q && !r.dataset.search.includes(q)));
    }}
    document.getElementById('panel-search').addEventListener('input', applySearch);

    // ── Highlight active row on timeupdate ──
    player.addEventListener('timeupdate', () => {{
      const ct = player.currentTime;
      // transcript
      let best = null, bd = Infinity;
      document.querySelectorAll('.tr-row').forEach(r => {{
        const t = parseFloat(r.dataset.t);
        if (!isNaN(t) && t <= ct) {{ const d = ct-t; if (d<bd){{bd=d;best=r;}} }}
      }});
      document.querySelectorAll('.tr-row.active').forEach(r => r.classList.remove('active'));
      if (best) {{ best.classList.add('active'); best.scrollIntoView({{behavior:'smooth',block:'nearest'}}); }}
      // scenes
      let bestScene = null, bds = Infinity;
      document.querySelectorAll('.scene-row').forEach(r => {{
        const t = parseFloat(r.dataset.t);
        if (!isNaN(t) && t <= ct) {{ const d = ct-t; if (d<bds){{bds=d;bestScene=r;}} }}
      }});
      document.querySelectorAll('.scene-row.active').forEach(r => r.classList.remove('active'));
      if (bestScene) bestScene.classList.add('active');
      // playhead
      const pct = Math.min(100, Math.max(0, ct/DUR*100)) + '%';
      document.querySelectorAll('.tl-playhead').forEach(ph => ph.style.left = pct);
    }});

    // ── Show more / less ──
    function toggleMore(btn, e) {{
      e.stopPropagation();
      const t = btn.previousElementSibling;
      const exp = t.classList.toggle('expanded');
      btn.textContent = exp ? 'Show less' : 'Show more';
    }}

    // ── Timeline rendering ──
    function buildTrack(trackId, items, kind, getStart, getEnd, getLabel) {{
      const track = document.getElementById(trackId);
      if (!track) return;
      track.innerHTML = '';
      (items || []).forEach(item => {{
        const s = Math.max(0, getStart(item));
        const e = Math.max(s, getEnd(item));
        const block = document.createElement('button');
        block.type = 'button';
        block.className = 'tl-block ' + kind;
        block.style.left = (s/DUR*100) + '%';
        block.style.width = Math.max(.4, (e-s)/DUR*100) + '%';
        block.title = getLabel(item);
        block.onclick = () => seekTo(s, block);
        track.appendChild(block);
      }});
      const ph = document.createElement('div');
      ph.className = 'tl-playhead';
      track.appendChild(ph);
    }}

    // Speech lane: subtitle cues
    buildTrack('tl-speech', TL.speech, 'speech', x=>x.start, x=>x.end, x=>x.text||'Speech');
    // Sound lane: audio-only events
    buildTrack('tl-sound', TL.events.filter(x=>x.type!=='audio-visual'), 'sound', x=>x.start, x=>x.end, x=>x.label||'Sound');
    // Match lane: audio-visual events
    buildTrack('tl-match', TL.events.filter(x=>x.type==='audio-visual'), 'match', x=>x.start, x=>x.end, x=>x.label||'A/V match');

    // ── Time ruler ──
    (function buildRuler() {{
      const ruler = document.getElementById('tl-ruler');
      const step = DUR <= 30 ? 2 : DUR <= 120 ? 10 : DUR <= 600 ? 30 : 60;
      for (let t = 0; t <= DUR; t += step) {{
        const tick = document.createElement('span');
        tick.className = 'tl-tick';
        tick.style.left = (t/DUR*100) + '%';
        tick.textContent = t < 3600 ? new Date(t*1000).toISOString().substr(14,5) : new Date(t*1000).toISOString().substr(11,8);
        ruler.appendChild(tick);
      }}
    }})();
  </script>
</body>
</html>""")


@app.get("/video/{job_id}")
def serve_video(job_id: str):
    """Stream the uploaded video. FileResponse handles HTTP Range requests."""
    job_dir = UPLOAD_DIR / job_id
    if job_id not in JOBS or not job_dir.is_dir():
        return Response(status_code=404)
    for f in job_dir.iterdir():
        if f.is_file() and f.suffix.lower() in VIDEO_EXTENSIONS:
            return FileResponse(f, media_type=mimetypes.guess_type(f.name)[0] or "video/mp4")
    return Response(status_code=404)


@app.get("/frame/{job_id}/{filename}")
def serve_frame(job_id: str, filename: str):
    """Serve one extracted frame. Only generated frame names are accepted."""
    if job_id not in JOBS or not re.fullmatch(r"frame_[0-9]+\.jpg", filename):
        return Response(status_code=404)
    p = UPLOAD_DIR / job_id / "work" / "frames" / filename
    return FileResponse(p) if p.is_file() else Response(status_code=404)


@app.get("/live", response_class=HTMLResponse)
def live_page():
    """Render the live camera page."""
    page = (Path(__file__).parent / "static" / "live.html").read_text(encoding="utf-8")
    languages = "".join(f'<option value="{code}">{name.title()}</option>'
                        for code, name in sorted(live_routes.LANGUAGES.items(), key=lambda item: item[1]))
    return HTMLResponse(page.replace("<!--FONTS-->", FONT_LINK).replace("/*THEME*/", THEME_CSS)
                        .replace("<!--LANGUAGES-->", languages))


@app.get("/setup", response_class=HTMLResponse)
async def setup():
    return HTMLResponse(f"""<!DOCTYPE html>
<html lang="en"><head><meta charset="utf-8">
<title>Setup – Eavesdropper</title>
{FONT_LINK}
<style>
  {THEME_CSS}
  body{{
    background-image:radial-gradient(ellipse 65% 50% at 20% 0%,rgba(16,185,129,.12),transparent),
                     radial-gradient(ellipse 50% 40% at 85% 95%,rgba(163,230,53,.06),transparent)
  }}
  .p{{max-width:720px;margin:0 auto;padding:3rem 1.5rem}}
  h1{{font-family:'Plus Jakarta Sans',sans-serif;font-size:2.2rem;font-weight:800;margin-bottom:.5rem;
    background:linear-gradient(135deg,var(--mint2),var(--lime));-webkit-background-clip:text;-webkit-text-fill-color:transparent}}
  .sub{{color:var(--mu);margin-bottom:2.5rem;font-size:.92rem}}
  h2{{font-family:'Plus Jakarta Sans',sans-serif;font-size:1rem;font-weight:700;margin:2rem 0 .65rem;color:var(--mint2)}}
  pre{{background:var(--sur2);border:1px solid var(--bd);border-radius:10px;padding:1rem 1.2rem;
    font-family:'JetBrains Mono',monospace;font-size:.82rem;color:var(--lime);overflow-x:auto;margin-bottom:.85rem;
    box-shadow:0 4px 16px rgba(0,0,0,.3)}}
  p{{color:var(--mu);font-size:.88rem;line-height:1.65;margin-bottom:.65rem}}
  a{{color:var(--mint2);font-weight:600}}
  .back{{display:inline-flex;align-items:center;gap:.4rem;font-size:.8rem;font-weight:600;color:var(--mint2);
    text-decoration:none;background:transparent;border:1px solid var(--bd2);
    border-radius:8px;padding:.32rem .75rem;margin-bottom:2rem;transition:all .2s ease}}
  .back:hover{{border-color:var(--mint);background:rgba(16,185,129,.12);color:var(--tx);transform:translateY(-1px)}}
</style></head>
<body><div class="p">
  <a href="/" class="back">← Back to app</a>
  <h1>Setup Guide</h1>
  <p class="sub">Install the required tools for video captioning on Windows.</p>

  <h2>1. ffmpeg (required for frame & audio extraction)</h2>
  <p>Download from <a href="https://www.gyan.dev/ffmpeg/builds/" target="_blank">gyan.dev/ffmpeg/builds</a> and add the <code>bin</code> folder to your system PATH. Or use winget:</p>
  <pre>winget install ffmpeg</pre>

  <h2>2. openai-whisper (audio transcription)</h2>
  <pre>pip install openai-whisper</pre>
  <p>If you get PyTorch errors:</p>
  <pre>pip install torch --index-url https://download.pytorch.org/whl/cpu
pip install openai-whisper</pre>

  <h2>3. Ollama + vision model (optional – enables visual captions)</h2>
  <p>Download from <a href="https://ollama.com/download" target="_blank">ollama.com/download</a>, install, then pull the model:</p>
  <pre>ollama pull qwen3-vl:4b</pre>

  <h2>4. Restart the app</h2>
  <pre>python app.py</pre>
  <p>The status indicators on the home page will turn green for each installed component.</p>
</div></body></html>""")


if __name__ == "__main__":
    import argparse
    p = argparse.ArgumentParser(description="Eavesdropper Web App")
    p.add_argument("--port", type=int, default=8400)
    p.add_argument("--host", default="127.0.0.1",
                   help="Interface to bind. 0.0.0.0 lets other devices on your network connect.")
    p.add_argument("--max-upload-mb", type=int, default=MAX_UPLOAD_MB, help="Largest accepted upload in MB")
    p.add_argument("--alert-webhook", default=live_routes.WEBHOOK,
                   help="URL that receives camera alerts, e.g. https://ntfy.sh/<topic> or a Discord webhook")
    args = p.parse_args()
    live_routes.WEBHOOK = args.alert_webhook
    MAX_UPLOAD_MB = args.max_upload_mb
    sys.stdout.reconfigure(encoding='utf-8', errors='replace')
    print(f"\nEavesdropper")
    print(f"   http://localhost:{args.port}\n")
    uvicorn.run(app, host=args.host, port=args.port, log_level="warning",
                timeout_graceful_shutdown=2)  # an open live view would otherwise block Ctrl+C
