"""Suspicious-activity scoring for live footage from frames, sounds and speech."""

import base64
import io
import json
import math
import re
from pathlib import Path

import torch
from PIL import Image

from pipeline.visual import CLIP_BATCH, CLIP_MODEL, ask_ollama, get_clip

HEAD_PATH = Path(__file__).resolve().parent.parent / "models" / "anomaly_head.pt"
NORMAL = "normal"
CATEGORIES = ["theft", "shoplifting", "robbery", "break-in", "fighting", "shooting", "vandalism",
              "fire", "explosion", "accident", "person down", "other"]

# Movement: at least this share of a 64x36 thumbnail changed by more than this many grey levels.
MOTION_GREY, MOTION_SHARE = 12, 0.003

# How far the vision model must favour "Yes" over "No" (log-probability gap) to raise an alert.
SENSITIVITY = {"high": -2.0, "normal": 0.0, "low": 3.0}

# AudioSet labels that matter on their own, wherever the camera is pointing.
SOUND_ALERTS = {
    "Gunshot, gunfire": "gunshot", "Machine gun": "gunshot", "Explosion": "explosion",
    "Screaming": "screaming", "Shatter": "breaking glass", "Smash, crash": "crash",
    "Fire alarm": "alarm", "Smoke detector, smoke alarm": "alarm", "Siren": "siren",
}

SPEECH_ALERT = re.compile(
    r"\b(help me|somebody help|call the (?:police|cops)|call 911|thief|stop him|stop her|"
    r"he has a gun|she has a gun|give me (?:the|your) money|hands up|i'?ll kill you)\b", re.IGNORECASE)

SCREEN_PROMPT = (
    "This image is a grid of 6 frames from one 10-second security camera clip, in time order from left to "
    "right, then top to bottom. Does the clip show a crime, violence, theft, shoplifting, a break-in, "
    "vandalism, a fire, an explosion or an accident happening? Ordinary activity does not count. "
    "Answer Yes or No."
)
DESCRIBE_PROMPT = (
    "This image is a grid of 6 frames from one 10-second security camera clip, in time order from left to "
    "right, then top to bottom. Describe the scene in 2 or 3 sentences as one event, without mentioning the "
    "grid: who is there, what they look like, what they do and what they handle. Say only what is visible."
)

_head = None


def embed_images(paths: list[str]) -> torch.Tensor:
    """Return one normalised CLIP embedding per image."""
    model, processor = get_clip()
    parts = []
    for i in range(0, len(paths), CLIP_BATCH):
        images = []
        for path in paths[i:i + CLIP_BATCH]:
            with Image.open(path) as image:
                images.append(image.convert("RGB"))
        with torch.no_grad():
            features = model.get_image_features(**processor(images=images, return_tensors="pt"))
        parts.append(features / features.norm(dim=-1, keepdim=True))
    return torch.cat(parts)


def window_logits(windows: torch.Tensor, weight: torch.Tensor, bias: torch.Tensor) -> torch.Tensor:
    """Apply the linear head to mean clip embeddings, one row per clip."""
    # Embeddings are about unit length, so rescale to roughly unit variance per dimension.
    return windows * windows.shape[-1] ** 0.5 @ weight.T + bias


def head_scores(head: dict, embeddings: torch.Tensor) -> dict[str, float]:
    """Score a clip with a trained linear head."""
    logits = window_logits(embeddings.mean(dim=0, keepdim=True), head["weight"], head["bias"])
    return dict(zip(head["classes"], logits.softmax(dim=1)[0].tolist()))


def load_head(path: Path = HEAD_PATH) -> dict | None:
    """Load the head written by train_anomaly.py, if there is one."""
    global _head
    if _head is None and path.exists():
        head = torch.load(path, weights_only=True)
        if head["clip_model"] != CLIP_MODEL:
            raise ValueError(f"{path.name} was trained for {head['clip_model']}, not {CLIP_MODEL}. Retrain it.")
        _head = head
    return _head


def trained_alert(frames: list[dict]) -> dict | None:
    """Score a clip with the user's own trained classifier. Does nothing if there is none."""
    head = load_head()
    if head is None or not frames:
        return None
    scores = head_scores(head, embed_images([frame["path"] for frame in frames]))
    score = 1 - scores[NORMAL]
    if score < head["threshold"]:
        return None
    category = max((name for name in scores if name != NORMAL), key=scores.get)
    return {"category": category, "source": "video", "score": round(score, 3),
            "reason": "Matched by your trained classifier"}


def sound_alerts(events: list[dict]) -> list[dict]:
    """Turn alarming sound events into alerts, one per category."""
    best = {}
    for event in events:
        category = SOUND_ALERTS.get(event["label"])
        if category and event["score"] > best.get(category, {}).get("score", 0):
            best[category] = {"category": category, "source": "sound", "score": event["score"],
                              "reason": f"Heard: {event['label']}"}
    return list(best.values())


def speech_alerts(segments: list[dict]) -> list[dict]:
    """Flag speech containing distress or threat phrases."""
    for segment in segments:
        if SPEECH_ALERT.search(segment["text"]):
            return [{"category": "distress speech", "source": "speech", "score": None,
                     "reason": f'Said: "{segment["text"]}"'}]
    return []


def has_motion(frames: list[dict]) -> bool:
    """Tell whether anything moved, including a small figure in part of the picture."""
    previous = None
    for frame in frames:
        with Image.open(frame["path"]) as image:
            grey = image.convert("L").resize((64, 36), Image.Resampling.BOX).tobytes()
        current = torch.frombuffer(bytearray(grey), dtype=torch.uint8).float()
        if previous is not None and ((current - previous).abs() > MOTION_GREY).float().mean() >= MOTION_SHARE:
            return True
        previous = current
    return False


def frame_grid(frames: list[dict]) -> str:
    """Tile six evenly spaced frames into one base64 JPEG.

    Ollama spends about 1,000 tokens on every image, so separate frames would
    overflow its default 4,096-token context.
    """
    chosen = [frames[min(len(frames) - 1, int((i + 0.5) * len(frames) / 6))] for i in range(6)]
    sheet = None
    for i, frame in enumerate(chosen):
        with Image.open(frame["path"]) as image:
            tile = image.convert("RGB")
        if sheet is None:
            size = (426, max(1, round(426 * tile.height / tile.width)))
            sheet = Image.new("RGB", (size[0] * 3, size[1] * 2))
        sheet.paste(tile.resize(size), (i % 3 * size[0], i // 3 * size[1]))
    buffer = io.BytesIO()
    sheet.save(buffer, "JPEG", quality=90)
    return base64.b64encode(buffer.getvalue()).decode()


def screen_clip(grid: str, model_name: str) -> float:
    """Ask whether the clip shows an incident. Returns the log-probability gap between Yes and No."""
    reply = ask_ollama({
        "model": model_name, "prompt": SCREEN_PROMPT, "images": [grid], "stream": False, "think": False,
        "logprobs": True, "top_logprobs": 20, "options": {"num_predict": 1, "temperature": 0},
    })
    scores = {}
    for option in ((reply.get("logprobs") or [{}])[0].get("top_logprobs") or []):
        scores.setdefault(option["token"].strip().lower(), option["logprob"])
    if "yes" in scores or "no" in scores:
        return scores.get("yes", -20.0) - scores.get("no", -20.0)
    # Older Ollama versions return no probabilities, so only the answer itself is known.
    answer = reply.get("response", "").strip().lower()
    if answer not in ("yes", "no"):
        raise ValueError(f"{model_name} did not answer Yes or No. Try qwen3-vl:4b-instruct.")
    return 10.0 if answer == "yes" else -10.0


def describe_clip(grid: str, model_name: str, speech: str, suspicious: bool) -> dict:
    """Describe a clip and, when it was flagged, name the kind of incident."""
    fields = {"description": {"type": "string"}}
    prompt = DESCRIBE_PROMPT
    if speech:
        prompt += f'\nSpeech heard during the clip: "{speech[:300]}"'
    if suspicious:
        prompt += "\nThe clip was flagged as a possible incident. Also give the category that fits best."
        fields["category"] = {"type": "string", "enum": CATEGORIES}
    reply = ask_ollama({
        "model": model_name, "prompt": prompt, "images": [grid], "stream": False, "think": False,
        "format": {"type": "object", "properties": fields, "required": list(fields)},
        "options": {"num_predict": 400, "temperature": 0},
    })
    return json.loads(reply.get("response", ""))


def video_alert(margin: float, details: dict) -> dict:
    """Build the alert for a clip the vision model flagged."""
    return {"category": details.get("category", "other"), "source": "video",
            "score": round(1 / (1 + math.exp(-margin)), 3),
            "reason": details.get("description") or "Flagged by the vision model"}
