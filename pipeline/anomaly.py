"""Suspicious-activity scoring for live footage from frames, sounds and speech."""

import json
import re
from pathlib import Path

import torch
from PIL import Image

from pipeline.visual import CLIP_BATCH, CLIP_MODEL, encode_image, get_clip, ask_ollama

HEAD_PATH = Path(__file__).resolve().parent.parent / "models" / "anomaly_head.pt"
ZERO_SHOT_THRESHOLD = 0.5
MOTION_THRESHOLD = 1.5     # mean grey-level change (0-255) that counts as movement
NORMAL = "normal"

# Used until a trained head exists. Each category's score is the sum over its prompts.
PROMPTS = {
    NORMAL: [
        "security camera footage of an empty place",
        "security camera footage of people walking normally",
        "security camera footage of people standing and talking",
        "security camera footage of a customer shopping in a store",
        "security camera footage of cars in normal traffic",
        "a person talking to the camera",
        "an ordinary everyday scene",
    ],
    "theft": [
        "security camera footage of a person stealing and hiding an item",
        "security camera footage of a thief snatching a bag",
    ],
    "robbery": ["security camera footage of an armed robber pointing a gun"],
    "break-in": ["security camera footage of a burglar in a mask forcing a door or window open"],
    "fighting": ["security camera footage of people fighting and punching each other"],
    "vandalism": ["security camera footage of a person smashing property"],
    "fire": ["security camera footage of flames and smoke from a fire"],
    "person down": ["security camera footage of an injured person collapsed on the ground"],
}

# AudioSet labels that matter on their own, wherever the camera is pointing.
SOUND_ALERTS = {
    "Gunshot, gunfire": "gunshot", "Machine gun": "gunshot", "Explosion": "explosion",
    "Screaming": "screaming", "Shatter": "breaking glass", "Smash, crash": "crash",
    "Fire alarm": "alarm", "Smoke detector, smoke alarm": "alarm", "Siren": "siren",
}

SPEECH_ALERT = re.compile(
    r"\b(help me|somebody help|call the (?:police|cops)|call 911|thief|stop him|stop her|"
    r"he has a gun|she has a gun|give me (?:the|your) money|hands up|i'?ll kill you)\b", re.IGNORECASE)

VERDICT_SCHEMA = {
    "type": "object",
    "properties": {
        "description": {"type": "string"},
        "suspicious": {"type": "boolean"},
        "category": {"type": "string", "enum": [name for name in PROMPTS if name != NORMAL] + ["other", "none"]},
        "reason": {"type": "string"},
    },
    "required": ["description", "suspicious", "category", "reason"],
}

_head = None
_text_features = None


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


def pool_top(frame_logits: torch.Tensor) -> torch.Tensor:
    """Average each class over its strongest eighth of frames.

    An incident usually fills only part of a clip, so a plain mean would dilute it.
    """
    return frame_logits.topk(max(1, len(frame_logits) // 8), dim=0).values.mean(dim=0)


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


def zero_shot_scores(embeddings: torch.Tensor) -> dict[str, float]:
    """Score a clip by comparing frames with the text prompts."""
    global _text_features
    model, processor = get_clip()
    if _text_features is None:
        prompts = [prompt for group in PROMPTS.values() for prompt in group]
        with torch.no_grad():
            features = model.get_text_features(**processor(text=prompts, return_tensors="pt", padding=True))
        _text_features = features / features.norm(dim=-1, keepdim=True)
    probabilities = (100 * embeddings @ _text_features.T).softmax(dim=1)
    grouped = torch.stack([part.sum(dim=1) for part in
                           probabilities.split([len(group) for group in PROMPTS.values()], dim=1)], dim=1)
    return dict(zip(PROMPTS, pool_top(grouped).tolist()))


def visual_candidate(frames: list[dict]) -> dict | None:
    """Return the most likely suspicious category if it passes the threshold."""
    if not frames:
        return None
    embeddings = embed_images([frame["path"] for frame in frames])
    head = load_head()
    scores = head_scores(head, embeddings) if head else zero_shot_scores(embeddings)
    threshold = head["threshold"] if head else ZERO_SHOT_THRESHOLD
    category = max((name for name in scores if name != NORMAL), key=scores.get)
    # The trained threshold applies to the total suspicious probability, as in training.
    score = 1 - scores[NORMAL] if head else scores[category]
    if score < threshold:
        return None
    return {"category": category, "source": "video", "score": round(score, 3),
            "reason": "Matched by the trained model" if head else "Matched by zero-shot CLIP"}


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


def motion_level(frames: list[dict]) -> float:
    """Return the largest mean grey-level change between neighbouring frames."""
    previous, level = None, 0.0
    for frame in frames:
        with Image.open(frame["path"]) as image:
            current = torch.frombuffer(bytearray(image.convert("L").resize((64, 36)).tobytes()), dtype=torch.uint8).float()
        if previous is not None:
            level = max(level, float((current - previous).abs().mean()))
        previous = current
    return level


def review_clip(frames: list[dict], speech: str, model_name: str) -> dict:
    """Ask the Ollama vision model to describe a clip and judge whether it is suspicious."""
    step = max(1, len(frames) // 4)
    chosen = frames[step // 2::step][:4]
    prompt = (
        "These frames are in time order from one security camera clip. Describe in detail what people do: "
        "appearance, actions, objects handled. Then decide whether it shows theft, robbery, a break-in, "
        "fighting, vandalism, fire, a person down or another danger. Ordinary activity is not suspicious; "
        "say suspicious only when it is visible in the frames."
    )
    if speech:
        prompt += f'\nSpeech heard in the clip: "{speech[:300]}"'
    reply = json.loads(ask_ollama(json.dumps({
        "model": model_name, "prompt": prompt, "images": [encode_image(f["path"]) for f in chosen],
        "stream": False, "think": False, "format": VERDICT_SCHEMA,
        "options": {"num_predict": 500, "temperature": 0},
    }).encode()))
    if not isinstance(reply.get("suspicious"), bool):
        raise ValueError("The vision model returned an unusable verdict.")
    return {key: reply.get(key, "") for key in VERDICT_SCHEMA["properties"]}


def combine_alerts(candidate: dict | None, verdict: dict | None, others: list[dict]) -> list[dict]:
    """Merge the detectors: the vision model may overrule video candidates, never sound or speech."""
    alerts = [{**alert, "verified": False} for alert in others]
    if verdict and verdict["suspicious"]:
        category = verdict["category"]
        if category in ("none", ""):
            category = candidate["category"] if candidate else "other"
        alerts.insert(0, {"category": category, "source": "video", "verified": True,
                          "score": candidate["score"] if candidate else None, "reason": verdict["reason"]})
    elif candidate and not verdict:
        alerts.insert(0, {**candidate, "verified": False})
    return alerts
