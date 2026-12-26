"""Visual captioning with Ollama vision models and grounding verification with CLIP."""

import base64
import json
import re
import urllib.error
import urllib.request
from PIL import Image
import torch
from transformers import CLIPModel, CLIPProcessor

CLIP_MODEL = "openai/clip-vit-base-patch32"
AV_THRESHOLD = 0.4
CLIP_BATCH = 16            # frames held in memory at once during the CLIP check
MAX_CAPTION_FAILURES = 3   # stop calling Ollama after this many failures in a row
OLLAMA_URL = "http://localhost:11434"

LABEL_PROMPT_MAP = {
    "Speech": "a person talking to the camera",
    "Music": "a person playing a musical instrument",
    "Singing": "a person singing",
}

DISTRACTORS = [
    "an empty room",
    "a landscape",
    "text on a screen",
    "a person sitting silently",
    "something else",
]

_clip_model = None
_clip_processor = None


def get_clip():
    """Lazily load and return the CLIP model and processor in evaluation mode."""
    global _clip_model, _clip_processor
    if _clip_model is None:
        _clip_processor = CLIPProcessor.from_pretrained(CLIP_MODEL)
        _clip_model = CLIPModel.from_pretrained(CLIP_MODEL)
        _clip_model.eval()
    return _clip_model, _clip_processor


def get_label_prompt(label: str) -> str:
    """Map an audio event label to its corresponding visual prompt."""
    if not label:
        return "a photo of an object"
    if label in LABEL_PROMPT_MAP:
        return LABEL_PROMPT_MAP[label]
    for key, prompt in LABEL_PROMPT_MAP.items():
        if key.lower() == label.lower():
            return prompt
    return f"a photo of {label}"


def encode_image(path: str) -> str:
    """Return an image file as base64 text for Ollama."""
    with open(path, "rb") as image:
        return base64.b64encode(image.read()).decode()


def ask_ollama(payload: bytes) -> str:
    """Send one generate request to Ollama and return the response text."""
    req = urllib.request.Request(
        f"{OLLAMA_URL}/api/generate", data=payload, headers={"Content-Type": "application/json"},
    )
    try:
        with urllib.request.urlopen(req, timeout=180) as resp:
            return json.loads(resp.read()).get("response", "").strip()
    except urllib.error.HTTPError as exc:
        # Ollama explains the problem in the body, e.g. "model 'x' not found".
        detail = exc.read().decode("utf-8", "replace")
        try:
            detail = json.loads(detail)["error"]
        except (ValueError, KeyError, TypeError):
            pass
        raise RuntimeError(f"Ollama error {exc.code}: {detail}") from exc
    except urllib.error.URLError as exc:
        raise RuntimeError(f"Could not reach Ollama at {OLLAMA_URL}: {exc.reason}") from exc


def describe_frames(
    frames: list[dict],
    audio_segments: list[dict],
    model_name: str = "qwen3-vl:4b",
    batch_size: int = 4,
    progress_callback=None,
    error_callback=None,
) -> list[dict]:
    """Generate visual scene captions for frame batches using an Ollama vision model.

    Raises if the first caption fails, since that means Ollama or the model is
    unavailable. Later failures leave that scene's description empty and are
    reported through ``error_callback``.
    """
    prompt = "Describe what is happening in this frame in 1-2 sentences: people, objects, actions."
    total = len(frames)
    vision_results = []
    failures = 0

    def get_speech(ts: float) -> str:
        return " ".join(s["text"] for s in audio_segments if s["end"] >= ts - 10 and s["start"] <= ts + 10)

    for i in range(0, total, batch_size):
        batch = frames[i:i + batch_size]
        ts_start, ts_end = batch[0]["timestamp"], batch[-1]["timestamp"]
        speech = get_speech(ts_start)
        fp_dict = batch[len(batch) // 2]

        full_prompt = (f'The speaker is saying: "{speech[:300]}"\n\n{prompt}') if speech else prompt

        payload = json.dumps({
            "model": model_name,
            "prompt": full_prompt,
            "images": [encode_image(fp_dict["path"])],
            "stream": False,
            "think": False,
            "options": {"num_predict": 300, "repeat_penalty": 1.3},
        }).encode()

        fn = i + 1
        if progress_callback:
            progress_callback(fn, total, fp_dict["timestamp"])

        text = ""
        if failures < MAX_CAPTION_FAILURES:
            try:
                text = ask_ollama(payload)
                failures = 0
            except Exception as exc:
                if not vision_results:
                    raise
                failures += 1
                if error_callback:
                    error_callback(exc)
        text = re.sub(
            r"^(?:So,?\s+)?(?:let's\s+(?:see|look|analyze)[.,]?\s*)+",
            "",
            text,
            flags=re.IGNORECASE,
        ).strip()

        vision_results.append({
            "timestamp_start": ts_start,
            "timestamp_end": ts_end,
            "frame_paths": [f["path"] for f in batch],
            "description": text,
        })
    return vision_results


def visual_check(events: list[dict], frames: list[dict]) -> list[dict]:
    """Verify visual presence of audio events across frame spans using CLIP."""
    if not events:
        return []

    model, processor = get_clip()
    results = []

    for event in events:
        label = event.get("label", "")
        target_prompt = get_label_prompt(label)
        candidate_prompts = [target_prompt] + DISTRACTORS

        audio_score = float(event.get("audio_score", event.get("score", 0.0)))
        span_frames = [
            frame for frame in frames
            if event["start"] <= frame["timestamp"] <= event["end"]
        ]

        if not span_frames:
            results.append({
                **event,
                "audio_score": round(audio_score, 3),
                "score": round(audio_score, 3),
                "visual_score": 0.0,
                "type": "audio-only",
            })
            continue

        # Long events can span thousands of frames, so never load them all at once.
        target_total = 0.0
        for i in range(0, len(span_frames), CLIP_BATCH):
            images = []
            for frame in span_frames[i:i + CLIP_BATCH]:
                with Image.open(frame["path"]) as image:
                    images.append(image.convert("RGB"))
            inputs = processor(text=candidate_prompts, images=images, return_tensors="pt", padding=True)
            with torch.no_grad():
                probabilities = model(**inputs).logits_per_image.softmax(dim=1)
            target_total += float(probabilities[:, 0].sum().item())

        mean_probability = target_total / len(span_frames)
        event_type = "audio-visual" if mean_probability >= AV_THRESHOLD else "audio-only"

        results.append({
            **event,
            "audio_score": round(audio_score, 3),
            "score": round(audio_score, 3),
            "visual_score": round(mean_probability, 3),
            "type": event_type,
        })
    return results

