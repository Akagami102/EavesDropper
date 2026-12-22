"""Visual captioning with Ollama vision models and grounding verification with CLIP."""

import base64
import json
import re
import time
import urllib.request
from PIL import Image
import torch
from transformers import CLIPModel, CLIPProcessor

CLIP_MODEL = "openai/clip-vit-base-patch32"
AV_THRESHOLD = 0.4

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


def describe_frames(
    frames: list[dict],
    audio_segments: list[dict],
    model_name: str = "qwen3-vl:4b",
    batch_size: int = 4,
    progress_callback=None,
) -> list[dict]:
    """Generate visual scene captions for frame batches using an Ollama vision model."""
    prompt = "Describe what is happening in this frame in 1-2 sentences: people, objects, actions."
    total = len(frames)
    vision_results = []

    def get_speech(ts: float) -> str:
        return " ".join(s["text"] for s in audio_segments if s["end"] >= ts - 10 and s["start"] <= ts + 10)

    for i in range(0, total, batch_size):
        batch = frames[i:i + batch_size]
        ts_start, ts_end = batch[0]["timestamp"], batch[-1]["timestamp"]
        speech = get_speech(ts_start)
        descriptions = []
        fp_dict = batch[len(batch) // 2]

        full_prompt = (f'The speaker is saying: "{speech[:300]}"\n\n{prompt}') if speech else prompt
        with open(fp_dict["path"], "rb") as imgf:
            img_b64 = base64.b64encode(imgf.read()).decode()

        payload = json.dumps({
            "model": model_name,
            "prompt": full_prompt,
            "images": [img_b64],
            "stream": False,
            "think": False,
            "options": {"num_predict": 300, "repeat_penalty": 1.3},
        }).encode()

        fn = i + 1
        if progress_callback:
            progress_callback(fn, total, fp_dict["timestamp"])

        req = urllib.request.Request(
            "http://localhost:11434/api/generate",
            data=payload,
            headers={"Content-Type": "application/json"},
        )
        t1 = time.time()
        with urllib.request.urlopen(req, timeout=180) as resp:
            r = json.loads(resp.read())
        text = r.get("response", "").strip()
        text = re.sub(
            r"^(?:So,?\s+)?(?:let's\s+(?:see|look|analyze)[.,]?\s*)+",
            "",
            text,
            flags=re.IGNORECASE,
        ).strip()
        descriptions.append(text)

        combined = " | ".join(descriptions) if len(descriptions) > 1 else (descriptions[0] if descriptions else "")
        vision_results.append({
            "timestamp_start": ts_start,
            "timestamp_end": ts_end,
            "frame_paths": [f["path"] for f in batch],
            "description": combined,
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

        images = []
        for frame in span_frames:
            with Image.open(frame["path"]) as image:
                images.append(image.convert("RGB"))

        inputs = processor(text=candidate_prompts, images=images, return_tensors="pt", padding=True)
        with torch.no_grad():
            probabilities = model(**inputs).logits_per_image.softmax(dim=1)

        mean_probability = float(probabilities[:, 0].mean().item())
        event_type = "audio-visual" if mean_probability >= AV_THRESHOLD else "audio-only"

        results.append({
            **event,
            "audio_score": round(audio_score, 3),
            "score": round(audio_score, 3),
            "visual_score": round(mean_probability, 3),
            "type": event_type,
        })
    return results

