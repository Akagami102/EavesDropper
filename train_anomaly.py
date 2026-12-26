#!/usr/bin/env python3
"""Train an optional suspicious-activity classifier on your own footage.

Live monitoring uses the vision model when it is available and falls back to this.

Expects one folder per class, with normal footage in a folder whose name starts
with "Normal" (the UCF-Crime layout works as is):

    data/Normal/*.mp4  data/Stealing/*.mp4  data/Fighting/*.mp4 ...

Videos are cut into 10-second windows, matching the clips scored in live use, and a
linear layer scores each window's mean CLIP embedding. Videos are only labelled as a
whole, so this is multiple-instance learning: the loss uses each video's most
suspicious windows. Results are measured on held-out videos.

Use normal and suspicious footage from the SAME cameras. If they come from different
places, the classifier learns to recognise the place, and the held-out results look
excellent while it misses real incidents. Training on UCF-Crime does exactly that.
"""

import argparse
import hashlib
import json
import random
import tempfile
from pathlib import Path

import torch

from pipeline.anomaly import HEAD_PATH, NORMAL, embed_images, window_logits
from pipeline.frames import extract_frames
from pipeline.visual import CLIP_MODEL

WINDOW_SECONDS = 10
VIDEO_EXTENSIONS = {".mp4", ".mov", ".mkv", ".avi", ".webm"}


def find_videos(root: Path) -> dict[str, list[Path]]:
    """Map each class name to its videos, merging Normal* folders."""
    classes: dict[str, list[Path]] = {}
    for folder in sorted(p for p in root.iterdir() if p.is_dir()):
        name = NORMAL if folder.name.lower().startswith("normal") else folder.name.lower()
        videos = sorted(p for p in folder.rglob("*") if p.suffix.lower() in VIDEO_EXTENSIONS)
        if videos:
            classes.setdefault(name, []).extend(videos)
    return classes


def embed_video(path: Path, cache: Path, fps: float) -> torch.Tensor:
    """Return one mean embedding per 10-second window, cached until the file changes."""
    stat = path.stat()
    key = hashlib.sha256(f"{path.resolve()}|{stat.st_size}|{stat.st_mtime_ns}|{fps}|{WINDOW_SECONDS}|{CLIP_MODEL}".encode()).hexdigest()
    cached = cache / f"{key[:32]}.pt"
    if cached.exists():
        return torch.load(cached, weights_only=True)
    with tempfile.TemporaryDirectory(prefix="eavesdropper-train-") as temp:
        frames = extract_frames(str(path), Path(temp), fps=fps)
        if not frames:
            raise ValueError("no frames")
        embeddings = embed_images([frame["path"] for frame in frames])
    size = max(1, round(fps * WINDOW_SECONDS))
    windows = torch.stack([part.mean(dim=0) for part in embeddings.split(size)])
    torch.save(windows, cached)
    return windows


def split(items: list[dict], seed: int, test_names: set[str]):
    """Split whole videos within each class, so no video spans two sets.

    Uses the given test list when there is one, otherwise holds out 15% for testing.
    Another 15% of the rest is kept for choosing the epoch and threshold.
    """
    rng, train, validation, test = random.Random(seed), [], [], []
    for label in sorted({item["label"] for item in items}):
        group = [item for item in items if item["label"] == label]
        rng.shuffle(group)
        if test_names:
            test += [item for item in group if item["name"] in test_names]
            group = [item for item in group if item["name"] not in test_names]
        else:
            held = max(1, round(len(group) * 0.15))
            test, group = test + group[:held], group[held:]
        held = max(1, round(len(group) * 0.15))
        validation, train = validation + group[:held], train + group[held:]
    return train, validation, test


def suspicion(logits: torch.Tensor) -> torch.Tensor:
    """Probability that each window is anything other than normal."""
    return 1 - logits.softmax(dim=1)[:, 0]


TOP_FRACTION = 1 / 8


def video_logits(weight, bias, items: list[dict], fraction: float = TOP_FRACTION) -> torch.Tensor:
    """Average the logits of each video's most suspicious windows (at least one)."""
    rows = []
    for item in items:
        logits = window_logits(item["windows"], weight, bias)
        top = suspicion(logits.detach()).topk(max(1, int(len(logits) * fraction))).indices
        rows.append(logits[top].mean(dim=0))
    return torch.stack(rows)


def fit(train, validation, class_count: int, epochs: int, seed: int):
    """Train a class-balanced linear head, keeping the epoch with the best validation loss."""
    torch.manual_seed(seed)
    dim = train[0]["windows"].shape[-1]
    weight = (torch.randn(class_count, dim) * 0.01).requires_grad_()
    bias = torch.zeros(class_count, requires_grad=True)
    y, y_val = (torch.tensor([item["label"] for item in part]) for part in (train, validation))
    counts = torch.bincount(y, minlength=class_count).float()
    loss_fn = torch.nn.CrossEntropyLoss(weight=counts.sum() / (class_count * counts))
    optimiser = torch.optim.AdamW([weight, bias], lr=1e-3, weight_decay=0.1)
    best = (float("inf"), None, None)
    warmup = epochs // 2
    for epoch in range(epochs):
        # Start from whole videos and narrow down. An untrained layer would otherwise
        # pick windows at random and memorise them.
        fraction = max(TOP_FRACTION, 1 - (1 - TOP_FRACTION) * epoch / max(1, warmup))
        order = torch.randperm(len(train)).tolist()
        for i in range(0, len(order), 32):
            batch = order[i:i + 32]
            optimiser.zero_grad()
            loss_fn(video_logits(weight, bias, [train[j] for j in batch], fraction), y[batch]).backward()
            optimiser.step()
        with torch.no_grad():
            loss = float(loss_fn(video_logits(weight, bias, validation), y_val))
        if loss < best[0]:
            best = (loss, weight.detach().clone(), bias.detach().clone())
    return best[1], best[2]


def auc(scores: torch.Tensor, positive: torch.Tensor) -> float:
    """Area under the ROC curve: how often a suspicious clip outranks a normal one."""
    a, b = scores[positive], scores[~positive]
    difference = a[:, None] - b[None, :]
    return float((difference > 0).float().mean() + 0.5 * (difference == 0).float().mean())


def window_scores(weight, bias, items: list[dict]) -> list[torch.Tensor]:
    """Suspicion of every window, per video."""
    return [suspicion(window_logits(item["windows"], weight, bias)) for item in items]


def pick_threshold(normal_scores: torch.Tensor, alarms_per_hour: float) -> float:
    """Return the lowest threshold that keeps normal footage within the false-alarm target."""
    ranked = normal_scores.sort(descending=True).values
    allowed = int(alarms_per_hour * len(ranked) * WINDOW_SECONDS / 3600)
    return min(0.999, float(ranked[min(allowed, len(ranked) - 1)]) + 1e-4)


def evaluate(scores: list[torch.Tensor], labels: list[int], classes: list[str], threshold: float) -> dict:
    """Measure what a user would see: incidents caught, and false alarms per hour."""
    y = torch.tensor(labels)
    peak = torch.stack([s.max() for s in scores])
    caught = peak >= threshold
    normal = torch.cat([s for s, label in zip(scores, labels) if label == 0])
    return {
        "videos": len(labels),
        "normal_hours": round(len(normal) * WINDOW_SECONDS / 3600, 2),
        "video_auc": round(auc(peak, y != 0), 3),
        "incidents_caught": round(float(caught[y != 0].float().mean()), 3),
        "false_alarms_per_hour": round(float((normal >= threshold).float().mean()) * 3600 / WINDOW_SECONDS, 2),
        "caught_by_class": {name: f"{int(caught[y == i].sum())}/{int((y == i).sum())}"
                            for i, name in enumerate(classes) if i and (y == i).any()},
    }


def main():
    parser = argparse.ArgumentParser(description="Train the suspicious-activity classifier.")
    parser.add_argument("folder", type=Path, help="Dataset folder with one subfolder per class")
    parser.add_argument("--fps", type=float, default=1.0, help="Frames per second to sample")
    parser.add_argument("--epochs", type=int, default=60)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--false-alarms-per-hour", type=float, default=2.0,
                        help="False alarms tolerated on normal validation footage; sets the threshold")
    parser.add_argument("--test-list", type=Path,
                        help="Text file of video file names to hold out for testing, one per line")
    parser.add_argument("--output", type=Path, default=HEAD_PATH)
    args = parser.parse_args()

    videos = find_videos(args.folder)
    if NORMAL not in videos or len(videos) < 2:
        parser.error('Need a folder starting with "Normal" and at least one other class folder.')
    classes = [NORMAL] + [name for name in videos if name != NORMAL]

    cache = args.output.parent / "embeddings"
    cache.mkdir(parents=True, exist_ok=True)
    items, total = [], sum(map(len, videos.values()))
    for label, name in enumerate(classes):
        for path in videos[name]:
            try:
                items.append({"name": path.name, "label": label, "windows": embed_video(path, cache, args.fps)})
            except Exception as exc:
                print(f"Skipping {path}: {exc}")
            print(f"\rEmbedded {len(items)}/{total}", end="", flush=True)
    print()
    for label, name in enumerate(classes):
        count = sum(item["label"] == label for item in items)
        if count < 5:
            parser.error(f'Class "{name}" has {count} usable videos; at least 5 are needed.')

    test_names = set(args.test_list.read_text(encoding="utf-8").split()) if args.test_list else set()
    train, validation, test = split(items, args.seed, test_names)
    if not {0} < {item["label"] for item in test}:
        parser.error("The test set needs both normal and suspicious videos.")
    weight, bias = fit(train, validation, len(classes), args.epochs, args.seed)
    normal = torch.cat(window_scores(weight, bias, [item for item in validation if item["label"] == 0]))
    threshold = pick_threshold(normal, args.false_alarms_per_hour)
    metrics = evaluate(window_scores(weight, bias, test), [item["label"] for item in test], classes, threshold)

    torch.save({"weight": weight, "bias": bias, "classes": classes, "threshold": threshold,
                "clip_model": CLIP_MODEL}, args.output)
    args.output.with_suffix(".json").write_text(
        json.dumps({"threshold": threshold, "classes": classes, "test": metrics}, indent=2), encoding="utf-8")
    print(json.dumps(metrics, indent=2))
    print("These numbers only mean something if every class was filmed by the same cameras.")
    print(f"Saved {args.output}. Restart the app to use it.")


if __name__ == "__main__":
    main()
