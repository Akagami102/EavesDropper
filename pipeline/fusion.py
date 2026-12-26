"""Multimodal stream fusion and audio-visual temporal correlation."""

from pipeline.visual import visual_check


def merge_streams(
    vision_results: list[dict],
    audio_segments: list[dict],
    frames: list[dict],
    duration: float,
) -> list[dict]:
    """Fuse vision captions and transcribed speech into sequential time-aligned video segments."""
    merged = []
    if vision_results:
        for idx, vr in enumerate(vision_results):
            ts_s, ts_e = vr["timestamp_start"], vr["timestamp_end"]
            # A scene lasts until the next one starts, so speech in that gap belongs to it.
            if idx + 1 < len(vision_results):
                ts_e = max(ts_e, vision_results[idx + 1]["timestamp_start"])
            else:
                ts_e = max(ts_e, duration)
            speech_text = " ".join(
                a["text"] for a in audio_segments
                if a["end"] > ts_s and a["start"] < ts_e
            )
            merged.append({
                "timestamp_start": ts_s,
                "timestamp_end": ts_e,
                "visual": vr.get("description", ""),
                "speech": speech_text,
                "frame_paths": vr.get("frame_paths", []),
            })
    elif audio_segments:
        for aseg in audio_segments:
            fp_list = [
                f["path"] for f in frames
                if aseg["start"] - 0.5 <= f["timestamp"] <= aseg["end"] + 0.5
            ]
            merged.append({
                "timestamp_start": aseg["start"],
                "timestamp_end": aseg["end"],
                "visual": "",
                "speech": aseg["text"],
                "frame_paths": fp_list[:4],
            })

    # Chain segment boundaries so each segment ends when the next begins
    if merged:
        for idx in range(len(merged)):
            if idx + 1 < len(merged):
                merged[idx]["timestamp_end"] = merged[idx + 1]["timestamp_start"]
            else:
                merged[idx]["timestamp_end"] = max(merged[idx]["timestamp_start"], duration)

    return merged


def correlate_audio_visual(events: list[dict], frames: list[dict]) -> list[dict]:
    """Correlate audio event detections with visual frames to assign audio-visual vs audio-only status."""
    return visual_check(events, frames)

