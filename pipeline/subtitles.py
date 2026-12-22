"""Subtitle cue building and time formatting utilities."""

import textwrap


def fmt_time(seconds: float) -> str:
    """Format seconds into MM:SS or HH:MM:SS string."""
    m, s = divmod(int(seconds), 60)
    h, m = divmod(m, 60)
    return f"{h:02d}:{m:02d}:{s:02d}" if h else f"{m:02d}:{s:02d}"


def fmt_subtitle_time(seconds: float, decimal_separator: str) -> str:
    """Format seconds into standard subtitle timestamp with millisecond precision."""
    milliseconds = max(0, round(seconds * 1000))
    hours, milliseconds = divmod(milliseconds, 3_600_000)
    minutes, milliseconds = divmod(milliseconds, 60_000)
    secs, milliseconds = divmod(milliseconds, 1_000)
    return f"{hours:02d}:{minutes:02d}:{secs:02d}{decimal_separator}{milliseconds:03d}"


def build_subtitles(segments: list) -> tuple[str, str, list]:
    """Generate SubRip (.srt) and WebVTT (.vtt) cues with character-proportional timing."""
    entries = []
    for segment in segments:
        speech = segment.get("text", "").strip()
        if not speech:
            continue
        lines = textwrap.wrap(speech, width=42, break_long_words=True, break_on_hyphens=False)
        cues = ["\n".join(lines[i:i + 2]) for i in range(0, len(lines), 2)]
        duration = max(0.0, segment["end"] - segment["start"])
        total_chars = sum(max(1, len(cue.replace("\n", ""))) for cue in cues)
        elapsed = 0.0
        for cue in cues:
            cue_chars = max(1, len(cue.replace("\n", "")))
            cue_duration = duration * (cue_chars / total_chars)
            start_t = segment["start"] + elapsed
            end_t = start_t + cue_duration
            entries.append((start_t, end_t, cue))
            elapsed += cue_duration

    srt_parts, vtt_parts = [], ["WEBVTT"]
    cues_list = []
    for index, (start, end, cue) in enumerate(entries, 1):
        srt_parts.append(f"{index}\n{fmt_subtitle_time(start, ',')} --> {fmt_subtitle_time(end, ',')}\n{cue}")
        vtt_parts.append(f"{fmt_subtitle_time(start, '.')} --> {fmt_subtitle_time(end, '.')}\n{cue}")
        cues_list.append({"start": start, "end": end, "text": cue})
    return (
        "\n\n".join(srt_parts) + ("\n" if srt_parts else ""),
        "\n\n".join(vtt_parts) + "\n",
        cues_list,
    )

