import wave

import pytest
from conftest import SAMPLE

from pipeline import audio_events, frames, visual
from pipeline.fusion import merge_streams
from pipeline.subtitles import build_subtitles


def scene(start, end):
    return {"timestamp_start": start, "timestamp_end": end, "description": "x"}


def test_speech_between_scenes_is_kept_once():
    merged = merge_streams([scene(0, 0), scene(2, 2), scene(4, 4)],
                           [{"start": 0.7, "end": 1.3, "text": "gap"}, {"start": 5, "end": 5.5, "text": "tail"}], [], 6)
    assert [m["speech"] for m in merged] == ["gap", "", "tail"]
    assert [m["timestamp_end"] for m in merged] == [2, 4, 6]


def test_cues_follow_word_timestamps():
    first, second = ["aaaa"] * 16, ["bbbb"] * 4   # 16 words fill exactly two 42-character lines
    words = [{"word": " " + w, "start": i * 0.1, "end": i * 0.1 + 0.1} for i, w in enumerate(first)]
    words += [{"word": " " + w, "start": 8 + i * 0.1, "end": 8 + i * 0.1 + 0.1} for i, w in enumerate(second)]
    segment = {"start": 0, "end": 10, "text": " ".join(first + second), "words": words}
    _, _, cues = build_subtitles([segment])
    assert (cues[0]["start"], cues[0]["end"]) == (0, pytest.approx(1.6))
    assert (cues[1]["start"], cues[1]["end"]) == (8, pytest.approx(8.4))


def test_cues_fall_back_when_words_do_not_match():
    srt, vtt, cues = build_subtitles([{"start": 1, "end": 3, "text": "hello", "words": [{"word": "x", "start": 0, "end": 9}]}])
    assert cues == [{"start": 1, "end": 3, "text": "hello"}]
    assert "00:00:01,000 --> 00:00:03,000" in srt and vtt.startswith("WEBVTT")


@pytest.mark.parametrize("total,expected", [(0, []), (5, [0]), (20, [0]), (40, [0, 10, 20]), (45, [0, 10, 20, 25])])
def test_windows_cover_the_tail(total, expected):
    assert audio_events.window_starts(total, 20, 10) == expected


def test_event_merging(tmp_path, monkeypatch):
    path = tmp_path / "a.wav"
    with wave.open(str(path), "wb") as wav:
        wav.setnchannels(1); wav.setsampwidth(2); wav.setframerate(16000)
        wav.writeframes(b"\0\0" * 16000 * 6)
    labels = iter([[("Dog", .9)], [("Dog", .7)], [("Silence", .9)], [("Dog", .5)], [("Cat", .2)]])
    monkeypatch.setattr(audio_events, "get_audio_classifier", lambda: lambda _: [
        {"label": name, "score": score} for name, score in next(labels)])
    events = audio_events.detect_audio_events(str(path))
    assert [(e["label"], e["start"], e["end"], e["score"]) for e in events] == [("Dog", 0, 3, .8), ("Dog", 3, 5, .5)]


def make_frames(tmp_path, count):
    path = tmp_path / "f.jpg"
    path.write_bytes(b"jpg")
    return [{"path": str(path), "timestamp": float(i), "index": i} for i in range(count)]


def test_captions_survive_a_late_failure_but_not_an_early_one(tmp_path, monkeypatch):
    replies = iter(["one", RuntimeError("timeout"), "three"])

    def ask(_):
        reply = next(replies)
        if isinstance(reply, Exception):
            raise reply
        return {"response": reply}
    monkeypatch.setattr(visual, "ask_ollama", ask)
    errors = []
    result = visual.describe_frames(make_frames(tmp_path, 3), [], batch_size=1, error_callback=errors.append)
    assert [r["description"] for r in result] == ["one", "", "three"] and len(errors) == 1

    replies = iter([RuntimeError("offline")])
    with pytest.raises(RuntimeError, match="offline"):
        visual.describe_frames(make_frames(tmp_path, 3), [], batch_size=1)


def test_ffmpeg_extraction(tmp_path):
    meta = frames.extract_metadata(str(SAMPLE))
    assert meta["has_audio"] and meta["duration"] > 10
    assert len(frames.extract_frames(str(SAMPLE), tmp_path / "f", fps=1)) >= 10
    from PIL import Image
    with Image.open(tmp_path / "f" / "frame_000001.jpg") as image:
        assert image.width == min(1280, meta["width"])


def test_ffmpeg_errors_are_readable(tmp_path):
    bad = tmp_path / "bad.mp4"
    bad.write_bytes(b"nope")
    with pytest.raises(RuntimeError, match="ffprobe failed: .*Invalid data"):
        frames.extract_metadata(str(bad))
    audio = tmp_path / "a.wav"
    frames.extract_audio(str(SAMPLE), audio)
    with pytest.raises(ValueError, match="no video stream"):
        frames.extract_metadata(str(audio))
