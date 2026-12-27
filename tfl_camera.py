"""Play each new clip from a London street camera on the live monitoring page.

Transport for London publishes a clip of about 10 seconds per camera every few minutes.
Start app.py first, then run this next to it. Stop it with Ctrl+C.

    python tfl_camera.py                        Piccadilly Circus
    python tfl_camera.py --find "oxford st"     list cameras and their ids
    python tfl_camera.py --camera 00001.08858   another camera

Powered by TfL Open Data. Contains OS data (c) Crown copyright and database rights 2016
and Geomni UK Map data (c) and database rights [2019].
Licence: https://tfl.gov.uk/corporate/terms-and-conditions/transport-data-service
"""

import argparse
import json
import re
import subprocess
import sys
import tempfile
import time
import urllib.error
import urllib.request
from pathlib import Path

API = "https://api.tfl.gov.uk/Place"
CLIPS = "https://s3-eu-west-1.amazonaws.com/jamcams.tfl.gov.uk"
POLL_SECONDS = 30
MIN_SECONDS = 3         # TfL serves a one-second placeholder while a camera is unavailable


def fetch(url: str, headers: dict | None = None, data: dict | None = None):
    """Return (body, headers). Sends JSON when data is given."""
    body = None if data is None else json.dumps(data).encode()
    headers = {"User-Agent": "Eavesdropper", **(headers or {})}
    if body is not None:
        headers["Content-Type"] = "application/json"
    with urllib.request.urlopen(urllib.request.Request(url, data=body, headers=headers), timeout=30) as response:
        return response.read(), response.headers


def find_cameras(text: str):
    for camera in json.loads(fetch(f"{API}/Type/JamCam")[0]):
        if text.lower() in camera["commonName"].lower():
            print(camera["id"].removeprefix("JamCams_"), camera["commonName"])


def new_clip(camera: str, etag: str) -> tuple[bytes, str] | None:
    """Download the camera's clip, or return None if it has not changed."""
    try:
        body, headers = fetch(f"{CLIPS}/{camera}.mp4", {"If-None-Match": etag} if etag else {})
        return body, headers["ETag"]
    except urllib.error.HTTPError as exc:
        if exc.code == 304:
            return None
        raise


def duration(path: Path) -> float:
    result = subprocess.run(["ffprobe", "-v", "error", "-show_entries", "format=duration", "-of", "csv=p=0",
                             str(path)], capture_output=True, text=True, stdin=subprocess.DEVNULL)
    try:
        return float(result.stdout)
    except ValueError:
        return 0.0


def play(app: str, name: str, path: Path, vision: str) -> str:
    """Play a clip on the live page and wait until it is analysed. Returns the camera's id."""
    started = json.loads(fetch(f"{app}/api/live", data={"name": name, "source": str(path), "vision": vision})[0])
    while True:
        cameras = json.loads(fetch(f"{app}/api/live")[0])["cameras"]
        status = next(c for c in cameras if c["id"] == started["id"])
        if status["status"] in ("stopped", "error"):
            break
        time.sleep(1)
    problem = status.get("error") or status.get("warning")
    print(f"  analysed{': ' + problem if problem else ''}", flush=True)
    return started["id"]


def watch(args, name: str, folder: Path):
    path, etag, played = folder / "clip.mp4", "", 0
    while not args.clips or played < args.clips:
        try:
            clip = new_clip(args.camera, etag)
        except OSError as exc:      # a network problem; the camera may be back at the next try
            print(f"{time.strftime('%H:%M:%S')} could not fetch the clip: {exc}", flush=True)
            clip = None
        if clip:
            body, etag = clip
            path.write_bytes(body)
            if duration(path) < MIN_SECONDS:
                print(f"{time.strftime('%H:%M:%S')} camera unavailable, waiting", flush=True)
            else:
                print(f"{time.strftime('%H:%M:%S')} new clip", flush=True)
                play(args.app, name, path, args.vision)
                played += 1
                continue
        time.sleep(POLL_SECONDS)


def main():
    parser = argparse.ArgumentParser(description="Play new TfL street camera clips on the live page")
    parser.add_argument("--camera", default="00001.07450", help="TfL camera id, see --find")
    parser.add_argument("--find", metavar="TEXT", help="list cameras whose name contains TEXT, then exit")
    parser.add_argument("--vision", default="describe", choices=["off", "detect", "describe"])
    parser.add_argument("--clips", type=int, default=0, help="stop after this many clips (default: never)")
    parser.add_argument("--app", default="http://localhost:8400", help="address of the running app")
    args = parser.parse_args()
    if args.find:
        return find_cameras(args.find)
    if not re.fullmatch(r"\d{5}\.\d{5}", args.camera):
        sys.exit("Camera ids look like 00001.07450. Use --find to look one up.")

    try:
        fetch(f"{args.app}/api/live")
    except OSError:
        sys.exit(f"The app is not running at {args.app}. Start it first: python app.py")
    try:
        name = json.loads(fetch(f"{API}/JamCams_{args.camera}")[0])["commonName"]
    except urllib.error.HTTPError as exc:
        sys.exit(f"TfL has no camera {args.camera}." if exc.code == 404 else f"TfL answered with an error: {exc}")
    except OSError as exc:
        sys.exit(f"Cannot reach TfL: {exc}")

    print(f"Watching {name}. Powered by TfL Open Data. Ctrl+C to stop.", flush=True)
    with tempfile.TemporaryDirectory(prefix="eavesdropper-tfl-", ignore_cleanup_errors=True) as folder:
        try:
            watch(args, name, Path(folder))
        except KeyboardInterrupt:
            print("Stopped.")
        except urllib.error.HTTPError as exc:
            sys.exit(f"The app refused the clip: {exc.read().decode('utf-8', 'replace')}")
        except OSError as exc:
            sys.exit(f"Lost contact with the app: {exc}")


if __name__ == "__main__":
    main()
