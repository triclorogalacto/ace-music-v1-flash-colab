#!/usr/bin/env python3
"""Minimal client for the local ACE-Music-V1-Flash HTTP API.

Requires the `acemusic` service to be running (e.g. `acemusic service start`).
"""

from __future__ import annotations

import argparse
import json
import pathlib
import sys
import time
import urllib.error
import urllib.request


def api_call(base_url: str, path: str, body: dict | None = None) -> dict:
    url = base_url.rstrip("/") + path
    data = None if body is None else json.dumps(body).encode("utf-8")
    headers = {"Content-Type": "application/json"} if data is not None else {}
    req = urllib.request.Request(url, data=data, headers=headers)
    with urllib.request.urlopen(req) as resp:
        return json.load(resp)


def wait_for_service(base_url: str, timeout: int = 300) -> dict:
    deadline = time.time() + timeout
    while time.time() < deadline:
        try:
            info = api_call(base_url, "/api/info")
            if info.get("readiness") == "ready":
                return info
            print(f"Service readiness: {info.get('readiness')} ...", flush=True)
        except (urllib.error.URLError, ConnectionError):
            print("Waiting for acemusic service ...", flush=True)
        time.sleep(3)
    raise TimeoutError(f"Service at {base_url} did not become ready within {timeout}s")


def generate_song(
    base_url: str,
    caption: str,
    output_path: pathlib.Path,
    lyrics: str = "",
    duration: float | None = None,
    seed: int | None = None,
    abc: bool = False,
) -> pathlib.Path:
    payload: dict = {"caption": caption, "abc": abc}
    if lyrics.strip():
        payload["lyrics"] = lyrics
    if duration is not None and duration > 0:
        payload["duration"] = duration
    if seed is not None and seed >= 0:
        payload["seed"] = seed

    song = api_call(base_url, "/api/sessions", payload)
    session_id = song["id"]
    print(f"Started session: {session_id} (status: {song.get('status')})", flush=True)

    seen = 0
    while True:
        page = api_call(base_url, f"/api/sessions/{session_id}/events?since={seen}")
        for event in page.get("events", []):
            seen = max(seen, event.get("seq", seen))
            if event.get("event") == "audio":
                secs = event.get("end", 0) / 48000.0
                print(f"  Generated {secs:.1f}s of audio ...", flush=True)
        status = page.get("status")
        if status in ("complete", "stopped", "failed", "paused"):
            print(f"Finished with status: {status}", flush=True)
            if status != "complete":
                raise RuntimeError(f"Generation ended with status={status!r}")
            break
        time.sleep(1.5)

    output_path.parent.mkdir(parents=True, exist_ok=True)
    audio_url = f"{base_url.rstrip('/')}/api/sessions/{session_id}/flac"
    with urllib.request.urlopen(audio_url) as resp:
        output_path.write_bytes(resp.read())

    print(f"Saved audio to: {output_path}", flush=True)
    return output_path


def main() -> int:
    parser = argparse.ArgumentParser(description="Generate a song via ACE-Music-V1-Flash HTTP API.")
    parser.add_argument("--api", default="http://127.0.0.1:23765", help="Base URL of acemusic service")
    parser.add_argument("--caption", required=True, help="Song description / style prompt")
    parser.add_argument("--lyrics", default="", help="Optional inline lyrics")
    parser.add_argument("--lyrics-file", type=pathlib.Path, help="Optional UTF-8 file containing lyrics")
    parser.add_argument("--duration", type=float, default=None, help="Target duration in seconds (0.08-600)")
    parser.add_argument("--seed", type=int, default=-1, help="Sampling seed (-1 for random)")
    parser.add_argument("--abc", action="store_true", help="Write ABC score before music tokens")
    parser.add_argument("-o", "--output", type=pathlib.Path, default=pathlib.Path("outputs/song.flac"))
    args = parser.parse_args()

    lyrics = args.lyrics
    if args.lyrics_file:
        lyrics = args.lyrics_file.read_text(encoding="utf-8")

    try:
        wait_for_service(args.api)
        generate_song(
            base_url=args.api,
            caption=args.caption,
            output_path=args.output,
            lyrics=lyrics,
            duration=args.duration,
            seed=args.seed if args.seed >= 0 else None,
            abc=args.abc,
        )
    except Exception as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
