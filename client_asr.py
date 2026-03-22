#!/usr/bin/env python3
"""
Simple ASR client for Qwen3-ASR API server.

Usage:
    python client_asr.py asr_example.wav
    python client_asr.py asr_example.wav --format verbose_json
    python client_asr.py asr_example.wav --language ja
    python client_asr.py asr_example.wav --format srt -o subtitles.srt
"""

import argparse
import json
import sys
import time
from pathlib import Path

import httpx


def main():
    parser = argparse.ArgumentParser(description="Qwen3-ASR API client")
    parser.add_argument("file", help="Audio file to transcribe")
    parser.add_argument("--server", default="http://localhost:10000", help="Server URL")
    parser.add_argument("--format", default="verbose_json",
                        choices=["json", "text", "verbose_json", "srt", "vtt"])
    parser.add_argument("--language", default=None, help="Language hint (e.g. ja, en, zh)")
    parser.add_argument("--timestamps", nargs="*", default=["word", "segment"],
                        help="Timestamp granularities (word, segment)")
    parser.add_argument("-o", "--output", default=None, help="Save result to file")
    args = parser.parse_args()

    base_url = args.server.rstrip("/")
    audio_path = Path(args.file)

    if not audio_path.exists():
        print(f"File not found: {audio_path}", file=sys.stderr)
        sys.exit(1)

    # Health check
    try:
        r = httpx.get(f"{base_url}/health", timeout=5)
        r.raise_for_status()
        print(f"Server: {r.json()}")
    except Exception as e:
        print(f"Server not reachable: {e}", file=sys.stderr)
        sys.exit(1)

    # Build multipart request
    audio_bytes = audio_path.read_bytes()
    fields = [
        ("file", (audio_path.name, audio_bytes, "audio/wav")),
        ("model", (None, "qwen3-asr", "text/plain")),
        ("response_format", (None, args.format, "text/plain")),
    ]
    if args.language:
        fields.append(("language", (None, args.language, "text/plain")))
    if args.timestamps and args.format == "verbose_json":
        for g in args.timestamps:
            fields.append(("timestamp_granularities[]", (None, g, "text/plain")))

    # Transcribe
    print(f"Transcribing: {audio_path.name} ({len(audio_bytes) / 1024:.1f} KB)")
    t0 = time.perf_counter()
    r = httpx.post(f"{base_url}/v1/audio/transcriptions", files=fields, timeout=300)
    elapsed = time.perf_counter() - t0

    if r.status_code != 200:
        print(f"Error {r.status_code}: {r.text}", file=sys.stderr)
        sys.exit(1)

    # Display result
    print(f"Done in {elapsed:.2f}s\n")

    if args.format in ("text", "srt", "vtt"):
        result_text = r.text
        print(result_text)
    else:
        result = r.json()
        print(f"Text: {result.get('text', '')}")
        if "language" in result:
            print(f"Language: {result['language']}")
        if "duration" in result:
            print(f"Duration: {result['duration']}s")
        if "words" in result:
            print(f"\nWord timestamps ({len(result['words'])}):")
            for w in result["words"]:
                print(f"  {w['start']:6.2f}s - {w['end']:6.2f}s  {w['word']}")
        if "segments" in result and "words" not in result:
            print(f"\nSegments ({len(result['segments'])}):")
            for s in result["segments"]:
                print(f"  {s['start']:6.2f}s - {s['end']:6.2f}s  {s['text']}")
        result_text = json.dumps(result, ensure_ascii=False, indent=2)

    # Save to file
    if args.output:
        Path(args.output).write_text(result_text, encoding="utf-8")
        print(f"\nSaved: {args.output}")


if __name__ == "__main__":
    main()
