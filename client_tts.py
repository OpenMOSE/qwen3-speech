#!/usr/bin/env python3
"""
Simple TTS client for Qwen3-TTS API server.

Usage:
    python client_tts.py "こんにちは、世界！"
    python client_tts.py "Hello, world!" --voice-design "A warm female voice, calm and clear."
    python client_tts.py "Hello!" --format mp3 --output hello.mp3
    python client_tts.py --server http://localhost:10500 "テスト"
"""

import argparse
import sys
import time

import httpx


def main():
    parser = argparse.ArgumentParser(description="Qwen3-TTS API client")
    parser.add_argument("text", help="Text to synthesize")
    parser.add_argument("--server", default="http://localhost:10500", help="Server URL")
    parser.add_argument("--voice-design", dest="instruct", help="Voice design instruct text")
    parser.add_argument("--voice", help="Registered voice ID")
    parser.add_argument("--format", default="wav", choices=["wav", "mp3", "flac", "opus", "pcm"])
    parser.add_argument("--language", default=None, help="Language (e.g. zh, en, ja)")
    parser.add_argument("--output", "-o", default=None, help="Output file path (default: output.<format>)")
    args = parser.parse_args()

    base_url = args.server.rstrip("/")
    output_path = args.output or f"output.{args.format}"

    # Build request body
    body = {
        "model": "voice-design",
        "input": args.text,
        "response_format": args.format,
    }
    if args.language:
        body["language"] = args.language
    if args.voice:
        body["voice"] = args.voice
    elif args.instruct:
        body["instruct"] = args.instruct
    else:
        body["instruct"] = "A natural female voice, clear and calm."

    # Health check
    try:
        r = httpx.get(f"{base_url}/health", timeout=5)
        r.raise_for_status()
        print(f"Server: {r.json()}")
    except Exception as e:
        print(f"Server not reachable: {e}", file=sys.stderr)
        sys.exit(1)

    # Generate speech
    print(f"Generating: \"{args.text}\"")
    t0 = time.perf_counter()
    r = httpx.post(f"{base_url}/v1/audio/speech", json=body, timeout=120)
    elapsed = time.perf_counter() - t0

    if r.status_code != 200:
        print(f"Error {r.status_code}: {r.text}", file=sys.stderr)
        sys.exit(1)

    with open(output_path, "wb") as f:
        f.write(r.content)

    size_kb = len(r.content) / 1024
    print(f"Saved: {output_path} ({size_kb:.1f} KB, {elapsed:.2f}s)")


if __name__ == "__main__":
    main()
