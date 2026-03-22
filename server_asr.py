#!/usr/bin/env python3
"""
OpenAI-compatible ASR server powered by Qwen3-ASR.

Architecture
────────────
  FastAPI (async, concurrent request intake)
      │
      ▼
  asyncio.Queue  ── job = (audio_bytes, params, Future)
      │
      ▼
  BatchProcessor (background asyncio task)
      ├─ collects up to MAX_BATCH_SIZE jobs within BATCH_TIMEOUT_SEC
      ├─ runs asr.transcribe() in a ThreadPoolExecutor (GIL-free for CUDA)
      └─ resolves each Future → response returned to caller

Run:
    python server_asr.py        # uses .env defaults
    uvicorn server_asr:app --host 0.0.0.0 --port 8000
"""

from __future__ import annotations

import asyncio
import base64
import io
import json as json_mod
import logging
import os
import time
import uuid
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from enum import Enum
from typing import Any, List, Optional, Tuple

import numpy as np
import soundfile as sf
import torch
import uvicorn
from dotenv import load_dotenv
from fastapi import FastAPI, File, Form, HTTPException, Request, UploadFile, WebSocket, WebSocketDisconnect
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import PlainTextResponse, JSONResponse
from starlette.websockets import WebSocketState

load_dotenv("asr.env")

# ── Configuration ──────────────────────────────────────────────────────────────

HOST = os.getenv("HOST", "0.0.0.0")
PORT = int(os.getenv("PORT", "8000"))
WORKERS = int(os.getenv("WORKERS", "1"))

ASR_MODEL_PATH = os.getenv("ASR_MODEL_PATH", "Qwen/Qwen3-ASR-1.7B")
FORCED_ALIGNER_PATH = os.getenv("FORCED_ALIGNER_PATH", "Qwen/Qwen3-ForcedAligner-0.6B")
DEVICE = os.getenv("DEVICE", "cuda:0")
DTYPE_STR = os.getenv("DTYPE", "bfloat16")
ATTN_IMPL = os.getenv("ATTN_IMPLEMENTATION", None)

MAX_INFERENCE_BATCH_SIZE = int(os.getenv("MAX_INFERENCE_BATCH_SIZE", "32"))
MAX_NEW_TOKENS = int(os.getenv("MAX_NEW_TOKENS", "256"))

MAX_BATCH_SIZE = int(os.getenv("MAX_BATCH_SIZE", "32"))
BATCH_TIMEOUT_SEC = float(os.getenv("BATCH_TIMEOUT_SEC", "0.1"))
MAX_CONCURRENT_BATCHES = int(os.getenv("MAX_CONCURRENT_BATCHES", "2"))

DTYPE_MAP = {
    "float16": torch.float16,
    "bfloat16": torch.bfloat16,
    "float32": torch.float32,
}

log = logging.getLogger("qwen3-asr-server")
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s  %(levelname)-8s  %(name)s  %(message)s",
)


# ── Response format enum ──────────────────────────────────────────────────────

class ResponseFormat(str, Enum):
    json = "json"
    text = "text"
    verbose_json = "verbose_json"
    srt = "srt"
    vtt = "vtt"


# ── Job dataclass ─────────────────────────────────────────────────────────────

@dataclass
class TranscriptionJob:
    audio_array: np.ndarray          # mono float32 @ 16 kHz
    language: Optional[str]
    prompt: Optional[str]
    response_format: ResponseFormat
    temperature: float
    timestamp_granularities: List[str]
    future: asyncio.Future
    created_at: float = field(default_factory=time.monotonic)


# ── Audio decoding helper ─────────────────────────────────────────────────────

SAMPLE_RATE = 16_000


def decode_upload_to_pcm16k(data: bytes) -> np.ndarray:
    """Decode arbitrary audio bytes (wav, mp3, webm, ogg, flac, ...) to mono float32 @ 16 kHz."""
    import librosa

    # Try soundfile first (fast, supports wav/flac/ogg)
    try:
        with io.BytesIO(data) as buf:
            audio, sr = sf.read(buf, dtype="float32", always_2d=False)
    except Exception:
        # Fallback: pydub (supports webm/opus, mp3, mp4 etc. via ffmpeg)
        from pydub import AudioSegment
        seg = AudioSegment.from_file(io.BytesIO(data))
        seg = seg.set_channels(1).set_frame_rate(SAMPLE_RATE).set_sample_width(2)
        samples = np.frombuffer(seg.raw_data, dtype=np.int16).astype(np.float32) / 32768.0
        return np.clip(samples, -1.0, 1.0)

    audio = np.asarray(audio, dtype=np.float32)
    if audio.ndim == 2:
        audio = np.mean(audio, axis=-1 if audio.shape[1] <= 8 else 0).astype(np.float32)

    if sr != SAMPLE_RATE:
        audio = librosa.resample(audio, orig_sr=sr, target_sr=SAMPLE_RATE).astype(np.float32)

    peak = float(np.max(np.abs(audio))) if audio.size else 0.0
    if peak > 1.0:
        audio = audio / peak
    return np.clip(audio, -1.0, 1.0)


# ── Response formatting ───────────────────────────────────────────────────────

def _fmt_ts(seconds: float) -> str:
    """Format seconds → HH:MM:SS,mmm (SRT style)."""
    h = int(seconds // 3600)
    m = int((seconds % 3600) // 60)
    s = int(seconds % 60)
    ms = int(round((seconds - int(seconds)) * 1000))
    return f"{h:02d}:{m:02d}:{s:02d},{ms:03d}"


def _fmt_ts_vtt(seconds: float) -> str:
    """Format seconds → HH:MM:SS.mmm (VTT style)."""
    h = int(seconds // 3600)
    m = int((seconds % 3600) // 60)
    s = int(seconds % 60)
    ms = int(round((seconds - int(seconds)) * 1000))
    return f"{h:02d}:{m:02d}:{s:02d}.{ms:03d}"


def build_response(
    job: TranscriptionJob,
    result: Any,
    audio_duration: float,
) -> Any:
    """Build response according to requested response_format."""
    fmt = job.response_format
    text = result.text
    language = result.language.lower() if result.language else ""

    if fmt == ResponseFormat.text:
        return PlainTextResponse(content=text, media_type="text/plain")

    if fmt == ResponseFormat.json:
        return JSONResponse(content={"text": text})

    if fmt == ResponseFormat.verbose_json:
        body: dict = {
            "task": "transcribe",
            "language": language,
            "duration": round(audio_duration, 2),
            "text": text,
        }

        granularities = job.timestamp_granularities or ["segment"]

        if "segment" in granularities:
            body["segments"] = _build_segments(result, audio_duration)

        if "word" in granularities and result.time_stamps is not None:
            body["words"] = _build_words(result)

        return JSONResponse(content=body)

    if fmt == ResponseFormat.srt:
        return PlainTextResponse(
            content=_build_srt(result, audio_duration),
            media_type="text/plain",
        )

    if fmt == ResponseFormat.vtt:
        return PlainTextResponse(
            content=_build_vtt(result, audio_duration),
            media_type="text/plain",
        )

    return JSONResponse(content={"text": text})


def _build_segments(result: Any, duration: float) -> list:
    """Build OpenAI-style segment list."""
    if result.time_stamps is not None and len(result.time_stamps) > 0:
        segments = []
        for i, ts in enumerate(result.time_stamps):
            segments.append({
                "id": i,
                "seek": 0,
                "start": round(ts.start_time, 2),
                "end": round(ts.end_time, 2),
                "text": ts.text,
                "tokens": [],
                "temperature": 0.0,
                "avg_logprob": 0.0,
                "compression_ratio": 1.0,
                "no_speech_prob": 0.0,
            })
        return segments
    # fallback: single segment spanning entire audio
    return [{
        "id": 0,
        "seek": 0,
        "start": 0.0,
        "end": round(duration, 2),
        "text": result.text,
        "tokens": [],
        "temperature": 0.0,
        "avg_logprob": 0.0,
        "compression_ratio": 1.0,
        "no_speech_prob": 0.0,
    }]


def _build_words(result: Any) -> list:
    """Build OpenAI-style word list from forced aligner timestamps."""
    if result.time_stamps is None:
        return []
    return [
        {"word": ts.text, "start": round(ts.start_time, 2), "end": round(ts.end_time, 2)}
        for ts in result.time_stamps
    ]


def _build_srt(result: Any, duration: float) -> str:
    segments = _build_segments(result, duration)
    lines = []
    for i, seg in enumerate(segments, 1):
        start = _fmt_ts(seg["start"])
        end = _fmt_ts(seg["end"])
        lines.append(f"{i}\n{start} --> {end}\n{seg['text']}\n")
    return "\n".join(lines)


def _build_vtt(result: Any, duration: float) -> str:
    segments = _build_segments(result, duration)
    lines = ["WEBVTT", ""]
    for seg in segments:
        start = _fmt_ts_vtt(seg["start"])
        end = _fmt_ts_vtt(seg["end"])
        lines.append(f"{start} --> {end}\n{seg['text']}")
    lines.append("")
    return "\n".join(lines)


# ── Batch processor ───────────────────────────────────────────────────────────

class BatchProcessor:
    """
    Continuously drains the job queue, groups jobs into batches,
    and runs inference in a thread pool so CUDA work doesn't block
    the event loop.
    """

    def __init__(self, asr_model: Any, loop: asyncio.AbstractEventLoop):
        self.asr = asr_model
        self.loop = loop
        self.queue: asyncio.Queue[TranscriptionJob] = asyncio.Queue()
        self._executor = ThreadPoolExecutor(max_workers=MAX_CONCURRENT_BATCHES)
        self._semaphore = asyncio.Semaphore(MAX_CONCURRENT_BATCHES)
        self._running = False

    async def start(self):
        self._running = True
        asyncio.create_task(self._collector_loop())
        log.info(
            "BatchProcessor started  max_batch=%d  timeout=%.3fs  concurrency=%d",
            MAX_BATCH_SIZE, BATCH_TIMEOUT_SEC, MAX_CONCURRENT_BATCHES,
        )

    async def stop(self):
        self._running = False
        self._executor.shutdown(wait=False)

    async def submit(self, job: TranscriptionJob):
        await self.queue.put(job)

    async def _collector_loop(self):
        """Main loop: collect batch → dispatch → repeat."""
        while self._running:
            batch: List[TranscriptionJob] = []
            try:
                # Block until at least one job arrives
                first = await self.queue.get()
                batch.append(first)

                # Collect more within the timeout window
                deadline = time.monotonic() + BATCH_TIMEOUT_SEC
                while len(batch) < MAX_BATCH_SIZE:
                    remaining = deadline - time.monotonic()
                    if remaining <= 0:
                        break
                    try:
                        job = await asyncio.wait_for(
                            self.queue.get(), timeout=remaining,
                        )
                        batch.append(job)
                    except asyncio.TimeoutError:
                        break

            except Exception as exc:
                log.exception("Collector error: %s", exc)
                continue

            if not batch:
                continue

            # Dispatch batch (respecting concurrency limit)
            await self._semaphore.acquire()
            asyncio.create_task(self._process_batch(batch))

    async def _process_batch(self, batch: List[TranscriptionJob]):
        """Run transcription for a batch in the thread pool, then resolve futures."""
        try:
            t0 = time.monotonic()
            log.info("Processing batch of %d jobs", len(batch))

            # Determine if any job needs timestamps
            needs_timestamps = any(
                (
                    job.response_format == ResponseFormat.verbose_json
                    and "word" in (job.timestamp_granularities or [])
                )
                or job.response_format in (ResponseFormat.srt, ResponseFormat.vtt)
                for job in batch
            )

            audios = [(job.audio_array, SAMPLE_RATE) for job in batch]
            languages = [job.language for job in batch]
            contexts = [job.prompt or "" for job in batch]

            results = await self.loop.run_in_executor(
                self._executor,
                self._sync_transcribe,
                audios, languages, contexts, needs_timestamps,
            )

            elapsed = time.monotonic() - t0
            log.info("Batch of %d done in %.3fs", len(batch), elapsed)

            for job, result in zip(batch, results):
                if not job.future.done():
                    duration = len(job.audio_array) / SAMPLE_RATE
                    job.future.set_result((result, duration))

        except Exception as exc:
            log.exception("Batch processing error: %s", exc)
            for job in batch:
                if not job.future.done():
                    job.future.set_exception(exc)
        finally:
            self._semaphore.release()

    def _sync_transcribe(
        self,
        audios: List[Tuple[np.ndarray, int]],
        languages: List[Optional[str]],
        contexts: List[str],
        return_time_stamps: bool,
    ) -> list:
        """Synchronous transcription call (runs in thread pool)."""
        return self.asr.transcribe(
            audio=audios,
            context=contexts,
            language=languages,
            return_time_stamps=return_time_stamps,
        )


# ── ISO-639-1 → Qwen language name mapping ───────────────────────────────────

ISO_TO_QWEN = {
    "zh": "Chinese", "en": "English", "yue": "Cantonese", "ar": "Arabic",
    "de": "German", "fr": "French", "es": "Spanish", "pt": "Portuguese",
    "id": "Indonesian", "it": "Italian", "ko": "Korean", "ru": "Russian",
    "th": "Thai", "vi": "Vietnamese", "ja": "Japanese", "tr": "Turkish",
    "hi": "Hindi", "ms": "Malay", "nl": "Dutch", "sv": "Swedish",
    "da": "Danish", "fi": "Finnish", "pl": "Polish", "cs": "Czech",
    "fil": "Filipino", "fa": "Persian", "el": "Greek", "ro": "Romanian",
    "hu": "Hungarian", "mk": "Macedonian",
}


def resolve_language(lang: Optional[str]) -> Optional[str]:
    """Convert ISO-639-1 code or full name to Qwen canonical name, or None."""
    if lang is None or lang.strip() == "":
        return None
    lang = lang.strip().lower()
    if lang in ISO_TO_QWEN:
        return ISO_TO_QWEN[lang]
    # Try matching by full name
    for qwen_name in ISO_TO_QWEN.values():
        if lang == qwen_name.lower():
            return qwen_name
    return None


# ── FastAPI application ───────────────────────────────────────────────────────

app = FastAPI(
    title="Qwen3-ASR OpenAI-Compatible Server",
    version="1.0.0",
    description="OpenAI-compatible /v1/audio/transcriptions endpoint powered by Qwen3-ASR",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

_processor: Optional[BatchProcessor] = None


@app.on_event("startup")
async def startup():
    global _processor
    log.info("Loading ASR model: %s", ASR_MODEL_PATH)

    dtype = DTYPE_MAP.get(DTYPE_STR, torch.bfloat16)
    model_kwargs: dict = dict(dtype=dtype, device_map=DEVICE)
    if ATTN_IMPL:
        model_kwargs["attn_implementation"] = ATTN_IMPL

    from qwen_asr import Qwen3ASRModel

    asr = Qwen3ASRModel.from_pretrained(
        ASR_MODEL_PATH,
        forced_aligner=FORCED_ALIGNER_PATH if FORCED_ALIGNER_PATH else None,
        forced_aligner_kwargs=dict(dtype=dtype, device_map=DEVICE) if FORCED_ALIGNER_PATH else None,
        max_inference_batch_size=MAX_INFERENCE_BATCH_SIZE,
        max_new_tokens=MAX_NEW_TOKENS,
        **model_kwargs,
    )
    log.info("Model loaded on %s (%s)", DEVICE, DTYPE_STR)

    loop = asyncio.get_running_loop()
    _processor = BatchProcessor(asr, loop)
    await _processor.start()


@app.on_event("shutdown")
async def shutdown():
    if _processor:
        await _processor.stop()


# ── Request body parsers ──────────────────────────────────────────────────────

def _decode_base64_audio(data_str: str) -> bytes:
    """Decode a base64 audio string, with or without data-URL prefix."""
    if data_str.startswith("data:"):
        # data:audio/wav;base64,UklGR...
        _, payload = data_str.split(",", 1)
        return base64.b64decode(payload)
    return base64.b64decode(data_str)


async def _parse_json_body(request: Request):
    """Parse JSON request body with base64-encoded audio."""
    try:
        body = await request.json()
    except Exception:
        raise HTTPException(status_code=400, detail="Invalid JSON body")

    file_data = body.get("file")
    if not file_data or not isinstance(file_data, str):
        raise HTTPException(status_code=400, detail="Missing 'file' field with base64 audio in JSON body")

    try:
        raw_bytes = _decode_base64_audio(file_data)
    except Exception as exc:
        raise HTTPException(status_code=400, detail=f"Failed to decode base64 audio: {exc}")

    language = body.get("language", None)
    prompt = body.get("prompt", None)
    response_format = body.get("response_format", "json")
    try:
        temperature = float(body.get("temperature", 0.0))
    except (TypeError, ValueError):
        temperature = 0.0
    timestamp_granularities = body.get("timestamp_granularities", [])
    if isinstance(timestamp_granularities, str):
        timestamp_granularities = [timestamp_granularities]

    return body, language, prompt, response_format, temperature, timestamp_granularities, raw_bytes


async def _parse_multipart_body(request: Request):
    """Parse multipart/form-data request body."""
    form = await request.form()

    file: Optional[UploadFile] = form.get("file")
    if file is None or not hasattr(file, "read"):
        raise HTTPException(status_code=400, detail="Missing required field: file")

    language = form.get("language", None)
    prompt = form.get("prompt", None)
    response_format = form.get("response_format", "json")
    try:
        temperature = float(form.get("temperature", 0.0))
    except (TypeError, ValueError):
        temperature = 0.0

    timestamp_granularities: List[str] = []
    for key, value in form.multi_items():
        if key in ("timestamp_granularities[]", "timestamp_granularities"):
            if isinstance(value, str) and value:
                timestamp_granularities.append(value)

    raw_bytes = await file.read()
    return language, prompt, response_format, temperature, timestamp_granularities, raw_bytes


# ── Endpoints ─────────────────────────────────────────────────────────────────

@app.post("/v1/audio/transcriptions")
async def create_transcription(request: Request):
    """
    OpenAI-compatible audio transcription endpoint.

    Accepts:
      - multipart/form-data  (standard OpenAI file upload)
      - application/json     (base64-encoded audio in request body)

    JSON body format:
      {
        "file": "data:audio/wav;base64,UklGR...",   // or raw base64 string
        "model": "qwen3-asr",
        "language": "ja",
        "response_format": "verbose_json",
        "timestamp_granularities": ["word", "segment"]
      }
    """
    if _processor is None:
        raise HTTPException(status_code=503, detail="Model not loaded yet")

    content_type = request.headers.get("content-type", "")

    if "application/json" in content_type:
        # ── JSON body with base64 audio ──
        body, language, prompt, response_format, temperature, timestamp_granularities, raw_bytes = (
            await _parse_json_body(request)
        )
    else:
        # ── Multipart form-data (standard OpenAI) ──
        language, prompt, response_format, temperature, timestamp_granularities, raw_bytes = (
            await _parse_multipart_body(request)
        )

    # Validate response_format
    try:
        fmt = ResponseFormat(response_format)
    except ValueError:
        raise HTTPException(
            status_code=400,
            detail=f"Invalid response_format: {response_format}. "
                   f"Must be one of: json, text, verbose_json, srt, vtt",
        )

    # Decode audio bytes to PCM
    try:
        if len(raw_bytes) == 0:
            raise HTTPException(status_code=400, detail="Empty audio data")
        audio_array = decode_upload_to_pcm16k(raw_bytes)
    except HTTPException:
        raise
    except Exception as exc:
        raise HTTPException(status_code=400, detail=f"Failed to decode audio: {exc}")

    resolved_lang = resolve_language(language)

    granularities = timestamp_granularities or ["segment"]

    loop = asyncio.get_running_loop()
    future: asyncio.Future = loop.create_future()

    job = TranscriptionJob(
        audio_array=audio_array,
        language=resolved_lang,
        prompt=prompt,
        response_format=fmt,
        temperature=temperature,
        timestamp_granularities=granularities,
        future=future,
    )

    await _processor.submit(job)

    # Await result (the batch processor will resolve our future)
    try:
        result, duration = await asyncio.wait_for(future, timeout=300.0)
    except asyncio.TimeoutError:
        raise HTTPException(status_code=504, detail="Transcription timed out")
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"Transcription failed: {exc}")

    return build_response(job, result, duration)


@app.get("/v1/models")
async def list_models():
    """List available models (OpenAI-compatible)."""
    return JSONResponse(content={
        "object": "list",
        "data": [
            {
                "id": "qwen3-asr",
                "object": "model",
                "created": 0,
                "owned_by": "local",
            }
        ],
    })


@app.get("/health")
async def health():
    return {"status": "ok", "model": ASR_MODEL_PATH}


# ── WebSocket streaming endpoint ─────────────────────────────────────────────

@app.websocket("/v1/audio/stream")
async def websocket_stream(ws: WebSocket):
    """
    Real-time streaming ASR over WebSocket.

    Protocol:
      Client → Server:
        - Binary message: raw audio bytes (WAV, webm/opus, etc.)
        - Text message JSON: {"command": "configure", "language": "ja", "accumulate": true}
        - Text message JSON: {"command": "reset"}  — clear accumulated audio

      Server → Client:
        - Text message JSON: {"text": "...", "language": "...", "latency": 0.5, "audio_sec": 12.3}
        - Text message JSON: {"error": "..."}
    """
    await ws.accept()

    if _processor is None:
        await ws.send_json({"error": "Model not loaded yet"})
        await ws.close()
        return

    language: Optional[str] = None
    accumulate: bool = True
    accumulated_pcm = np.zeros(0, dtype=np.float32)

    log.info("WebSocket stream connected")

    try:
        while True:
            message = await ws.receive()

            if message["type"] == "websocket.disconnect":
                break

            # Text message → configuration
            if "text" in message and message["text"]:
                try:
                    cmd = json_mod.loads(message["text"])
                    if cmd.get("command") == "configure":
                        lang_raw = cmd.get("language", None)
                        language = resolve_language(lang_raw) if lang_raw else None
                        accumulate = cmd.get("accumulate", True)
                        await ws.send_json({"status": "configured", "language": language, "accumulate": accumulate})
                    elif cmd.get("command") == "reset":
                        accumulated_pcm = np.zeros(0, dtype=np.float32)
                        await ws.send_json({"status": "reset"})
                    continue
                except (json_mod.JSONDecodeError, Exception):
                    pass

            # Binary message → audio data
            if "bytes" in message and message["bytes"]:
                audio_bytes = message["bytes"]
                try:
                    pcm = decode_upload_to_pcm16k(audio_bytes)
                except Exception as exc:
                    await ws.send_json({"error": f"Audio decode failed: {exc}"})
                    continue

                if accumulate:
                    accumulated_pcm = np.concatenate([accumulated_pcm, pcm])
                    send_pcm = accumulated_pcm
                else:
                    send_pcm = pcm

                audio_sec = len(send_pcm) / SAMPLE_RATE
                if audio_sec < 0.3:
                    continue

                # Submit to batch processor
                loop = asyncio.get_running_loop()
                future: asyncio.Future = loop.create_future()
                job = TranscriptionJob(
                    audio_array=send_pcm,
                    language=language,
                    prompt=None,
                    response_format=ResponseFormat.json,
                    temperature=0.0,
                    timestamp_granularities=["segment"],
                    future=future,
                )

                t0 = time.monotonic()
                await _processor.submit(job)

                try:
                    result, duration = await asyncio.wait_for(future, timeout=60.0)
                    latency = time.monotonic() - t0
                    if ws.client_state == WebSocketState.CONNECTED:
                        await ws.send_json({
                            "text": result.text,
                            "language": result.language.lower() if result.language else "",
                            "latency": round(latency, 3),
                            "audio_sec": round(audio_sec, 2),
                        })
                except asyncio.TimeoutError:
                    if ws.client_state == WebSocketState.CONNECTED:
                        await ws.send_json({"error": "Transcription timed out"})
                except Exception as exc:
                    if ws.client_state == WebSocketState.CONNECTED:
                        await ws.send_json({"error": str(exc)})

    except WebSocketDisconnect:
        pass
    except Exception as exc:
        log.warning("WebSocket error: %s", exc)
    finally:
        log.info("WebSocket stream disconnected")


# ── Entrypoint ────────────────────────────────────────────────────────────────

if __name__ == "__main__":
    uvicorn.run(
        "server_asr:app",
        host=HOST,
        port=PORT,
        workers=WORKERS,
        log_level="info",
    )
