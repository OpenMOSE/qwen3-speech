import asyncio
import logging
import re
import time
from contextlib import asynccontextmanager
from typing import Optional

import numpy as np
import torch
from fastapi import FastAPI, HTTPException
from fastapi.responses import Response

from .audio_formats import encode_audio
from .batcher import TTSRequest
from .config import ServerConfig
from .schemas import (
    SpeechRequest,
    VoiceInfo,
    VoiceListResponse,
    VoiceRegisterRequest,
    VoiceRegisterResponse,
)
from .voice_registry import VoiceEntry, VoiceRegistry
from .worker import ModelWorker

logger = logging.getLogger(__name__)


def split_text_by_chars(text: str, split_chars: list[str]) -> list[str]:
    """Split text at specified characters, keeping the delimiter attached to the preceding segment."""
    if not split_chars:
        return [text]
    # Build regex: split after any of the delimiter characters
    escaped = [re.escape(c) for c in split_chars]
    pattern = f"({'|'.join(escaped)})"
    parts = re.split(pattern, text)
    # Re-attach delimiters to preceding segments: ["hello", "。", "world"] -> ["hello。", "world"]
    segments = []
    buf = ""
    for part in parts:
        buf += part
        if part in split_chars:
            segments.append(buf)
            buf = ""
    if buf.strip():
        segments.append(buf)
    # Remove empty/whitespace-only segments
    return [s for s in segments if s.strip()]

# Global state populated during lifespan
config: ServerConfig = None
registry: VoiceRegistry = None
design_worker: Optional[ModelWorker] = None
clone_worker: Optional[ModelWorker] = None

MODEL_ALIASES = {
    "voice-design": "voice_design",
    "voice_design": "voice_design",
    "tts-1": "voice_design",
    "voice-clone": "voice_clone",
    "voice_clone": "voice_clone",
    "tts-1-hd": "voice_clone",
}

GENERATION_TIMEOUT = 120.0  # seconds


def _resolve_model(name: str) -> str:
    resolved = MODEL_ALIASES.get(name)
    if resolved is None:
        raise HTTPException(
            status_code=400,
            detail=f"Unknown model '{name}'. Valid: {list(MODEL_ALIASES.keys())}",
        )
    return resolved


def _get_worker(mode: str) -> ModelWorker:
    if mode == "voice_design":
        if design_worker is None:
            raise HTTPException(status_code=503, detail="VoiceDesign model is not enabled.")
        return design_worker
    else:
        if clone_worker is None:
            raise HTTPException(status_code=503, detail="VoiceClone model is not enabled.")
        return clone_worker


@asynccontextmanager
async def lifespan(app: FastAPI):
    global config, registry, design_worker, clone_worker

    config = ServerConfig()
    registry = VoiceRegistry(max_size=config.max_voice_cache_size)

    if config.enable_voice_design:
        design_worker = ModelWorker(
            model_path=config.voice_design_model_path,
            device=config.voice_design_device,
            mode="voice_design",
            config=config,
        )
        design_worker.start()

    if config.enable_voice_clone:
        clone_worker = ModelWorker(
            model_path=config.voice_clone_model_path,
            device=config.voice_clone_device,
            mode="voice_clone",
            config=config,
        )
        clone_worker.start()

    logger.info("Server ready")
    yield

    if design_worker is not None:
        design_worker.stop()
    if clone_worker is not None:
        clone_worker.stop()
    logger.info("Server shut down")


app = FastAPI(title="Qwen3-TTS API", lifespan=lifespan)


@app.post("/v1/audio/speech")
async def create_speech(req: SpeechRequest) -> Response:
    mode = _resolve_model(req.model)
    worker = _get_worker(mode)
    language = req.language or "Auto"
    loop = asyncio.get_running_loop()

    entry: Optional[VoiceEntry] = None

    # --- Resolve voice entry ---
    if req.voice:
        # Method 1: explicit voice_id
        entry = registry.get(req.voice)
        if entry is None:
            raise HTTPException(status_code=404, detail=f"Voice '{req.voice}' not found.")
        # Verify mode matches
        if entry.mode != mode:
            raise HTTPException(
                status_code=400,
                detail=f"Voice '{req.voice}' is {entry.mode}, but model '{req.model}' requires {mode}.",
            )
    else:
        # Method 2: instant mode
        if mode == "voice_design":
            if not req.instruct:
                raise HTTPException(
                    status_code=400,
                    detail="Either 'voice' or 'instruct' must be provided for voice-design.",
                )
            content_hash = VoiceRegistry.compute_hash(
                content=req.instruct, mode=mode, language=language,
            )
            entry = registry.get_by_hash(content_hash)
            if entry is None:
                # Cache miss — create
                cache = await loop.run_in_executor(
                    None, worker.create_voice_design_cache_sync,
                    req.instruct, language,
                )
                vid = VoiceRegistry.generate_id()
                entry = VoiceEntry(
                    voice_id=vid,
                    mode=mode,
                    language=language,
                    prefix_cache=cache,
                    content_hash=content_hash,
                    is_icl_mode=False,
                    registered=False,
                )
                registry.register(entry)
                logger.info("Auto-cached voice_design: %s (hash=%s)", vid, content_hash)
        elif mode == "voice_clone":
            if not req.ref_audio:
                raise HTTPException(
                    status_code=400,
                    detail="Either 'voice' or 'ref_audio' must be provided for voice-clone.",
                )
            content_hash = VoiceRegistry.compute_hash(
                content=req.ref_audio, mode=mode, language=language,
                x_vector_only=req.x_vector_only_mode, ref_text=req.ref_text,
            )
            entry = registry.get_by_hash(content_hash)
            if entry is None:
                cache, is_icl = await loop.run_in_executor(
                    None, worker.create_voice_clone_cache_sync,
                    req.ref_audio, req.ref_text, req.x_vector_only_mode, language,
                )
                vid = VoiceRegistry.generate_id()
                entry = VoiceEntry(
                    voice_id=vid,
                    mode=mode,
                    language=language,
                    prefix_cache=cache,
                    content_hash=content_hash,
                    is_icl_mode=is_icl,
                    registered=False,
                )
                registry.register(entry)
                logger.info("Auto-cached voice_clone: %s (hash=%s)", vid, content_hash)

    # --- Split text if auto_split is enabled ---
    if req.auto_split and req.split_chars:
        segments = split_text_by_chars(req.input, req.split_chars)
    else:
        segments = [req.input]

    num_segments = len(segments)

    if num_segments > 1:
        logger.info(
            "Auto-split: %d segments from input (%d chars)",
            num_segments, len(req.input),
        )
        for i, seg in enumerate(segments):
            logger.info("  [%d/%d] %s", i + 1, num_segments, seg.strip())

    # --- Enqueue for generation ---
    futures = []
    for seg in segments:
        future = loop.create_future()
        tts_req = TTSRequest(
            text=seg,
            voice_id=entry.voice_id,
            prefix_cache=entry.prefix_cache,
            language=language,
            future=future,
            loop=loop,
        )
        worker.enqueue(tts_req)
        futures.append(future)

    try:
        results = await asyncio.wait_for(
            asyncio.gather(*futures),
            timeout=GENERATION_TIMEOUT,
        )
    except asyncio.TimeoutError:
        raise HTTPException(status_code=504, detail="Generation timed out.")

    if num_segments == 1:
        wav, sr = results[0]
    else:
        sr = results[0][1]
        wav = np.concatenate([r[0] for r in results], axis=0)
        logger.info(
            "Auto-split: concatenated %d segments, total %.2fs",
            num_segments, len(wav) / sr,
        )

    audio_bytes, content_type = encode_audio(wav, sr, req.response_format)
    return Response(content=audio_bytes, media_type=content_type)


@app.post("/v1/audio/voices/register")
async def register_voice(req: VoiceRegisterRequest) -> VoiceRegisterResponse:
    mode = req.mode
    worker = _get_worker(mode)
    language = req.language
    loop = asyncio.get_running_loop()

    if mode == "voice_design":
        if not req.instruct:
            raise HTTPException(status_code=400, detail="'instruct' is required for voice_design.")
        content_hash = VoiceRegistry.compute_hash(
            content=req.instruct, mode=mode, language=language,
        )
        cache = await loop.run_in_executor(
            None, worker.create_voice_design_cache_sync,
            req.instruct, language,
        )
        is_icl = False
    else:
        if not req.ref_audio:
            raise HTTPException(status_code=400, detail="'ref_audio' is required for voice_clone.")
        content_hash = VoiceRegistry.compute_hash(
            content=req.ref_audio, mode=mode, language=language,
            x_vector_only=req.x_vector_only_mode, ref_text=req.ref_text,
        )
        cache, is_icl = await loop.run_in_executor(
            None, worker.create_voice_clone_cache_sync,
            req.ref_audio, req.ref_text, req.x_vector_only_mode, language,
        )

    vid = req.voice_id or VoiceRegistry.generate_id()
    entry = VoiceEntry(
        voice_id=vid,
        mode=mode,
        language=language,
        prefix_cache=cache,
        content_hash=content_hash,
        is_icl_mode=is_icl,
        registered=True,
    )
    registry.register(entry)
    logger.info("Registered voice: %s (mode=%s, hash=%s)", vid, mode, content_hash)

    return VoiceRegisterResponse(
        voice_id=vid,
        mode=mode,
        prefix_len=cache.prefix_len,
        content_hash=content_hash,
    )


@app.get("/v1/audio/voices")
async def list_voices() -> VoiceListResponse:
    entries = registry.list_all()
    return VoiceListResponse(
        voices=[
            VoiceInfo(
                voice_id=e.voice_id,
                mode=e.mode,
                prefix_len=e.prefix_cache.prefix_len,
                language=e.language,
                is_icl_mode=e.is_icl_mode,
                content_hash=e.content_hash,
            )
            for e in entries
        ]
    )


@app.delete("/v1/audio/voices/{voice_id}")
async def delete_voice(voice_id: str):
    if not registry.delete(voice_id):
        raise HTTPException(status_code=404, detail=f"Voice '{voice_id}' not found.")
    return {"message": f"Voice '{voice_id}' deleted."}


@app.get("/health")
async def health():
    info = {
        "status": "ok",
        "registered_voices": registry.size if registry else 0,
    }
    if design_worker is not None:
        info["voice_design_queue"] = design_worker.pending_count
    if clone_worker is not None:
        info["voice_clone_queue"] = clone_worker.pending_count

    try:
        for i in range(torch.cuda.device_count()):
            mem = torch.cuda.mem_get_info(i)
            info[f"gpu_{i}_free_mb"] = round(mem[0] / 1024**2)
            info[f"gpu_{i}_total_mb"] = round(mem[1] / 1024**2)
    except Exception:
        pass

    return info
