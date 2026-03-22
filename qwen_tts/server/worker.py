import logging
import threading
from typing import Optional

import numpy as np
import torch

from ..core.models import PrefixKVCache
from ..inference.qwen3_tts_model import Qwen3TTSModel, VoiceClonePromptItem
from .batcher import DynamicBatcher, TTSBatch, TTSRequest
from .config import ServerConfig

logger = logging.getLogger(__name__)


class ModelWorker:
    """Loads a model and processes batched TTS requests in a dedicated thread."""

    def __init__(
        self,
        model_path: str,
        device: str,
        mode: str,  # "voice_design" | "voice_clone"
        config: ServerConfig,
    ):
        self.model_path = model_path
        self.device = device
        self.mode = mode
        self.config = config

        self.model: Optional[Qwen3TTSModel] = None
        self.batcher = DynamicBatcher(
            max_batch_size=config.max_batch_size,
            max_wait_ms=config.max_batch_wait_ms,
        )
        self._thread: Optional[threading.Thread] = None
        self._running = False
        self._model_lock = threading.Lock()

    def start(self) -> None:
        logger.info("Loading %s model from %s on %s", self.mode, self.model_path, self.device)
        self.model = Qwen3TTSModel.from_pretrained(
            self.model_path,
            device_map=self.device,
            torch_dtype=torch.bfloat16,
            attn_implementation=self.config.attn_implementation,
        )
        logger.info("%s model loaded successfully", self.mode)

        self._running = True
        self._thread = threading.Thread(
            target=self._worker_loop,
            name=f"worker-{self.mode}",
            daemon=True,
        )
        self._thread.start()

    def stop(self) -> None:
        self._running = False
        self.batcher.shutdown()
        if self._thread is not None:
            self._thread.join(timeout=30)

    def enqueue(self, request: TTSRequest) -> None:
        self.batcher.enqueue(request)

    # --- Cache creation (called from async handler via run_in_executor) ---

    def create_voice_design_cache_sync(
        self,
        instruct: str,
        language: str = "Auto",
    ) -> PrefixKVCache:
        with self._model_lock:
            return self.model.create_voice_design_cache(
                instruct=instruct,
                language=language,
            )

    def create_voice_clone_cache_sync(
        self,
        ref_audio_b64: str,
        ref_text: Optional[str],
        x_vector_only: bool,
        language: str = "Auto",
    ) -> tuple[PrefixKVCache, bool]:
        """Returns (cache, is_icl_mode)."""
        with self._model_lock:
            prompt_items = self.model.create_voice_clone_prompt(
                ref_audio=ref_audio_b64,
                ref_text=ref_text,
                x_vector_only_mode=x_vector_only,
            )
            cache = self.model.create_voice_clone_cache(
                voice_clone_prompt=prompt_items,
                language=language,
            )
            return cache, prompt_items[0].icl_mode

    # --- Worker loop ---

    def _worker_loop(self) -> None:
        logger.info("Worker thread started for %s", self.mode)
        while self._running:
            batch = self.batcher.collect_batch()
            if batch and batch.requests:
                self._process_batch(batch)
        logger.info("Worker thread stopped for %s", self.mode)

    @torch.inference_mode()
    def _process_batch(self, batch: TTSBatch) -> None:
        requests = batch.requests
        logger.info(
            "Processing batch of %d requests for %s",
            len(requests), self.mode,
        )

        try:
            prefix_caches = [r.prefix_cache for r in requests]
            texts = [r.text for r in requests]
            gen_kwargs = dict(
                temperature=self.config.default_temperature,
                top_k=self.config.default_top_k,
                top_p=self.config.default_top_p,
                repetition_penalty=self.config.default_repetition_penalty,
                max_new_tokens=self.config.default_max_new_tokens,
                use_compile=self.config.use_compile,
            )

            with self._model_lock:
                if self.mode == "voice_design":
                    wavs, sr = self.model.generate_voice_design_with_multi_cache(
                        prefix_caches=prefix_caches,
                        text=texts,
                        non_streaming_mode=True,
                        **gen_kwargs,
                    )
                else:
                    wavs, sr = self.model.generate_voice_clone_with_multi_cache(
                        prefix_caches=prefix_caches,
                        text=texts,
                        non_streaming_mode=True,
                        **gen_kwargs,
                    )

            for i, req in enumerate(requests):
                req.loop.call_soon_threadsafe(req.future.set_result, (wavs[i], sr))

        except Exception as e:
            logger.exception("Batch processing failed for %s", self.mode)
            for req in requests:
                if not req.future.done():
                    req.loop.call_soon_threadsafe(req.future.set_exception, e)

    @property
    def pending_count(self) -> int:
        return self.batcher.pending_count
