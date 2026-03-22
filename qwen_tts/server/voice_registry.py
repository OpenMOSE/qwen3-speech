import hashlib
import threading
import uuid
from collections import OrderedDict
from dataclasses import dataclass, field
from typing import Optional

from ..core.models import PrefixKVCache


@dataclass
class VoiceEntry:
    voice_id: str
    mode: str  # "voice_design" | "voice_clone"
    language: str
    prefix_cache: PrefixKVCache
    content_hash: str
    is_icl_mode: bool = False
    registered: bool = True  # True=explicit, False=auto-cached


class VoiceRegistry:
    """Dual-index LRU store: by voice_id and by content_hash."""

    def __init__(self, max_size: int = 64):
        self._max_size = max_size
        self._lock = threading.Lock()
        self._by_id: OrderedDict[str, VoiceEntry] = OrderedDict()
        self._by_hash: dict[str, str] = {}  # content_hash -> voice_id

    def register(self, entry: VoiceEntry) -> str:
        with self._lock:
            # If hash already exists, update the entry
            existing_vid = self._by_hash.get(entry.content_hash)
            if existing_vid and existing_vid in self._by_id:
                old = self._by_id[existing_vid]
                # If re-registering with explicit id, remove old
                if entry.voice_id != existing_vid:
                    del self._by_id[existing_vid]
                    del self._by_hash[entry.content_hash]
                else:
                    # Just update and touch
                    self._by_id[existing_vid] = entry
                    self._by_id.move_to_end(existing_vid)
                    return existing_vid

            # Evict if at capacity
            while len(self._by_id) >= self._max_size:
                evict_id, evict_entry = self._by_id.popitem(last=False)
                self._by_hash.pop(evict_entry.content_hash, None)

            self._by_id[entry.voice_id] = entry
            self._by_hash[entry.content_hash] = entry.voice_id
            self._by_id.move_to_end(entry.voice_id)
            return entry.voice_id

    def get(self, voice_id: str) -> Optional[VoiceEntry]:
        with self._lock:
            entry = self._by_id.get(voice_id)
            if entry is not None:
                self._by_id.move_to_end(voice_id)
            return entry

    def get_by_hash(self, content_hash: str) -> Optional[VoiceEntry]:
        with self._lock:
            voice_id = self._by_hash.get(content_hash)
            if voice_id is None:
                return None
            entry = self._by_id.get(voice_id)
            if entry is not None:
                self._by_id.move_to_end(voice_id)
            return entry

    def delete(self, voice_id: str) -> bool:
        with self._lock:
            entry = self._by_id.pop(voice_id, None)
            if entry is None:
                return False
            self._by_hash.pop(entry.content_hash, None)
            return True

    def list_all(self) -> list[VoiceEntry]:
        with self._lock:
            return list(self._by_id.values())

    @property
    def size(self) -> int:
        with self._lock:
            return len(self._by_id)

    @staticmethod
    def generate_id() -> str:
        return f"voice-{uuid.uuid4().hex[:12]}"

    @staticmethod
    def compute_hash(
        content: str,
        mode: str,
        language: str,
        x_vector_only: bool = False,
        ref_text: Optional[str] = None,
    ) -> str:
        """SHA256-based hash for cache dedup.

        VoiceDesign: hash(mode + instruct + language)
        VoiceClone:  hash(mode + ref_audio_b64 + ref_text + x_vector_only + language)
        """
        h = hashlib.sha256()
        h.update(mode.encode())
        h.update(content.encode())
        h.update(language.encode())
        h.update(str(x_vector_only).encode())
        if ref_text:
            h.update(ref_text.encode())
        return h.hexdigest()[:24]
