from typing import Literal, Optional

from pydantic import BaseModel


class SpeechRequest(BaseModel):
    model: str  # "voice-design" | "voice-clone" | "tts-1" (alias)
    input: str  # text to synthesize
    response_format: Literal["wav", "mp3", "flac", "opus", "pcm"] = "wav"
    language: Optional[str] = None
    speed: Optional[float] = 1.0  # OpenAI compat (currently ignored)

    # Method 1: registered voice_id
    voice: Optional[str] = None

    # Method 2: instant mode (when voice is not specified)
    # VoiceDesign
    instruct: Optional[str] = None
    # VoiceClone
    ref_audio: Optional[str] = None  # base64 audio
    ref_text: Optional[str] = None  # ICL reference text
    x_vector_only_mode: bool = False

    # Sentence-splitting batch mode
    auto_split: bool = True
    split_chars: list[str] = ["。", "、", ".", ",", "!", "?", "！", "？"]


class VoiceRegisterRequest(BaseModel):
    voice_id: Optional[str] = None  # auto-generated if omitted
    mode: Literal["voice_design", "voice_clone"]
    instruct: Optional[str] = None
    ref_audio: Optional[str] = None  # base64
    ref_text: Optional[str] = None
    x_vector_only_mode: bool = False
    language: str = "Auto"


class VoiceRegisterResponse(BaseModel):
    voice_id: str
    mode: str
    prefix_len: int
    content_hash: str
    message: str = "Voice registered successfully."


class VoiceInfo(BaseModel):
    voice_id: str
    mode: str
    prefix_len: int
    language: str
    is_icl_mode: bool
    content_hash: str


class VoiceListResponse(BaseModel):
    voices: list[VoiceInfo]
