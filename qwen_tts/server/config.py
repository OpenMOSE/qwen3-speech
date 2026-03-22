from pydantic_settings import BaseSettings


class ServerConfig(BaseSettings):
    # Models
    voice_design_model_path: str = "Qwen/Qwen3-TTS-12Hz-1.7B-VoiceDesign"
    voice_clone_model_path: str = "Qwen/Qwen3-TTS-12Hz-1.7B-Base"
    voice_design_device: str = "cuda:0"
    voice_clone_device: str = "cuda:0"
    attn_implementation: str = "sdpa"

    # Mode switches
    enable_voice_design: bool = True
    enable_voice_clone: bool = True

    # Batching
    max_batch_size: int = 8
    max_batch_wait_ms: int = 50

    # Cache
    max_voice_cache_size: int = 64

    # torch.compile
    use_compile: bool = False

    # Generation defaults
    default_temperature: float = 0.9
    default_top_k: int = 50
    default_top_p: float = 1.0
    default_repetition_penalty: float = 1.05
    default_max_new_tokens: int = 2048

    # Server
    host: str = "0.0.0.0"
    port: int = 8000
    log_level: str = "info"

    model_config = {"env_file": "tts.env", "env_file_encoding": "utf-8"}
