import io

import numpy as np
import soundfile as sf


def encode_audio(waveform: np.ndarray, sample_rate: int, fmt: str) -> tuple[bytes, str]:
    """Convert float32 waveform to encoded bytes and content type."""
    if fmt == "wav":
        buf = io.BytesIO()
        sf.write(buf, waveform, sample_rate, format="WAV", subtype="PCM_16")
        return buf.getvalue(), "audio/wav"

    if fmt == "pcm":
        pcm = np.clip(waveform, -1.0, 1.0)
        pcm = (pcm * 32767).astype(np.int16)
        return pcm.tobytes(), "application/octet-stream"

    if fmt == "flac":
        buf = io.BytesIO()
        sf.write(buf, waveform, sample_rate, format="FLAC")
        return buf.getvalue(), "audio/flac"

    if fmt == "mp3":
        from pydub import AudioSegment
        pcm_16 = np.clip(waveform, -1.0, 1.0)
        pcm_16 = (pcm_16 * 32767).astype(np.int16)
        seg = AudioSegment(
            data=pcm_16.tobytes(),
            sample_width=2,
            frame_rate=sample_rate,
            channels=1,
        )
        buf = io.BytesIO()
        seg.export(buf, format="mp3")
        return buf.getvalue(), "audio/mpeg"

    if fmt == "opus":
        from pydub import AudioSegment
        pcm_16 = np.clip(waveform, -1.0, 1.0)
        pcm_16 = (pcm_16 * 32767).astype(np.int16)
        seg = AudioSegment(
            data=pcm_16.tobytes(),
            sample_width=2,
            frame_rate=sample_rate,
            channels=1,
        )
        buf = io.BytesIO()
        seg.export(buf, format="opus", codec="libopus")
        return buf.getvalue(), "audio/opus"

    raise ValueError(f"Unsupported audio format: {fmt}")
