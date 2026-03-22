#!/usr/bin/env python3
"""
Streamlit UI for Qwen3-ASR OpenAI-compatible server.

Run:
    streamlit run ui.py
"""

from __future__ import annotations

import base64
import io
import json
import os
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

import httpx
import streamlit as st
from dotenv import load_dotenv

load_dotenv("asr.env")

PORT = int(os.getenv("PORT", "10000"))
DEFAULT_URL = f"http://127.0.0.1:{PORT}"

# ── Page config ───────────────────────────────────────────────────────────────

st.set_page_config(
    page_title="Qwen3-ASR Studio",
    page_icon="🎙️",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ── Custom CSS ────────────────────────────────────────────────────────────────

st.markdown("""
<style>
    /* Main background */
    .stApp {
        background: linear-gradient(135deg, #0f0f1a 0%, #1a1a2e 50%, #16213e 100%);
    }

    /* Sidebar */
    section[data-testid="stSidebar"] {
        background: linear-gradient(180deg, #1a1a2e 0%, #0f0f1a 100%);
        border-right: 1px solid rgba(99, 102, 241, 0.2);
    }

    /* Cards */
    .result-card {
        background: rgba(30, 30, 50, 0.8);
        border: 1px solid rgba(99, 102, 241, 0.3);
        border-radius: 12px;
        padding: 1.5rem;
        margin: 0.5rem 0;
        backdrop-filter: blur(10px);
    }

    .metric-card {
        background: linear-gradient(135deg, rgba(99, 102, 241, 0.15) 0%, rgba(139, 92, 246, 0.1) 100%);
        border: 1px solid rgba(99, 102, 241, 0.3);
        border-radius: 12px;
        padding: 1.2rem;
        text-align: center;
    }

    .metric-value {
        font-size: 2rem;
        font-weight: 700;
        background: linear-gradient(90deg, #818cf8, #a78bfa);
        -webkit-background-clip: text;
        -webkit-text-fill-color: transparent;
        line-height: 1.2;
    }

    .metric-label {
        font-size: 0.85rem;
        color: #94a3b8;
        margin-top: 0.3rem;
    }

    .status-badge {
        display: inline-block;
        padding: 0.25rem 0.75rem;
        border-radius: 9999px;
        font-size: 0.8rem;
        font-weight: 600;
    }

    .status-ok {
        background: rgba(34, 197, 94, 0.2);
        color: #4ade80;
        border: 1px solid rgba(34, 197, 94, 0.3);
    }

    .status-err {
        background: rgba(239, 68, 68, 0.2);
        color: #f87171;
        border: 1px solid rgba(239, 68, 68, 0.3);
    }

    .timestamp-row {
        display: flex;
        align-items: center;
        padding: 0.4rem 0.8rem;
        margin: 0.2rem 0;
        border-radius: 8px;
        background: rgba(99, 102, 241, 0.08);
        border-left: 3px solid #6366f1;
        font-family: 'JetBrains Mono', monospace;
    }

    .ts-time {
        color: #818cf8;
        font-size: 0.85rem;
        min-width: 120px;
    }

    .ts-text {
        color: #e2e8f0;
        font-size: 0.95rem;
    }

    .header-glow {
        text-align: center;
        padding: 1rem 0 0.5rem 0;
    }

    .header-glow h1 {
        font-size: 2.5rem;
        font-weight: 800;
        background: linear-gradient(90deg, #6366f1, #a78bfa, #c084fc);
        -webkit-background-clip: text;
        -webkit-text-fill-color: transparent;
        margin-bottom: 0.25rem;
    }

    .header-glow p {
        color: #64748b;
        font-size: 1rem;
    }

    .section-title {
        font-size: 1.1rem;
        font-weight: 600;
        color: #a78bfa;
        margin: 1.5rem 0 0.5rem 0;
        padding-bottom: 0.3rem;
        border-bottom: 1px solid rgba(167, 139, 250, 0.2);
    }

    /* Audio waveform area */
    .stAudio {
        border-radius: 12px;
        overflow: hidden;
    }

    /* Tabs */
    .stTabs [data-baseweb="tab-list"] {
        gap: 0;
        background: rgba(30, 30, 50, 0.5);
        border-radius: 12px;
        padding: 4px;
    }

    .stTabs [data-baseweb="tab"] {
        border-radius: 8px;
        color: #94a3b8;
        padding: 0.5rem 1.5rem;
    }

    .stTabs [aria-selected="true"] {
        background: rgba(99, 102, 241, 0.3) !important;
        color: #e2e8f0 !important;
    }
</style>
""", unsafe_allow_html=True)


# ── API helpers ───────────────────────────────────────────────────────────────

def get_base_url() -> str:
    return st.session_state.get("server_url", DEFAULT_URL).rstrip("/")


def check_health() -> dict | None:
    try:
        r = httpx.get(f"{get_base_url()}/health", timeout=5)
        return r.json()
    except Exception:
        return None


def transcribe_file(
    audio_bytes: bytes,
    filename: str,
    response_format: str = "json",
    language: str | None = None,
    timestamp_granularities: list[str] | None = None,
    use_base64: bool = False,
) -> tuple[float, int, dict | str]:
    """Returns (elapsed_seconds, status_code, response_body)."""
    url = f"{get_base_url()}/v1/audio/transcriptions"
    t0 = time.perf_counter()

    if use_base64:
        b64 = "data:audio/wav;base64," + base64.b64encode(audio_bytes).decode()
        body: dict = {
            "file": b64,
            "model": "qwen3-asr",
            "response_format": response_format,
        }
        if language:
            body["language"] = language
        if timestamp_granularities:
            body["timestamp_granularities"] = timestamp_granularities
        r = httpx.post(url, json=body, timeout=300)
    else:
        fields = [
            ("file", (filename, audio_bytes, "audio/wav")),
            ("model", (None, "qwen3-asr", "text/plain")),
            ("response_format", (None, response_format, "text/plain")),
        ]
        if language:
            fields.append(("language", (None, language, "text/plain")))
        if timestamp_granularities:
            for g in timestamp_granularities:
                fields.append(("timestamp_granularities[]", (None, g, "text/plain")))
        r = httpx.post(url, files=fields, timeout=300)

    elapsed = time.perf_counter() - t0
    if response_format in ("text", "srt", "vtt"):
        return elapsed, r.status_code, r.text
    return elapsed, r.status_code, r.json()


def run_batch_test(
    audio_bytes: bytes,
    filename: str,
    n: int,
    response_format: str,
    language: str | None,
) -> list[tuple[int, float, int, dict | str]]:
    """Run N requests concurrently. Returns [(index, elapsed, status, body), ...]."""
    results = []
    with ThreadPoolExecutor(max_workers=min(n, 32)) as pool:
        futures = {
            pool.submit(transcribe_file, audio_bytes, filename, response_format, language): i
            for i in range(n)
        }
        for fut in as_completed(futures):
            idx = futures[fut]
            elapsed, status, body = fut.result()
            results.append((idx, elapsed, status, body))
    results.sort(key=lambda x: x[0])
    return results


# ── Sidebar ───────────────────────────────────────────────────────────────────

with st.sidebar:
    st.markdown("### Server")
    server_url = st.text_input("Server URL", value=DEFAULT_URL, key="server_url")

    health = check_health()
    if health:
        st.markdown(
            '<span class="status-badge status-ok">ONLINE</span>',
            unsafe_allow_html=True,
        )
        st.caption(f"Model: `{health.get('model', '?')}`")
    else:
        st.markdown(
            '<span class="status-badge status-err">OFFLINE</span>',
            unsafe_allow_html=True,
        )
        st.caption("Server is not reachable")

    st.markdown("---")
    st.markdown("### Parameters")

    response_format = st.selectbox(
        "Response Format",
        ["json", "text", "verbose_json", "srt", "vtt"],
        index=0,
    )

    LANGUAGES = {
        "(auto-detect)": None,
        "Japanese (ja)": "ja",
        "English (en)": "en",
        "Chinese (zh)": "zh",
        "Korean (ko)": "ko",
        "French (fr)": "fr",
        "German (de)": "de",
        "Spanish (es)": "es",
        "Portuguese (pt)": "pt",
        "Russian (ru)": "ru",
        "Arabic (ar)": "ar",
        "Italian (it)": "it",
        "Thai (th)": "th",
        "Vietnamese (vi)": "vi",
        "Indonesian (id)": "id",
        "Turkish (tr)": "tr",
        "Hindi (hi)": "hi",
        "Dutch (nl)": "nl",
        "Polish (pl)": "pl",
    }
    lang_label = st.selectbox("Language", list(LANGUAGES.keys()), index=0)
    language = LANGUAGES[lang_label]

    ts_granularities = []
    if response_format == "verbose_json":
        st.markdown("**Timestamp Granularities**")
        if st.checkbox("Word", value=True):
            ts_granularities.append("word")
        if st.checkbox("Segment", value=True):
            ts_granularities.append("segment")

    use_base64 = st.toggle("Send as Base64 (JSON body)", value=False)

    st.markdown("---")
    st.markdown("### Batch Test")
    batch_count = st.slider("Concurrent requests", min_value=1, max_value=50, value=5)


# ── Header ────────────────────────────────────────────────────────────────────

st.markdown("""
<div class="header-glow">
    <h1>Qwen3-ASR Studio</h1>
    <p>OpenAI-Compatible Speech Recognition Server</p>
</div>
""", unsafe_allow_html=True)

# ── Tabs ──────────────────────────────────────────────────────────────────────

tab_single, tab_batch, tab_compare = st.tabs([
    "Single Transcription",
    "Batch Throughput Test",
    "Multi-File Compare",
])


# ── Tab 1: Single ─────────────────────────────────────────────────────────────

with tab_single:
    col_upload, col_result = st.columns([1, 1.5], gap="large")

    with col_upload:
        st.markdown('<div class="section-title">Upload Audio</div>', unsafe_allow_html=True)
        uploaded = st.file_uploader(
            "Drag & drop or browse",
            type=["wav", "mp3", "flac", "ogg", "m4a", "webm", "mp4"],
            key="single_upload",
        )
        if uploaded:
            audio_bytes = uploaded.getvalue()
            st.audio(audio_bytes, format=f"audio/{uploaded.name.rsplit('.', 1)[-1]}")
            st.caption(f"`{uploaded.name}` — {len(audio_bytes) / 1024:.1f} KB")

            transcribe_btn = st.button(
                "Transcribe",
                type="primary",
                use_container_width=True,
                key="btn_single",
            )
        else:
            audio_bytes = None
            transcribe_btn = False

    with col_result:
        st.markdown('<div class="section-title">Result</div>', unsafe_allow_html=True)

        if transcribe_btn and audio_bytes:
            with st.spinner("Transcribing..."):
                elapsed, status, body = transcribe_file(
                    audio_bytes,
                    uploaded.name,
                    response_format=response_format,
                    language=language,
                    timestamp_granularities=ts_granularities or None,
                    use_base64=use_base64,
                )

            if status == 200:
                # Metrics row
                mcols = st.columns(3)
                with mcols[0]:
                    st.markdown(f"""
                    <div class="metric-card">
                        <div class="metric-value">{elapsed:.2f}s</div>
                        <div class="metric-label">Latency</div>
                    </div>""", unsafe_allow_html=True)

                with mcols[1]:
                    detected_lang = ""
                    if isinstance(body, dict):
                        detected_lang = body.get("language", "")
                    st.markdown(f"""
                    <div class="metric-card">
                        <div class="metric-value">{detected_lang or 'auto'}</div>
                        <div class="metric-label">Language</div>
                    </div>""", unsafe_allow_html=True)

                with mcols[2]:
                    dur = ""
                    if isinstance(body, dict):
                        d = body.get("duration", 0)
                        if d:
                            dur = f"{d:.1f}s"
                    st.markdown(f"""
                    <div class="metric-card">
                        <div class="metric-value">{dur or '—'}</div>
                        <div class="metric-label">Audio Duration</div>
                    </div>""", unsafe_allow_html=True)

                st.markdown("")

                # Main text
                if isinstance(body, dict):
                    text = body.get("text", "")
                else:
                    text = body

                st.markdown(f"""
                <div class="result-card">
                    <div style="font-size: 1.3rem; color: #e2e8f0; line-height: 1.8;">{text}</div>
                </div>""", unsafe_allow_html=True)

                # Timestamps
                if isinstance(body, dict):
                    words = body.get("words", [])
                    segments = body.get("segments", [])

                    if words:
                        st.markdown('<div class="section-title">Word Timestamps</div>', unsafe_allow_html=True)
                        for w in words:
                            st.markdown(f"""
                            <div class="timestamp-row">
                                <span class="ts-time">{w['start']:.2f}s → {w['end']:.2f}s</span>
                                <span class="ts-text">{w['word']}</span>
                            </div>""", unsafe_allow_html=True)

                    if segments and not words:
                        st.markdown('<div class="section-title">Segments</div>', unsafe_allow_html=True)
                        for seg in segments:
                            st.markdown(f"""
                            <div class="timestamp-row">
                                <span class="ts-time">{seg['start']:.2f}s → {seg['end']:.2f}s</span>
                                <span class="ts-text">{seg['text']}</span>
                            </div>""", unsafe_allow_html=True)

                # Raw response
                with st.expander("Raw Response"):
                    if isinstance(body, dict):
                        st.json(body)
                    else:
                        st.code(body, language=None)
            else:
                st.error(f"Error {status}: {body}")


# ── Tab 2: Batch ──────────────────────────────────────────────────────────────

with tab_batch:
    st.markdown('<div class="section-title">Batch Throughput Test</div>', unsafe_allow_html=True)
    st.caption(
        "Upload an audio file, then fire multiple concurrent requests to measure "
        "batching efficiency and throughput."
    )

    batch_upload = st.file_uploader(
        "Audio file for batch test",
        type=["wav", "mp3", "flac", "ogg", "m4a", "webm"],
        key="batch_upload",
    )

    if batch_upload:
        batch_bytes = batch_upload.getvalue()
        st.audio(batch_bytes)

        if st.button(
            f"Fire {batch_count} Concurrent Requests",
            type="primary",
            use_container_width=True,
            key="btn_batch",
        ):
            progress = st.progress(0, text="Sending requests...")
            t_wall_start = time.perf_counter()

            with st.spinner(f"Running {batch_count} concurrent requests..."):
                results = run_batch_test(
                    batch_bytes, batch_upload.name, batch_count, "json", language,
                )

            t_wall = time.perf_counter() - t_wall_start
            progress.progress(100, text="Done!")

            successes = sum(1 for _, _, s, _ in results if s == 200)
            failures = batch_count - successes
            latencies = [e for _, e, s, _ in results if s == 200]
            avg_lat = sum(latencies) / len(latencies) if latencies else 0
            throughput = successes / t_wall if t_wall > 0 else 0

            # Metrics
            mcols = st.columns(5)
            metrics = [
                (f"{batch_count}", "Total Requests"),
                (f"{successes}", "Succeeded"),
                (f"{t_wall:.2f}s", "Wall Time"),
                (f"{throughput:.1f}", "Req/s"),
                (f"{avg_lat:.2f}s", "Avg Latency"),
            ]
            for col, (val, label) in zip(mcols, metrics):
                with col:
                    st.markdown(f"""
                    <div class="metric-card">
                        <div class="metric-value">{val}</div>
                        <div class="metric-label">{label}</div>
                    </div>""", unsafe_allow_html=True)

            st.markdown("")

            if failures:
                st.warning(f"{failures} requests failed")

            # Individual results
            with st.expander("Individual Results", expanded=True):
                for idx, elapsed, status, body in results:
                    text = body.get("text", "") if isinstance(body, dict) else str(body)[:100]
                    status_icon = "🟢" if status == 200 else "🔴"
                    st.markdown(
                        f"`{status_icon} req #{idx:02d}` — **{elapsed:.3f}s** — {text}"
                    )

            # Latency chart
            if latencies:
                st.markdown('<div class="section-title">Latency Distribution</div>', unsafe_allow_html=True)
                import pandas as pd
                df = pd.DataFrame({
                    "Request #": list(range(len(latencies))),
                    "Latency (s)": latencies,
                })
                st.bar_chart(df, x="Request #", y="Latency (s)", color="#6366f1")


# ── Tab 3: Multi-file Compare ────────────────────────────────────────────────

with tab_compare:
    st.markdown('<div class="section-title">Multi-File Comparison</div>', unsafe_allow_html=True)
    st.caption("Upload multiple audio files and transcribe them all at once.")

    multi_files = st.file_uploader(
        "Upload multiple audio files",
        type=["wav", "mp3", "flac", "ogg", "m4a", "webm"],
        accept_multiple_files=True,
        key="multi_upload",
    )

    if multi_files and st.button(
        f"Transcribe All ({len(multi_files)} files)",
        type="primary",
        use_container_width=True,
        key="btn_compare",
    ):
        all_results = []
        progress = st.progress(0)

        for i, f in enumerate(multi_files):
            progress.progress((i + 1) / len(multi_files), text=f"Transcribing {f.name}...")
            audio_bytes = f.getvalue()
            elapsed, status, body = transcribe_file(
                audio_bytes, f.name,
                response_format="verbose_json",
                language=language,
                timestamp_granularities=["word", "segment"],
            )
            all_results.append((f.name, audio_bytes, elapsed, status, body))

        progress.progress(100, text="All done!")
        st.markdown("")

        for fname, abytes, elapsed, status, body in all_results:
            with st.container():
                st.markdown(f"""
                <div class="result-card">
                    <div style="display: flex; justify-content: space-between; align-items: center; margin-bottom: 0.5rem;">
                        <span style="color: #a78bfa; font-weight: 600; font-size: 1.1rem;">{fname}</span>
                        <span style="color: #818cf8; font-size: 0.9rem;">{elapsed:.2f}s</span>
                    </div>
                """, unsafe_allow_html=True)

                c1, c2 = st.columns([1, 2])
                with c1:
                    st.audio(abytes)
                with c2:
                    if status == 200 and isinstance(body, dict):
                        st.markdown(f"**{body.get('text', '')}**")
                        lang = body.get("language", "")
                        dur = body.get("duration", 0)
                        st.caption(f"Language: {lang} | Duration: {dur:.1f}s")
                    else:
                        st.error(f"Error {status}")

                st.markdown("</div>", unsafe_allow_html=True)
