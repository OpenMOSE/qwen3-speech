#!/usr/bin/env python3
"""
Qwen3-TTS API Test Client — Streamlit UI

Usage:
    streamlit run streamlit_client.py
    streamlit run streamlit_client.py -- --server http://host:port
"""

import base64
import time
from datetime import datetime
from typing import Any

import httpx
import streamlit as st

# ---------------------------------------------------------------------------
# Page config
# ---------------------------------------------------------------------------
st.set_page_config(
    page_title="Qwen3-TTS Client",
    page_icon="\U0001f399",  # studio microphone
    layout="wide",
    initial_sidebar_state="expanded",
)

# ---------------------------------------------------------------------------
# Custom CSS
# ---------------------------------------------------------------------------
st.markdown(
    """
<style>
/* ---- header banner ---- */
.hero {
    background: linear-gradient(135deg, #4f46e5 0%, #7c3aed 50%, #a855f7 100%);
    padding: 1.6rem 2rem;
    border-radius: 14px;
    margin-bottom: 1.2rem;
    color: #fff;
}
.hero h1 { margin:0; font-size:1.75rem; font-weight:800; letter-spacing:-0.02em; }
.hero p  { margin:0.25rem 0 0; opacity:0.82; font-size:0.92rem; }

/* ---- status pill ---- */
.pill {
    display:inline-flex; align-items:center; gap:5px;
    padding:3px 12px; border-radius:999px;
    font-size:0.82rem; font-weight:600;
}
.pill-on  { background:#10b98118; color:#34d399; border:1px solid #10b98130; }
.pill-off { background:#ef444418; color:#f87171; border:1px solid #ef444430; }

/* ---- result card ---- */
.rcard {
    background: linear-gradient(135deg, rgba(79,70,229,.12), rgba(168,85,247,.10));
    border: 1px solid rgba(99,102,241,.22);
    border-radius: 12px;
    padding: 1.2rem 1.4rem;
    margin-bottom: .8rem;
}
.rcard-row {
    display:flex; justify-content:space-between; align-items:center; flex-wrap:wrap; gap:.5rem;
}
.rcard-title { font-size:1.05rem; font-weight:700; }
.rcard-meta  { font-size:0.82rem; color:#9ca3af; }

/* ---- error card ---- */
.ecard {
    background: rgba(239,68,68,.08);
    border: 1px solid rgba(239,68,68,.25);
    border-radius: 12px;
    padding: 1.2rem 1.4rem;
    margin-bottom: .8rem;
}

/* ---- voice chip ---- */
.vchip {
    display:inline-block; padding:2px 9px; border-radius:5px;
    font-size:0.78rem; font-weight:700; letter-spacing:.03em;
}
.vchip-vd { background:#3b82f618; color:#60a5fa; border:1px solid #3b82f630; }
.vchip-vc { background:#a855f718; color:#c084fc; border:1px solid #a855f730; }

/* ---- history row ---- */
.hrow {
    background: rgba(255,255,255,.03);
    border: 1px solid rgba(255,255,255,.06);
    border-radius: 10px;
    padding: .9rem 1.1rem;
    margin-bottom: .5rem;
}
.hrow-head {
    display:flex; justify-content:space-between; align-items:center; flex-wrap:wrap; gap:.4rem;
    margin-bottom: .4rem;
}
.hrow-title { font-weight:600; font-size:.92rem; }
.hrow-time  { font-size:.78rem; color:#9ca3af; }

/* ---- misc ---- */
.sep { border-top:1px solid rgba(255,255,255,.08); margin:1rem 0; }
div[data-testid="stSidebar"] .block-container { padding-top:1rem; }
</style>
""",
    unsafe_allow_html=True,
)


# ---------------------------------------------------------------------------
# Session state defaults
# ---------------------------------------------------------------------------
_DEFAULTS: dict[str, Any] = {
    "history": [],
    "voices": [],
    "health": None,
    "connected": False,
}
for k, v in _DEFAULTS.items():
    if k not in st.session_state:
        st.session_state[k] = v

# ---------------------------------------------------------------------------
# Preset instructs for Voice Design
# ---------------------------------------------------------------------------
VD_PRESETS: dict[str, str] = {
    "(free input)": "",
    "Cheerful young woman": "A young female voice with a warm, cheerful tone, clear pronunciation, and natural rhythm.",
    "Authoritative male": "A deep adult male voice, authoritative and calm, with measured pacing.",
    "Gentle elderly woman": "An elderly woman's voice, gentle and soothing, with a slow and caring delivery.",
    "Energetic child": "A child's voice, playful, bright and full of energy.",
    "News anchor": "A professional news anchor voice, neutral tone, crisp enunciation, medium pace.",
    "Whispered narrator": "A soft whispered female voice, intimate and mysterious, as if telling a secret.",
}


# ---------------------------------------------------------------------------
# API helpers
# ---------------------------------------------------------------------------
def _url() -> str:
    return st.session_state.get("base_url", "http://localhost:10500").rstrip("/")


def api_health() -> dict | None:
    try:
        r = httpx.get(f"{_url()}/health", timeout=5.0)
        return r.json() if r.status_code == 200 else None
    except Exception:
        return None


def api_voices() -> list[dict]:
    try:
        r = httpx.get(f"{_url()}/v1/audio/voices", timeout=5.0)
        return r.json()["voices"] if r.status_code == 200 else []
    except Exception:
        return []


def api_register(payload: dict) -> tuple[int, Any]:
    try:
        r = httpx.post(f"{_url()}/v1/audio/voices/register", json=payload, timeout=120.0)
        return r.status_code, r.json() if r.status_code == 200 else r.text
    except Exception as e:
        return 0, str(e)


def api_delete(voice_id: str) -> bool:
    try:
        return httpx.delete(f"{_url()}/v1/audio/voices/{voice_id}", timeout=5.0).status_code == 200
    except Exception:
        return False


def api_speech(payload: dict) -> tuple[int, bytes | str, float, dict]:
    t0 = time.monotonic()
    try:
        r = httpx.post(f"{_url()}/v1/audio/speech", json=payload, timeout=120.0)
        ms = (time.monotonic() - t0) * 1000
        if r.status_code == 200:
            return r.status_code, r.content, ms, dict(r.headers)
        return r.status_code, r.text, ms, dict(r.headers)
    except Exception as e:
        return 0, str(e), (time.monotonic() - t0) * 1000, {}


def file_to_b64(f) -> str:
    return base64.b64encode(f.getvalue()).decode()


def _refresh():
    h = api_health()
    st.session_state.health = h
    st.session_state.connected = h is not None
    st.session_state.voices = api_voices() if h else []


# ---------------------------------------------------------------------------
# Header
# ---------------------------------------------------------------------------
st.markdown(
    '<div class="hero">'
    "<h1>\U0001f399\ufe0f Qwen3-TTS API Client</h1>"
    "<p>Voice Design &amp; Voice Cloning test console</p>"
    "</div>",
    unsafe_allow_html=True,
)


# ---------------------------------------------------------------------------
# Sidebar
# ---------------------------------------------------------------------------
with st.sidebar:
    st.markdown("### Server")
    st.text_input("Base URL", value="http://localhost:10500", key="base_url")

    if st.button("\U0001f50c Connect", use_container_width=True):
        _refresh()

    # status
    if st.session_state.connected:
        st.markdown('<span class="pill pill-on">\u25cf Connected</span>', unsafe_allow_html=True)
        h = st.session_state.health or {}
        c1, c2 = st.columns(2)
        c1.metric("Voices", h.get("registered_voices", 0))
        c2.metric("VD Queue", h.get("voice_design_queue", "\u2014"))
        if h.get("voice_clone_queue") is not None:
            st.metric("VC Queue", h["voice_clone_queue"])
        # GPU bars
        for k in sorted(k for k in h if k.endswith("_free_mb")):
            idx = k.split("_")[1]
            free = h.get(f"gpu_{idx}_free_mb", 0)
            total = h.get(f"gpu_{idx}_total_mb", 1)
            pct = (total - free) / total if total else 0
            st.progress(pct, text=f"GPU {idx} : {total - free} / {total} MB")
    elif st.session_state.health is not None:
        st.markdown('<span class="pill pill-off">\u25cf Offline</span>', unsafe_allow_html=True)

    st.markdown('<div class="sep"></div>', unsafe_allow_html=True)

    # ---- registered voices (compact) ----
    st.markdown("### Registered Voices")
    if st.button("\U0001f504 Refresh", use_container_width=True, key="sb_refresh"):
        st.session_state.voices = api_voices()

    voices = st.session_state.voices
    if voices:
        for v in voices:
            chip = "vchip-vd" if v["mode"] == "voice_design" else "vchip-vc"
            label = "VD" if v["mode"] == "voice_design" else "VC"
            icl = " \u00b7 ICL" if v.get("is_icl_mode") else ""
            st.markdown(
                f'<span class="vchip {chip}">{label}{icl}</span> '
                f'<code style="font-size:.82rem">{v["voice_id"]}</code> '
                f'<span style="font-size:.78rem;color:#6b7280">pfx={v["prefix_len"]}</span>',
                unsafe_allow_html=True,
            )
    else:
        st.caption("No voices registered yet.")


# ---------------------------------------------------------------------------
# Tabs
# ---------------------------------------------------------------------------
tab_vd, tab_vc, tab_mgmt, tab_hist = st.tabs(
    ["\U0001f3a8 Voice Design", "\U0001f3a4 Voice Cloning",
     "\U0001f4cb Voice Management", "\U0001f4dc History"]
)

# ===== Voice Design ========================================================
with tab_vd:
    col_in, col_out = st.columns([5, 5], gap="large")

    with col_in:
        st.markdown("##### Configure")

        vd_src = st.radio(
            "Voice source", ["Instant (instruct)", "Registered voice"],
            horizontal=True, key="vd_src",
        )

        vd_instruct: str | None = None
        vd_voice: str | None = None

        if vd_src == "Instant (instruct)":
            preset = st.selectbox("Preset", list(VD_PRESETS.keys()), key="vd_preset")
            default_text = VD_PRESETS[preset]
            vd_instruct = st.text_area(
                "Voice instruct",
                value=default_text,
                placeholder="Describe the voice you want \u2026",
                height=90, key="vd_instruct",
            )
        else:
            opts = [v for v in voices if v["mode"] == "voice_design"]
            if opts:
                vd_voice = st.selectbox(
                    "Voice",
                    [v["voice_id"] for v in opts],
                    format_func=lambda x: f"{x}  (prefix={next(v['prefix_len'] for v in opts if v['voice_id']==x)})",
                    key="vd_voicesel",
                )
            else:
                st.info("No VD voices registered. Register one in Voice Management tab.")

        vd_text = st.text_area(
            "Text to speak",
            placeholder="Enter the text you want to synthesize \u2026",
            height=110, key="vd_text",
        )
        c1, c2 = st.columns(2)
        vd_lang = c1.selectbox("Language", ["Auto", "zh", "en", "ja", "ko"], key="vd_lang")
        vd_fmt = c2.selectbox("Format", ["wav", "flac", "mp3", "opus"], key="vd_fmt")

        vd_go = st.button(
            "\U0001f50a  Generate",
            type="primary", use_container_width=True, key="vd_go",
        )

    with col_out:
        st.markdown("##### Result")

        if vd_go:
            if not vd_text:
                st.warning("Enter text to speak.")
                st.stop()

            body: dict[str, Any] = {
                "model": "voice-design",
                "input": vd_text,
                "response_format": vd_fmt,
                "language": vd_lang,
            }
            if vd_voice:
                body["voice"] = vd_voice
            elif vd_instruct:
                body["instruct"] = vd_instruct
            else:
                st.warning("Provide an instruct or select a registered voice.")
                st.stop()

            with st.spinner("Generating \u2026"):
                code, data, ms, hdrs = api_speech(body)

            if code == 200:
                ct = hdrs.get("content-type", "audio/wav")
                sz = len(data)
                st.markdown(
                    f'<div class="rcard"><div class="rcard-row">'
                    f'<span class="rcard-title">\u2705 Generated</span>'
                    f'<span class="rcard-meta">{ms:.0f} ms \u00b7 {sz/1024:.1f} KB \u00b7 {vd_fmt.upper()}</span>'
                    f"</div></div>",
                    unsafe_allow_html=True,
                )
                st.audio(data, format=ct)
                st.download_button(
                    f"\U0001f4be Download .{vd_fmt}",
                    data=data,
                    file_name=f"vd_{int(time.time())}.{vd_fmt}",
                    mime=ct,
                )
                with st.expander("Request / Response"):
                    st.json(body)
                    st.code(f"HTTP {code}\nContent-Type: {ct}\nSize: {sz} B\nLatency: {ms:.1f} ms")

                st.session_state.history.append({
                    "ts": datetime.now().strftime("%H:%M:%S"),
                    "mode": "VD",
                    "text": vd_text[:60] + ("\u2026" if len(vd_text) > 60 else ""),
                    "ms": ms, "kb": sz / 1024, "ok": True, "fmt": vd_fmt,
                    "audio": data, "ct": ct,
                })
            else:
                st.markdown(
                    f'<div class="ecard"><div class="rcard-row">'
                    f'<span class="rcard-title">\u274c Error {code}</span>'
                    f'<span class="rcard-meta">{ms:.0f} ms</span>'
                    f"</div></div>",
                    unsafe_allow_html=True,
                )
                st.code(data if isinstance(data, str) else str(data))
                st.session_state.history.append({
                    "ts": datetime.now().strftime("%H:%M:%S"),
                    "mode": "VD",
                    "text": vd_text[:60],
                    "ms": ms, "ok": False, "err": code,
                })


# ===== Voice Cloning =======================================================
with tab_vc:
    col_in, col_out = st.columns([5, 5], gap="large")

    with col_in:
        st.markdown("##### Configure")

        vc_src = st.radio(
            "Voice source", ["Instant (upload reference)", "Registered voice"],
            horizontal=True, key="vc_src",
        )

        vc_voice: str | None = None
        vc_ref_file = None
        vc_ref_text: str | None = None
        vc_xvec = False

        if vc_src == "Instant (upload reference)":
            vc_ref_file = st.file_uploader(
                "Reference audio", type=["wav", "mp3", "flac", "ogg"],
                key="vc_ref",
            )
            if vc_ref_file:
                st.audio(vc_ref_file)
            vc_ref_text = st.text_input(
                "Reference text (optional \u2014 enables ICL mode)", key="vc_reftxt",
            )
            vc_xvec = st.checkbox("X-vector only mode", key="vc_xvec",
                                  help="Use speaker embedding only, ignore reference codec.")
        else:
            opts = [v for v in voices if v["mode"] == "voice_clone"]
            if opts:
                vc_voice = st.selectbox(
                    "Voice",
                    [v["voice_id"] for v in opts],
                    format_func=lambda x: (
                        f"{x}  ({'ICL' if next(v['is_icl_mode'] for v in opts if v['voice_id']==x) else 'xvec'}"
                        f", prefix={next(v['prefix_len'] for v in opts if v['voice_id']==x)})"
                    ),
                    key="vc_voicesel",
                )
            else:
                st.info("No VC voices registered. Register one in Voice Management tab.")

        vc_text = st.text_area(
            "Text to speak",
            placeholder="Enter the text you want to synthesize \u2026",
            height=110, key="vc_text",
        )
        c1, c2 = st.columns(2)
        vc_lang = c1.selectbox("Language", ["Auto", "zh", "en", "ja", "ko"], key="vc_lang")
        vc_fmt = c2.selectbox("Format", ["wav", "flac", "mp3", "opus"], key="vc_fmt")

        vc_go = st.button(
            "\U0001f50a  Generate",
            type="primary", use_container_width=True, key="vc_go",
        )

    with col_out:
        st.markdown("##### Result")

        if vc_go:
            if not vc_text:
                st.warning("Enter text to speak.")
                st.stop()

            body: dict[str, Any] = {
                "model": "voice-clone",
                "input": vc_text,
                "response_format": vc_fmt,
                "language": vc_lang,
            }
            if vc_voice:
                body["voice"] = vc_voice
            elif vc_ref_file:
                body["ref_audio"] = file_to_b64(vc_ref_file)
                if vc_ref_text:
                    body["ref_text"] = vc_ref_text
                body["x_vector_only_mode"] = vc_xvec
            else:
                st.warning("Upload a reference audio or select a registered voice.")
                st.stop()

            with st.spinner("Generating \u2026"):
                code, data, ms, hdrs = api_speech(body)

            if code == 200:
                ct = hdrs.get("content-type", "audio/wav")
                sz = len(data)
                st.markdown(
                    f'<div class="rcard"><div class="rcard-row">'
                    f'<span class="rcard-title">\u2705 Generated</span>'
                    f'<span class="rcard-meta">{ms:.0f} ms \u00b7 {sz/1024:.1f} KB \u00b7 {vc_fmt.upper()}</span>'
                    f"</div></div>",
                    unsafe_allow_html=True,
                )
                st.audio(data, format=ct)
                st.download_button(
                    f"\U0001f4be Download .{vc_fmt}",
                    data=data,
                    file_name=f"vc_{int(time.time())}.{vc_fmt}",
                    mime=ct,
                )
                with st.expander("Request / Response"):
                    show = {k: v for k, v in body.items() if k != "ref_audio"}
                    if "ref_audio" in body:
                        show["ref_audio"] = f"<{len(body['ref_audio'])} chars base64>"
                    st.json(show)
                    st.code(f"HTTP {code}\nContent-Type: {ct}\nSize: {sz} B\nLatency: {ms:.1f} ms")

                st.session_state.history.append({
                    "ts": datetime.now().strftime("%H:%M:%S"),
                    "mode": "VC",
                    "text": vc_text[:60] + ("\u2026" if len(vc_text) > 60 else ""),
                    "ms": ms, "kb": sz / 1024, "ok": True, "fmt": vc_fmt,
                    "audio": data, "ct": ct,
                })
            else:
                st.markdown(
                    f'<div class="ecard"><div class="rcard-row">'
                    f'<span class="rcard-title">\u274c Error {code}</span>'
                    f'<span class="rcard-meta">{ms:.0f} ms</span>'
                    f"</div></div>",
                    unsafe_allow_html=True,
                )
                st.code(data if isinstance(data, str) else str(data))
                st.session_state.history.append({
                    "ts": datetime.now().strftime("%H:%M:%S"),
                    "mode": "VC",
                    "text": vc_text[:60],
                    "ms": ms, "ok": False, "err": code,
                })


# ===== Voice Management ====================================================
with tab_mgmt:
    mgmt_left, mgmt_right = st.columns([5, 5], gap="large")

    # ---- Register ----
    with mgmt_left:
        st.markdown("##### Register New Voice")

        rm = st.selectbox("Mode", ["voice_design", "voice_clone"], key="rm_mode")
        r_id = st.text_input("Voice ID (optional \u2014 auto-generated if blank)", key="rm_id")
        r_lang = st.selectbox("Language", ["Auto", "zh", "en", "ja", "ko"], key="rm_lang")

        if rm == "voice_design":
            r_instruct = st.text_area("Instruct", height=90, key="rm_instruct")
            reg_go = st.button("\u2795 Register VD Voice", use_container_width=True, key="rm_go_vd")
            if reg_go:
                if not r_instruct:
                    st.warning("Instruct is required.")
                else:
                    p: dict[str, Any] = {"mode": "voice_design", "instruct": r_instruct, "language": r_lang}
                    if r_id:
                        p["voice_id"] = r_id
                    with st.spinner("Registering \u2026"):
                        code, resp = api_register(p)
                    if code == 200:
                        st.success(f"Registered **{resp['voice_id']}**  (prefix_len={resp['prefix_len']})")
                        st.session_state.voices = api_voices()
                    else:
                        st.error(f"HTTP {code}: {resp}")
        else:
            r_ref = st.file_uploader("Reference audio", type=["wav", "mp3", "flac", "ogg"], key="rm_ref")
            if r_ref:
                st.audio(r_ref)
            r_reftxt = st.text_input("Reference text (optional)", key="rm_reftxt")
            r_xvec = st.checkbox("X-vector only", key="rm_xvec")
            reg_go = st.button("\u2795 Register VC Voice", use_container_width=True, key="rm_go_vc")
            if reg_go:
                if not r_ref:
                    st.warning("Reference audio is required.")
                else:
                    p = {
                        "mode": "voice_clone",
                        "ref_audio": file_to_b64(r_ref),
                        "x_vector_only_mode": r_xvec,
                        "language": r_lang,
                    }
                    if r_id:
                        p["voice_id"] = r_id
                    if r_reftxt:
                        p["ref_text"] = r_reftxt
                    with st.spinner("Registering \u2026"):
                        code, resp = api_register(p)
                    if code == 200:
                        st.success(f"Registered **{resp['voice_id']}**  (prefix_len={resp['prefix_len']})")
                        st.session_state.voices = api_voices()
                    else:
                        st.error(f"HTTP {code}: {resp}")

    # ---- List / Delete ----
    with mgmt_right:
        st.markdown("##### Registered Voices")
        if st.button("\U0001f504 Refresh list", use_container_width=True, key="mgmt_refresh"):
            st.session_state.voices = api_voices()

        vlist = st.session_state.voices
        if vlist:
            for v in vlist:
                chip = "vchip-vd" if v["mode"] == "voice_design" else "vchip-vc"
                ml = "VD" if v["mode"] == "voice_design" else "VC"
                icl = " \u00b7 ICL" if v.get("is_icl_mode") else ""
                st.markdown(
                    f'<div class="hrow"><div class="hrow-head">'
                    f'<span class="hrow-title"><span class="vchip {chip}">{ml}{icl}</span> '
                    f'{v["voice_id"]}</span>'
                    f'<span class="hrow-time">prefix={v["prefix_len"]} \u00b7 lang={v["language"]} '
                    f'\u00b7 hash={v["content_hash"][:12]}\u2026</span>'
                    f"</div></div>",
                    unsafe_allow_html=True,
                )

            st.markdown('<div class="sep"></div>', unsafe_allow_html=True)
            del_id = st.selectbox(
                "Select voice to delete",
                [""] + [v["voice_id"] for v in vlist],
                key="mgmt_del_sel",
            )
            if del_id and st.button("\U0001f5d1\ufe0f Delete", type="secondary", use_container_width=True, key="mgmt_del"):
                if api_delete(del_id):
                    st.success(f"Deleted {del_id}")
                    st.session_state.voices = api_voices()
                    st.rerun()
                else:
                    st.error("Delete failed.")
        else:
            st.info("No voices registered.")


# ===== History =============================================================
with tab_hist:
    history = st.session_state.history
    if history:
        st.markdown(f"##### {len(history)} generation(s)")
        for i, h in enumerate(reversed(history)):
            ok = h.get("ok", False)
            icon = "\u2705" if ok else "\u274c"
            mode_chip = "vchip-vd" if h["mode"] == "VD" else "vchip-vc"

            detail_parts = [f'{h["ms"]:.0f} ms']
            if ok:
                detail_parts.append(f'{h.get("kb", 0):.1f} KB')
                detail_parts.append(h.get("fmt", "").upper())
            else:
                detail_parts.append(f'HTTP {h.get("err", "?")}')

            st.markdown(
                f'<div class="hrow"><div class="hrow-head">'
                f'<span class="hrow-title">{icon} '
                f'<span class="vchip {mode_chip}">{h["mode"]}</span> '
                f'{h["text"]}</span>'
                f'<span class="hrow-time">{h["ts"]} \u00b7 {" \u00b7 ".join(detail_parts)}</span>'
                f"</div></div>",
                unsafe_allow_html=True,
            )
            if ok and h.get("audio"):
                st.audio(h["audio"], format=h.get("ct", "audio/wav"))

        if st.button("Clear history", key="hist_clear"):
            st.session_state.history = []
            st.rerun()
    else:
        st.info("No generations yet. Head to Voice Design or Voice Cloning to get started.")
