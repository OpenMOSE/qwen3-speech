#!/usr/bin/env python3
"""
Real-time ASR UI — VAD-triggered sending.

Flow:
    MediaRecorder runs continuously (never stops).
    JS monitors audio level every 100ms.
    When speech is detected → state = SPEAKING
    When silence lasts >= N seconds after speech → send accumulated audio to API
    Recording continues without interruption.

Run:
    streamlit run ui_realtime.py
"""

from __future__ import annotations
import os
import httpx
import streamlit as st
from dotenv import load_dotenv

load_dotenv()
PORT = int(os.getenv("PORT", "10000"))
DEFAULT_HOST = f"127.0.0.1:{PORT}"

st.set_page_config(page_title="Qwen3-ASR Realtime", page_icon="🎤", layout="wide")

with st.sidebar:
    st.markdown("### Server")
    server_host = st.text_input("Server host:port", value=DEFAULT_HOST, key="srv")
    try:
        h = httpx.get(f"http://{server_host}/health", timeout=3).json()
        st.markdown("**● ONLINE**")
        st.caption(f"Model: `{h.get('model','?')}`")
    except Exception:
        st.markdown("**● OFFLINE**")

    st.markdown("---")
    st.markdown("### VAD Settings")
    LANGUAGES = {"(auto)":"","Japanese":"ja","English":"en","Chinese":"zh",
                 "Korean":"ko","French":"fr","German":"de","Spanish":"es"}
    lang_label = st.selectbox("Language", list(LANGUAGES.keys()), index=0)
    language = LANGUAGES[lang_label]

    speech_thresh = st.slider("Speech threshold", 1, 80, 15, 1,
                              help="Audio level above this = speech detected")
    silence_dur = st.slider("Silence duration to send (s)", 0.3, 3.0, 0.8, 0.1,
                            help="Send after this many seconds of silence following speech")
    max_duration = st.slider("Max segment (s)", 5, 60, 30, 1,
                             help="Force-send if speech is longer than this (prevent endless accumulation)")

    st.markdown("---")
    st.markdown("### Send Mode")
    accumulate = st.toggle("Accumulate mode", value=True,
                           help="ON=re-send all audio from start (accurate). OFF=only current utterance (fast).")
    if not accumulate:
        window_sec = st.slider("Window (s)", 3.0, 30.0, 10.0, 1.0)
    else:
        window_sec = 0

api_url = f"http://{server_host}/v1/audio/transcriptions"

COMPONENT = """
<div id="app">
<style>
  @import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;600;700;800&family=JetBrains+Mono:wght@400;600&display=swap');
  #app{font-family:'Inter',sans-serif;color:#e2e8f0}
  .hdr{text-align:center;padding:0.3rem 0 0.8rem}
  .hdr h1{font-size:2.2rem;font-weight:800;margin:0;
    background:linear-gradient(90deg,#ef4444,#f97316,#eab308,#22c55e,#3b82f6,#8b5cf6);
    background-size:300%% 300%%;-webkit-background-clip:text;-webkit-text-fill-color:transparent;
    animation:gf 4s ease infinite}
  @keyframes gf{0%%{background-position:0%% 50%%}50%%{background-position:100%% 50%%}100%%{background-position:0%% 50%%}}
  .hdr p{color:#64748b;margin:0.2rem 0 0;font-size:0.9rem}
  .ctrl{display:flex;justify-content:center;gap:0.8rem;margin:0.8rem 0}
  .btn{padding:0.65rem 1.8rem;border:none;border-radius:12px;font-size:0.95rem;font-weight:700;
    cursor:pointer;transition:all 0.2s;font-family:inherit}
  .btn:hover{transform:translateY(-1px)}.btn:disabled{opacity:0.4;cursor:default;transform:none}
  .btn-rec{background:linear-gradient(135deg,#ef4444,#dc2626);color:#fff}
  .btn-stop{background:linear-gradient(135deg,#6366f1,#4f46e5);color:#fff}
  .btn-clr{background:rgba(100,116,139,0.15);color:#94a3b8;border:1px solid rgba(100,116,139,0.25)}
  .badge{display:inline-flex;align-items:center;gap:0.4rem;padding:0.25rem 0.8rem;
    border-radius:999px;font-size:0.8rem;font-weight:600;transition:all 0.3s}
  .b-idle{background:rgba(100,116,139,0.12);color:#94a3b8;border:1px solid rgba(100,116,139,0.2)}
  .b-speak{background:rgba(34,197,94,0.15);color:#4ade80;border:1px solid rgba(34,197,94,0.3)}
  .b-silence{background:rgba(234,179,8,0.15);color:#facc15;border:1px solid rgba(234,179,8,0.3)}
  .b-send{background:rgba(99,102,241,0.15);color:#818cf8;border:1px solid rgba(99,102,241,0.3)}
  .b-rec{background:rgba(239,68,68,0.12);color:#f87171;border:1px solid rgba(239,68,68,0.25)}
  .dot{width:9px;height:9px;border-radius:50%%;animation:bk 1s infinite}
  .dot-r{background:#ef4444}
  .dot-g{background:#22c55e}
  .dot-y{background:#eab308}
  .dot-b{background:#6366f1}
  @keyframes bk{0%%,100%%{opacity:1}50%%{opacity:0.2}}
  #viz{width:100%%;height:60px;border-radius:10px;background:rgba(15,15,30,0.5);border:1px solid rgba(99,102,241,0.12);position:relative}
  #levelBar{position:absolute;bottom:0;left:0;height:4px;background:linear-gradient(90deg,#22c55e,#eab308,#ef4444);
    border-radius:0 0 10px 10px;transition:width 0.1s;width:0%%}
  #threshLine{position:absolute;bottom:0;height:4px;width:2px;background:#818cf8}
  .mets{display:flex;gap:0.8rem;justify-content:center;margin:0.8rem 0;flex-wrap:wrap}
  .mc{background:linear-gradient(135deg,rgba(99,102,241,0.1),rgba(139,92,246,0.06));
    border:1px solid rgba(99,102,241,0.2);border-radius:10px;padding:0.6rem 1.1rem;text-align:center;min-width:100px}
  .mv{font-size:1.25rem;font-weight:700;background:linear-gradient(90deg,#818cf8,#a78bfa);
    -webkit-background-clip:text;-webkit-text-fill-color:transparent;font-family:'JetBrains Mono',monospace}
  .ml{font-size:0.7rem;color:#94a3b8}
  .tbox{background:rgba(15,15,30,0.85);border:1px solid rgba(99,102,241,0.25);border-radius:14px;
    padding:1.3rem 1.8rem;min-height:120px;margin:0.5rem 0;position:relative;overflow:hidden;transition:border-color 0.3s}
  .tbox.act{border-color:rgba(99,102,241,0.6)}
  .tbox::before{content:'';position:absolute;top:0;left:0;right:0;height:3px;
    background:linear-gradient(90deg,#6366f1,#a78bfa,#c084fc);opacity:0;transition:opacity 0.3s}
  .tbox.act::before{opacity:1}
  .ttxt{font-size:1.35rem;line-height:1.9;color:#e2e8f0;white-space:pre-wrap}
  .cur{display:inline-block;width:3px;height:1.2em;background:#818cf8;margin-left:2px;
    vertical-align:text-bottom;animation:cb .8s infinite}
  @keyframes cb{0%%,100%%{opacity:1}50%%{opacity:0}}
  .hist{margin-top:0.8rem}
  .hi{padding:0.45rem 0.9rem;margin:0.2rem 0;border-radius:8px;
    background:rgba(99,102,241,0.05);border-left:3px solid #6366f1}
  .hm{font-family:'JetBrains Mono',monospace;font-size:0.72rem;color:#818cf8}
  .ht{color:#cbd5e1;font-size:0.9rem;margin-top:0.1rem}
  #dbg{font-family:'JetBrains Mono',monospace;font-size:0.7rem;color:#475569;
    background:rgba(0,0,0,0.3);border-radius:8px;padding:0.5rem;margin-top:0.5rem;
    max-height:100px;overflow-y:auto;white-space:pre-wrap}
</style>

<div class="hdr"><h1>Realtime ASR</h1>
  <p>VAD: speak → %(silence_dur)ss silence → transcribe</p></div>
<div style="text-align:center">
  <span id="badge" class="badge b-idle">● STANDBY</span>
</div>
<div class="ctrl">
  <button id="bS" class="btn btn-rec" onclick="go()">Start</button>
  <button id="bP" class="btn btn-stop" onclick="stop()" disabled>Stop</button>
  <button class="btn btn-clr" onclick="clr()">Clear</button>
</div>
<canvas id="viz"></canvas>
<div id="levelBar"></div>
<div class="mets">
  <div class="mc"><div class="mv" id="mA">0.0s</div><div class="ml">Recorded</div></div>
  <div class="mc"><div class="mv" id="mS">—</div><div class="ml">Sent</div></div>
  <div class="mc"><div class="mv" id="mC">0</div><div class="ml">Requests</div></div>
  <div class="mc"><div class="mv" id="mL">—</div><div class="ml">Latency</div></div>
  <div class="mc"><div class="mv" id="mG">—</div><div class="ml">Language</div></div>
  <div class="mc"><div class="mv" id="mLv">0</div><div class="ml">Level</div></div>
</div>
<div class="tbox" id="tbox">
  <div class="ttxt" id="txt">Press <b>Start</b>...<span class="cur"></span></div>
</div>
<div class="hist"><h4 style="color:#a78bfa;margin:0 0 0.3rem">History</h4><div id="hist"></div></div>
<div id="dbg"></div>

<script>
const API="%(api_url)s", LANG="%(language)s", ACCUM=%(accumulate)s, WIN_SEC=%(window_sec)s;
const SPEECH_TH=%(speech_thresh)d;       // level above = speech
const SILENCE_DUR=%(silence_dur)s;       // seconds of silence to trigger send
const MAX_DUR=%(max_duration)d;          // force-send after this many seconds of speech

let stream, actx, analyser, anim, vadTimer, rec;
let allChunks=[], sent=0, hist=[], running=false, busy=false, pendingSend=false;
const $=id=>document.getElementById(id);

// VAD state
const ST_IDLE=0, ST_SPEAKING=1, ST_SILENCE=2, ST_SENDING=3;
let vadState = ST_IDLE;
let speechStartTime = 0;   // when current speech started (Date.now)
let silenceStartTime = 0;  // when silence began after speech

function log(m){const d=$("dbg");d.textContent+=m+"\\n";d.scrollTop=d.scrollHeight;}

function setBadge(state, extra) {
  const b = $("badge");
  if (state===ST_IDLE)    {b.className="badge b-idle"; b.innerHTML="● IDLE";}
  if (state===ST_SPEAKING){b.className="badge b-speak";b.innerHTML='<div class="dot dot-g"></div> SPEAKING';}
  if (state===ST_SILENCE) {b.className="badge b-silence";b.innerHTML='<div class="dot dot-y"></div> SILENCE '+(extra||"");}
  if (state===ST_SENDING) {b.className="badge b-send";b.innerHTML='<div class="dot dot-b"></div> SENDING...';}
}

/* Audio level: average of frequency data */
function getLevel() {
  if (!analyser) return 0;
  const b = new Uint8Array(analyser.frequencyBinCount);
  analyser.getByteFrequencyData(b);
  let s=0; for(let i=0;i<b.length;i++) s+=b[i];
  return s / b.length;
}

/* ── VAD monitor (runs every 100ms) ── */
function vadTick() {
  if (!running) return;
  const level = getLevel();
  $("mLv").textContent = Math.round(level);

  // Update level bar
  const pct = Math.min(100, (level / 80) * 100);
  $("levelBar").style.width = pct + "%%";

  const now = Date.now();
  const isSpeech = level >= SPEECH_TH;

  if (vadState === ST_IDLE) {
    if (isSpeech) {
      vadState = ST_SPEAKING;
      speechStartTime = now;
      setBadge(ST_SPEAKING);
      log("Speech started");
    }
  }
  else if (vadState === ST_SPEAKING) {
    if (!isSpeech) {
      vadState = ST_SILENCE;
      silenceStartTime = now;
      setBadge(ST_SILENCE, "0.0s");
    }
    // Force-send if speech is too long
    else if ((now - speechStartTime) / 1000 >= MAX_DUR) {
      log("Max duration reached, force-send");
      triggerSend();
    }
  }
  else if (vadState === ST_SILENCE) {
    if (isSpeech) {
      // Speech resumed
      vadState = ST_SPEAKING;
      setBadge(ST_SPEAKING);
    } else {
      const silSec = (now - silenceStartTime) / 1000;
      setBadge(ST_SILENCE, silSec.toFixed(1) + "s");
      if (silSec >= SILENCE_DUR) {
        log("Silence " + silSec.toFixed(1) + "s → send");
        triggerSend();
      }
    }
  }
  // ST_SENDING: wait for send to complete, then go back to IDLE
}

function triggerSend() {
  vadState = ST_SENDING;
  setBadge(ST_SENDING);
  sendAudio().finally(() => {
    vadState = ST_IDLE;
    setBadge(ST_IDLE);
  });
}

/* ── WAV encoding ── */
function toWav(pcm, sr) {
  const n=pcm.length, buf=new ArrayBuffer(44+n*2), v=new DataView(buf);
  function ws(o,s){for(let i=0;i<s.length;i++)v.setUint8(o+i,s.charCodeAt(i));}
  ws(0,'RIFF');v.setUint32(4,36+n*2,true);ws(8,'WAVE');ws(12,'fmt ');
  v.setUint32(16,16,true);v.setUint16(20,1,true);v.setUint16(22,1,true);
  v.setUint32(24,sr,true);v.setUint32(28,sr*2,true);v.setUint16(32,2,true);v.setUint16(34,16,true);
  ws(36,'data');v.setUint32(40,n*2,true);
  let o=44;for(let i=0;i<n;i++){let s=Math.max(-1,Math.min(1,pcm[i]));
    v.setInt16(o,s<0?s*0x8000:s*0x7FFF,true);o+=2;}
  return new Blob([buf],{type:'audio/wav'});
}

/* ── Decode & Send ── */
async function sendAudio() {
  if (allChunks.length === 0) return;

  try {
    const fullBlob = new Blob(allChunks, {type: allChunks[0].type});

    let fullPcm;
    try {
      const ab = await fullBlob.arrayBuffer();
      const tmpCtx = new AudioContext();
      const decoded = await tmpCtx.decodeAudioData(ab);
      tmpCtx.close();
      if (decoded.sampleRate !== 16000) {
        const offCtx = new OfflineAudioContext(1, Math.ceil(decoded.duration*16000), 16000);
        const src = offCtx.createBufferSource();
        src.buffer=decoded; src.connect(offCtx.destination); src.start();
        const rendered = await offCtx.startRendering();
        fullPcm = rendered.getChannelData(0);
      } else {
        fullPcm = new Float32Array(decoded.getChannelData(0));
      }
    } catch(e) { log("Decode err: "+e.message); return; }

    const totalSec = fullPcm.length / 16000;
    $("mA").textContent = totalSec.toFixed(1)+"s";

    let sendPcm;
    if (ACCUM) {
      sendPcm = fullPcm;
    } else {
      const winSamples = Math.floor(WIN_SEC * 16000);
      sendPcm = fullPcm.length > winSamples
        ? fullPcm.slice(fullPcm.length - winSamples) : fullPcm;
    }

    const sendSec = sendPcm.length / 16000;
    $("mS").textContent = sendSec.toFixed(1)+"s";
    if (sendSec < 0.3) { log("Too short"); return; }

    const wav = toWav(sendPcm, 16000);
    log("Send "+sendSec.toFixed(1)+"s ("+Math.round(wav.size/1024)+"KB)");

    const fd = new FormData();
    fd.append("file", wav, "mic.wav");
    fd.append("model", "qwen3-asr");
    fd.append("response_format", "json");
    if (LANG) fd.append("language", LANG);

    const t0 = performance.now();
    const r = await fetch(API, {method:"POST", body:fd});
    const lat = ((performance.now()-t0)/1000).toFixed(2);

    if (r.ok) {
      const d = await r.json();
      sent++; $("mC").textContent=sent; $("mL").textContent=lat+"s";
      const txt = d.text || "";
      log("=> "+(txt||"(empty)")+" ["+lat+"s]");
      if (txt) {
        $("txt").innerHTML = txt+'<span class="cur"></span>';
        $("tbox").classList.add("act");
        hist.unshift({t:new Date().toLocaleTimeString(), text:txt, lat:lat});
        renderHist();
      }
      if (d.language) $("mG").textContent = d.language;
    } else { log("Error: "+r.status); }
  } catch(e) { log("Send err: "+e.message); }
}

/* ── Controls ── */
function go() {
  navigator.mediaDevices.getUserMedia({audio:true, video:false}).then(s => {
    stream=s; running=true; vadState=ST_IDLE;

    actx = new AudioContext();
    const src = actx.createMediaStreamSource(s);
    analyser = actx.createAnalyser();
    analyser.fftSize = 256;
    analyser.smoothingTimeConstant = 0.3;
    src.connect(analyser);
    drawViz();

    // Continuous recording (never stops)
    let mime = MediaRecorder.isTypeSupported('audio/webm;codecs=opus')?'audio/webm;codecs=opus':
               MediaRecorder.isTypeSupported('audio/webm')?'audio/webm':'';
    rec = new MediaRecorder(s, mime?{mimeType:mime}:{});
    rec.ondataavailable = e => { if(e.data.size>0) allChunks.push(e.data); };
    rec.start(500);

    // VAD tick every 100ms
    vadTimer = setInterval(vadTick, 100);

    $("bS").disabled=true; $("bP").disabled=false;
    setBadge(ST_IDLE);
    $("txt").innerHTML='Listening...<span class="cur"></span>';
    log("Started. Speech threshold="+SPEECH_TH+" Silence="+SILENCE_DUR+"s Max="+MAX_DUR+"s");

    // Position threshold line on level bar area
    const vizW = $("viz").offsetWidth;
    const thPct = Math.min(100, (SPEECH_TH / 80) * 100);
    $("levelBar").insertAdjacentHTML('afterend',
      '<div id="threshMark" style="position:relative;top:-4px;height:4px;pointer-events:none">' +
      '<div style="position:absolute;left:'+thPct+'%%;width:2px;height:4px;background:#818cf8"></div></div>');
  }).catch(e => alert("Mic: "+e.message));
}

function stop() {
  running=false; vadState=ST_IDLE;
  if(vadTimer){clearInterval(vadTimer);vadTimer=null;}
  if(rec&&rec.state!=="inactive"){try{rec.stop();}catch(e){}} rec=null;
  if(stream){stream.getTracks().forEach(t=>t.stop());stream=null;}
  if(actx){actx.close();actx=null;analyser=null;}
  if(anim){cancelAnimationFrame(anim);anim=null;}
  const c=$("viz"),cx=c.getContext("2d");cx.clearRect(0,0,c.width,c.height);
  $("bS").disabled=false;$("bP").disabled=true;
  setBadge(ST_IDLE);$("tbox").classList.remove("act");
  $("levelBar").style.width="0%%";
  log("Stopped");
}

function clr() {
  allChunks=[];hist=[];sent=0;
  $("hist").innerHTML="";$("dbg").textContent="";
  $("txt").innerHTML='Press <b>Start</b>...<span class="cur"></span>';
  $("mA").textContent="0.0s";$("mS").textContent="—";
  $("mC").textContent="0";$("mL").textContent="—";$("mG").textContent="—";$("mLv").textContent="0";
}

function renderHist() {
  $("hist").innerHTML=hist.slice(0,30).map(h=>
    '<div class="hi"><div class="hm">'+h.t+' — '+h.lat+'s</div><div class="ht">'+h.text+'</div></div>'
  ).join('');
}

function drawViz() {
  const c=$("viz"),cx=c.getContext("2d");
  c.width=c.offsetWidth*2;c.height=c.offsetHeight*2;cx.scale(2,2);
  const W=c.offsetWidth,H=c.offsetHeight;
  (function draw(){
    if(!analyser)return;anim=requestAnimationFrame(draw);
    const d=new Uint8Array(analyser.frequencyBinCount);analyser.getByteFrequencyData(d);
    cx.clearRect(0,0,W,H);const bw=W/d.length*2.5,ct=H/2;
    for(let i=0;i<d.length;i++){const v=d[i]/255,bh=v*ct*0.9;
      // Color based on VAD state
      let hue = vadState===ST_SPEAKING ? 140 : vadState===ST_SILENCE ? 50 : 240;
      cx.fillStyle='hsla('+(hue+i/d.length*30)+',70%%,65%%,'+(0.3+v*0.7)+')';
      cx.fillRect(i*bw,ct-bh,bw-1,bh);cx.fillRect(i*bw,ct,bw-1,bh);}
  })();
}
</script>
</div>
""" % {
    "api_url": api_url,
    "language": language,
    "accumulate": "true" if accumulate else "false",
    "window_sec": window_sec if not accumulate else 0,
    "speech_thresh": speech_thresh,
    "silence_dur": silence_dur,
    "max_duration": max_duration,
}

st.components.v1.html(COMPONENT, height=900, scrolling=True)
