# Qwen3-ASR Server — API Reference

OpenAI互換の音声認識(ASR)サーバ。Qwen3-ASRモデルをバックエンドに、FastAPI + 動的バッチングで高スループットを実現。

## Architecture

```
Client (REST / WebSocket / Streamlit UI)
    │
    ▼
FastAPI Server (async, concurrent)
    │
    ▼
asyncio.Queue ── TranscriptionJob (audio, params, Future)
    │
    ▼
BatchProcessor (background task)
    ├─ BATCH_TIMEOUT_SEC 以内にジョブを収集 (最大 MAX_BATCH_SIZE)
    ├─ ThreadPoolExecutor で asr.transcribe() 実行 (CUDA)
    ├─ MAX_CONCURRENT_BATCHES バッチを同時実行 (パイプライン並列)
    └─ Future 解決 → レスポンス返却
```

---

## Quick Start

```bash
# 1. Install
pip install -r requirements.txt

# 2. Configure (.env)
cp .env.example .env   # edit as needed

# 3. Start server
python server_asr.py

# 4. Test
curl http://localhost:10000/v1/audio/transcriptions \
  -F file=@audio.wav -F model=qwen3-asr
```

---

## Configuration (.env)

| Variable | Default | Description |
|---|---|---|
| `HOST` | `0.0.0.0` | Bind address |
| `PORT` | `10000` | Server port |
| `WORKERS` | `1` | Uvicorn workers |
| `ASR_MODEL_PATH` | `Qwen/Qwen3-ASR-1.7B` | ASRモデルのパスまたはHuggingFace ID |
| `FORCED_ALIGNER_PATH` | `Qwen/Qwen3-ForcedAligner-0.6B` | Forced Alignerモデル (空=無効) |
| `DEVICE` | `cuda:0` | 推論デバイス |
| `DTYPE` | `bfloat16` | `float16` / `bfloat16` / `float32` |
| `ATTN_IMPLEMENTATION` | (none) | `flash_attention_2` 等 |
| `MAX_INFERENCE_BATCH_SIZE` | `32` | モデル内部の最大バッチサイズ |
| `MAX_NEW_TOKENS` | `256` | 生成トークン上限 |
| `MAX_BATCH_SIZE` | `32` | 動的バッチの最大収集数 |
| `BATCH_TIMEOUT_SEC` | `0.1` | バッチ収集窓 (秒) |
| `MAX_CONCURRENT_BATCHES` | `2` | 同時実行バッチ数 |

---

## Endpoints

### POST /v1/audio/transcriptions

OpenAI互換の音声文字起こしエンドポイント。2つの送信形式に対応。

#### Form A: Multipart (OpenAI標準)

```
Content-Type: multipart/form-data
```

| Field | Type | Required | Description |
|---|---|---|---|
| `file` | binary | Yes | 音声ファイル (wav, mp3, flac, ogg, webm, m4a) |
| `model` | string | No | モデル名 (default: `qwen3-asr`) |
| `language` | string | No | ISO-639-1 code (`ja`, `en`, `zh`, ...) or full name |
| `prompt` | string | No | コンテキストテキスト |
| `response_format` | string | No | `json` / `text` / `verbose_json` / `srt` / `vtt` |
| `temperature` | float | No | (reserved, default: 0.0) |
| `timestamp_granularities[]` | string[] | No | `word` / `segment` (verbose_json時) |

#### Form B: JSON Body (Base64)

```
Content-Type: application/json
```

```json
{
  "file": "data:audio/wav;base64,UklGR...",
  "model": "qwen3-asr",
  "language": "ja",
  "response_format": "verbose_json",
  "timestamp_granularities": ["word", "segment"]
}
```

`file` は data URL 形式 (`data:audio/wav;base64,...`) または生のBase64文字列。

#### Response Formats

**`json`** (default):
```json
{"text": "こんにちは。私はIGPUで動いているよ。"}
```

**`text`**:
```
こんにちは。私はIGPUで動いているよ。
```

**`verbose_json`**:
```json
{
  "task": "transcribe",
  "language": "japanese",
  "duration": 4.16,
  "text": "こんにちは。私はIGPUで動いているよ。",
  "segments": [
    {"id": 0, "start": 0.0, "end": 0.64, "text": "こんにちは", ...}
  ],
  "words": [
    {"word": "こんにちは", "start": 0.0, "end": 0.64},
    {"word": "私", "start": 1.44, "end": 1.44},
    {"word": "は", "start": 1.44, "end": 1.44},
    {"word": "IGPU", "start": 1.6, "end": 1.92}
  ]
}
```

- `segments` — `timestamp_granularities` に `segment` が含まれる場合
- `words` — `timestamp_granularities` に `word` が含まれる場合 (Forced Aligner使用)

**`srt`**:
```
1
00:00:00,000 --> 00:00:00,640
こんにちは

2
00:00:01,600 --> 00:00:01,920
IGPU
```

**`vtt`**:
```
WEBVTT

00:00:00.000 --> 00:00:00.640
こんにちは

00:00:01.600 --> 00:00:01.920
IGPU
```

#### Supported Languages

| Code | Language | Code | Language |
|---|---|---|---|
| `ja` | Japanese | `ko` | Korean |
| `en` | English | `ru` | Russian |
| `zh` | Chinese | `th` | Thai |
| `yue` | Cantonese | `vi` | Vietnamese |
| `ar` | Arabic | `tr` | Turkish |
| `de` | German | `hi` | Hindi |
| `fr` | French | `ms` | Malay |
| `es` | Spanish | `nl` | Dutch |
| `pt` | Portuguese | `sv` | Swedish |
| `id` | Indonesian | `da` | Danish |
| `it` | Italian | `fi` | Finnish |
| `pl` | Polish | `cs` | Czech |
| `fil` | Filipino | `fa` | Persian |
| `el` | Greek | `ro` | Romanian |
| `hu` | Hungarian | `mk` | Macedonian |

`language` を省略すると自動検出。

---

### WebSocket /v1/audio/stream

リアルタイムストリーミングASR。

**Client → Server:**

- **Text (JSON)**: 設定コマンド
  ```json
  {"command": "configure", "language": "ja", "accumulate": true}
  {"command": "reset"}
  ```
- **Binary**: 音声データ (wav, webm 等)

**Server → Client:**

```json
{"text": "こんにちは", "language": "japanese", "latency": 0.5, "audio_sec": 12.3}
```

accumulate=true の場合、全音声を蓄積して毎回全体を再文字起こし。

---

### GET /v1/models

```json
{
  "object": "list",
  "data": [{"id": "qwen3-asr", "object": "model", "created": 0, "owned_by": "local"}]
}
```

### GET /health

```json
{"status": "ok", "model": "Qwen/Qwen3-ASR-1.7B"}
```

---

## Client Examples

### curl

```bash
# Basic transcription
curl http://localhost:10000/v1/audio/transcriptions \
  -F file=@audio.wav \
  -F model=qwen3-asr

# With language + verbose timestamps
curl http://localhost:10000/v1/audio/transcriptions \
  -F file=@audio.wav \
  -F model=qwen3-asr \
  -F language=ja \
  -F response_format=verbose_json \
  -F "timestamp_granularities[]=word" \
  -F "timestamp_granularities[]=segment"

# SRT subtitles
curl http://localhost:10000/v1/audio/transcriptions \
  -F file=@audio.wav \
  -F response_format=srt
```

### Python (httpx)

```python
import httpx

# Multipart upload
with open("audio.wav", "rb") as f:
    resp = httpx.post(
        "http://localhost:10000/v1/audio/transcriptions",
        files={"file": ("audio.wav", f, "audio/wav")},
        data={"model": "qwen3-asr", "response_format": "json"},
    )
print(resp.json()["text"])
```

### Python (Base64 / JSON)

```python
import base64, httpx

audio_b64 = base64.b64encode(open("audio.wav", "rb").read()).decode()
resp = httpx.post(
    "http://localhost:10000/v1/audio/transcriptions",
    json={
        "file": f"data:audio/wav;base64,{audio_b64}",
        "model": "qwen3-asr",
        "response_format": "verbose_json",
        "timestamp_granularities": ["word", "segment"],
    },
)
data = resp.json()
print(data["text"])
for w in data.get("words", []):
    print(f"  {w['start']:.2f}-{w['end']:.2f}  {w['word']}")
```

### Python (OpenAI SDK互換)

```python
from openai import OpenAI

client = OpenAI(base_url="http://localhost:10000/v1", api_key="dummy")
with open("audio.wav", "rb") as f:
    result = client.audio.transcriptions.create(
        model="qwen3-asr",
        file=f,
        language="ja",
        response_format="verbose_json",
        timestamp_granularities=["word", "segment"],
    )
print(result.text)
```

### Python (Async concurrent)

```python
import asyncio, httpx

async def transcribe(client, path):
    audio = open(path, "rb").read()
    resp = await client.post(
        "http://localhost:10000/v1/audio/transcriptions",
        files=[("file", (path, audio, "audio/wav")),
               ("model", (None, "qwen3-asr", "text/plain"))],
    )
    return resp.json()["text"]

async def main():
    async with httpx.AsyncClient() as c:
        results = await asyncio.gather(
            transcribe(c, "file1.wav"),
            transcribe(c, "file2.wav"),
            transcribe(c, "file3.wav"),
        )
    for r in results:
        print(r)

asyncio.run(main())
```

### WebSocket (Python)

```python
import asyncio, websockets, json

async def realtime():
    async with websockets.connect("ws://localhost:10000/v1/audio/stream") as ws:
        await ws.send(json.dumps({
            "command": "configure",
            "language": "ja",
            "accumulate": True,
        }))
        print(json.loads(await ws.recv()))  # {"status": "configured", ...}

        # Send audio chunks
        audio = open("audio.wav", "rb").read()
        await ws.send(audio)
        result = json.loads(await ws.recv())
        print(result["text"])

asyncio.run(realtime())
```

---

## Files

| File | Description |
|---|---|
| `server_asr.py` | ASRサーバ本体 (FastAPI + 動的バッチング) |
| `client.py` | テストクライアント (単体/並列/全フォーマット) |
| `client_bench.py` | ベンチマーク (burst/rampup/staggered/sweep) |
| `ui.py` | Streamlit UI (ファイルアップロード/バッチテスト/比較) |
| `ui_realtime.py` | Streamlit リアルタイムASR UI (VAD + マイク入力) |
| `.env` | サーバ設定 |
| `.streamlit/config.toml` | Streamlit設定 (port=8503) |
| `requirements.txt` | Python依存パッケージ |

---

## Benchmark

`client_bench.py` でバッチ効率を測定できる。

```bash
# Sweep: burst vs rampup を 1→16 で比較
python client_bench.py --mode sweep --max 16

# Burst (同時発射): 理想的なバッチ効率
python client_bench.py --mode burst --max 8

# Ramp-up (段階的到着): 現実的なパターン
python client_bench.py --mode rampup --max 8 --delay 0.2

# Staggered (ランダム到着)
python client_bench.py --mode staggered --max 10 --window 5
```

### Benchmark Result Example

**Burst (ideal batching):**

| N | Wall | Req/s |
|---|---|---|
| 1 | 1.11s | 0.9 |
| 2 | 1.19s | 1.7 |
| 4 | 1.40s | 2.9 |
| 8 | 1.65s | **4.9** |

8件同時でも Wall 1.65s — バッチングによりスループットが線形にスケール。

### Tuning Tips

- `BATCH_TIMEOUT_SEC` をリクエスト到着間隔以上に設定するとバッチ効率向上 (レイテンシとのトレードオフ)
- `MAX_CONCURRENT_BATCHES=2` でパイプライン並列 (1バッチ推論中に次バッチを収集)
- `MAX_INFERENCE_BATCH_SIZE` はGPU VRAMに応じて調整
