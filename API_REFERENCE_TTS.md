# Qwen3-TTS API Server Guide

## 目次

1. [概要](#概要)
2. [アーキテクチャ](#アーキテクチャ)
3. [セットアップ](#セットアップ)
4. [サーバーの起動](#サーバーの起動)
5. [設定リファレンス](#設定リファレンス)
6. [API リファレンス](#api-リファレンス)
7. [クライアント例 (Python)](#クライアント例-python)
8. [curl によるテスト例](#curl-によるテスト例)
9. [自動テスト (test_server_client.py)](#自動テスト)
10. [Streamlit テスト UI (streamlit_client.py)](#streamlit-テスト-ui)
11. [トラブルシューティング](#トラブルシューティング)

---

## 概要

Qwen3-TTS API Server は、Qwen3-TTS モデルを REST API として提供する FastAPI ベースのサーバーです。

- **Voice Design (VD)**: テキストでボイスの特徴を指示して音声合成
- **Voice Cloning (VC)**: リファレンス音声からボイスをクローンして合成
- 動的バッチ処理による効率的な推論
- **自動文分割 (Auto-split)**: 句読点でテキストを分割し、マルチバッチで高速処理
- KV キャッシュ付きボイスレジストリ (登録・再利用・自動キャッシュ)
- OpenAI TTS API 互換のエンドポイント設計

## アーキテクチャ

```
Client (httpx / curl / Streamlit UI)
  │
  ▼
FastAPI App (app.py)
  ├── POST /v1/audio/speech       ── 音声合成 (auto-split 対応)
  ├── POST /v1/audio/voices/register ── ボイス登録
  ├── GET  /v1/audio/voices       ── ボイス一覧
  ├── DELETE /v1/audio/voices/{id} ── ボイス削除
  └── GET  /health                ── ヘルスチェック
  │
  ├── VoiceRegistry (voice_registry.py)
  │     LRU 二重インデックス (voice_id / content_hash)
  │
  ├── ModelWorker [voice_design] (worker.py)
  │     ├── Qwen3TTSModel (VoiceDesign)
  │     └── DynamicBatcher → worker thread
  │
  └── ModelWorker [voice_clone] (worker.py)
        ├── Qwen3TTSModel (Base)
        └── DynamicBatcher → worker thread
```

### Auto-split の処理フロー

```
Client: "今日はいい天気ですね。明日も晴れるといいな。"
  │
  ▼ split_chars=["。", "、"] で分割
  ├── Segment 1: "今日はいい天気ですね。"
  └── Segment 2: "明日も晴れるといいな。"
  │
  ▼ 同一 prefix_cache で個別に TTSRequest を生成
  ├── TTSRequest(text="今日はいい天気ですね。", prefix_cache=shared)
  └── TTSRequest(text="明日も晴れるといいな。", prefix_cache=shared)
  │
  ▼ DynamicBatcher が同一バッチに収集
  ▼ GPU でバッチ推論
  │
  ▼ 結果を順番に np.concatenate
  └── 単一の音声ファイルとして返却
```

### ファイル構成

| ファイル | 役割 |
|----------|------|
| `server_tts.py` | エントリポイント (`python server_tts.py` で起動) |
| `qwen_tts/server/app.py` | FastAPI アプリ、ルーティング、lifespan、auto-split |
| `qwen_tts/server/worker.py` | モデルロード、バッチ推論ワーカースレッド |
| `qwen_tts/server/batcher.py` | 動的バッチ収集 (サイズ・時間制限) |
| `qwen_tts/server/voice_registry.py` | ボイスの LRU キャッシュストア |
| `qwen_tts/server/config.py` | pydantic-settings ベースの設定 |
| `qwen_tts/server/schemas.py` | リクエスト・レスポンスの Pydantic モデル |
| `qwen_tts/server/audio_formats.py` | 波形 → WAV/FLAC/MP3/OPUS/PCM エンコード |
| `qwen_tts/server/main.py` | モジュール起動用エントリポイント |

---

## セットアップ

### 依存パッケージ

```bash
# サーバー (必須)
pip install fastapi uvicorn pydantic-settings

# テスト
pip install httpx soundfile

# Streamlit UI
pip install streamlit httpx
```

### モデルの準備

HuggingFace からモデルをダウンロードしておく (初回起動時に自動ダウンロードも可):

```bash
# VoiceDesign モデル
huggingface-cli download Qwen/Qwen3-TTS-12Hz-1.7B-VoiceDesign

# VoiceClone モデル (Base)
huggingface-cli download Qwen/Qwen3-TTS-12Hz-1.7B-Base

# 0.6B モデル (軽量版)
huggingface-cli download Qwen/Qwen3-TTS-12Hz-0.6B-Base
```

---

## サーバーの起動

### 基本起動

```bash
# 推奨: プロジェクトルートから直接起動
python server_tts.py

# または モジュールとして起動
python -m qwen_tts.server.main
```

デフォルトで `http://0.0.0.0:8000` にバインドされます。

### 環境変数で設定

```bash
# ポート変更
PORT=8080 python server_tts.py

# VoiceDesign のみ (VoiceClone 無効)
ENABLE_VOICE_CLONE=false python server_tts.py

# ローカルのモデルパスを指定
VOICE_DESIGN_MODEL_PATH=/models/VoiceDesign \
VOICE_CLONE_MODEL_PATH=/models/Base \
python server_tts.py

# マルチ GPU (VD を GPU 0、VC を GPU 1)
VOICE_DESIGN_DEVICE=cuda:0 \
VOICE_CLONE_DEVICE=cuda:1 \
python server_tts.py

# torch.compile 有効化 (Code Predictor の推論を高速化)
USE_COMPILE=true python server_tts.py
```

### .env ファイル

プロジェクトルートに `.env` を配置すると自動的に読み込まれます:

```dotenv
# .env
VOICE_DESIGN_MODEL_PATH=Qwen/Qwen3-TTS-12Hz-1.7B-VoiceDesign
VOICE_CLONE_MODEL_PATH=Qwen/Qwen3-TTS-12Hz-1.7B-Base
VOICE_DESIGN_DEVICE=cuda:0
VOICE_CLONE_DEVICE=cuda:0
ATTN_IMPLEMENTATION=sdpa
ENABLE_VOICE_DESIGN=true
ENABLE_VOICE_CLONE=true
MAX_BATCH_SIZE=8
MAX_BATCH_WAIT_MS=50
MAX_VOICE_CACHE_SIZE=64
DEFAULT_TEMPERATURE=0.9
DEFAULT_TOP_K=50
DEFAULT_TOP_P=0.95
DEFAULT_REPETITION_PENALTY=1.06
DEFAULT_MAX_NEW_TOKENS=512
USE_COMPILE=true
HOST=0.0.0.0
PORT=8000
LOG_LEVEL=info
```

### 起動確認

```bash
curl http://localhost:8000/health
```

正常時レスポンス例:

```json
{
  "status": "ok",
  "registered_voices": 0,
  "voice_design_queue": 0,
  "voice_clone_queue": 0,
  "gpu_0_free_mb": 20480,
  "gpu_0_total_mb": 24576
}
```

---

## 設定リファレンス

すべての設定は環境変数または `.env` で指定できます。

| 環境変数 | デフォルト | 説明 |
|----------|-----------|------|
| `VOICE_DESIGN_MODEL_PATH` | `Qwen/Qwen3-TTS-12Hz-1.7B-VoiceDesign` | VD モデルパス (HF ID or ローカル) |
| `VOICE_CLONE_MODEL_PATH` | `Qwen/Qwen3-TTS-12Hz-1.7B-Base` | VC モデルパス |
| `VOICE_DESIGN_DEVICE` | `cuda:0` | VD モデルのデバイス |
| `VOICE_CLONE_DEVICE` | `cuda:0` | VC モデルのデバイス |
| `ATTN_IMPLEMENTATION` | `sdpa` | Attention 実装 (`sdpa`, `flash_attention_2`, `eager`) |
| `ENABLE_VOICE_DESIGN` | `true` | VD モデルを有効にするか |
| `ENABLE_VOICE_CLONE` | `true` | VC モデルを有効にするか |
| `USE_COMPILE` | `false` | `torch.compile` で Code Predictor ループ全体を高速化 |
| `MAX_BATCH_SIZE` | `8` | 動的バッチの最大サイズ |
| `MAX_BATCH_WAIT_MS` | `50` | バッチ収集の最大待機時間 (ms) |
| `MAX_VOICE_CACHE_SIZE` | `64` | ボイスレジストリの最大エントリ数 (LRU) |
| `DEFAULT_TEMPERATURE` | `0.9` | 生成時のデフォルト temperature |
| `DEFAULT_TOP_K` | `50` | デフォルト top_k |
| `DEFAULT_TOP_P` | `1.0` | デフォルト top_p |
| `DEFAULT_REPETITION_PENALTY` | `1.05` | デフォルト repetition_penalty |
| `DEFAULT_MAX_NEW_TOKENS` | `2048` | 最大生成トークン数 |
| `HOST` | `0.0.0.0` | バインドアドレス |
| `PORT` | `8000` | バインドポート |
| `LOG_LEVEL` | `info` | ログレベル |

---

## API リファレンス

### POST /v1/audio/speech

テキストから音声を合成します。ボイスの指定方法は 2 通り:

- **voice** (登録済み voice_id を指定)
- **Instant モード** (instruct または ref_audio をリクエスト内で直接指定)

#### リクエスト

```json
{
  "model": "voice-design",
  "input": "こんにちは、今日はいい天気ですね。明日も晴れるといいですね。",
  "instruct": "A young female voice with a cheerful tone.",
  "response_format": "wav",
  "language": "Auto",
  "auto_split": true,
  "split_chars": ["。", "、"]
}
```

| フィールド | 型 | 必須 | デフォルト | 説明 |
|------------|-----|------|-----------|------|
| `model` | string | Yes | — | `voice-design`, `voice-clone`, `tts-1` (VD alias), `tts-1-hd` (VC alias) |
| `input` | string | Yes | — | 合成するテキスト |
| `response_format` | string | No | `wav` | `wav`, `flac`, `mp3`, `opus`, `pcm` |
| `language` | string | No | `Auto` | `Auto`, `zh`, `en`, `ja`, `ko` |
| `voice` | string | No | — | 登録済み voice_id |
| `instruct` | string | No | — | VD: ボイスの特徴を記述 (voice 未指定時に必要) |
| `ref_audio` | string | No | — | VC: リファレンス音声の base64 (voice 未指定時に必要) |
| `ref_text` | string | No | — | VC: リファレンスのトランスクリプト (ICL モード有効化) |
| `x_vector_only_mode` | bool | No | `false` | VC: x-vector のみ使用 |
| `auto_split` | bool | No | `true` | テキストを句読点で自動分割してバッチ処理 |
| `split_chars` | list[string] | No | `["。","、",".",",","!","?","！","？"]` | 分割に使用する文字リスト |

#### Auto-split の動作

`auto_split: true` の場合、`input` テキストを `split_chars` で指定された文字で分割し、各セグメントを個別の TTS リクエストとしてバッチ処理します。結果は自動的に元の順序で結合され、単一の音声ファイルとして返却されます。

分割時、区切り文字は前のセグメントに付加されます:
- `"今日は晴れ。明日は雨。"` → `["今日は晴れ。", "明日は雨。"]`

サーバーログに分割の詳細が出力されます:
```
Auto-split: 3 segments from input (45 chars)
  [1/3] こんにちは、
  [2/3] 今日はいい天気ですね。
  [3/3] 明日も晴れるといいですね。
Auto-split: concatenated 3 segments, total 4.52s
```

#### レスポンス

- **200**: 音声バイナリ (`Content-Type: audio/wav` 等)
- **400**: パラメータエラー
- **404**: voice_id が見つからない
- **503**: 指定モデルが無効
- **504**: 生成タイムアウト

### POST /v1/audio/voices/register

ボイスを事前登録します (KV キャッシュを事前計算)。

#### リクエスト

```json
{
  "mode": "voice_design",
  "instruct": "A calm male narrator voice.",
  "voice_id": "my-narrator",
  "language": "Auto"
}
```

| フィールド | 型 | 必須 | 説明 |
|------------|-----|------|------|
| `mode` | string | Yes | `voice_design` or `voice_clone` |
| `voice_id` | string | No | 自動生成する場合は省略 |
| `instruct` | string | VD 必須 | ボイスの特徴 |
| `ref_audio` | string | VC 必須 | base64 音声 |
| `ref_text` | string | No | ICL 用テキスト |
| `x_vector_only_mode` | bool | No | x-vector のみ (default: false) |
| `language` | string | No | default: `Auto` |

#### レスポンス (200)

```json
{
  "voice_id": "my-narrator",
  "mode": "voice_design",
  "prefix_len": 142,
  "content_hash": "a1b2c3d4e5f6...",
  "message": "Voice registered successfully."
}
```

### GET /v1/audio/voices

登録済みボイスの一覧を返します。

```json
{
  "voices": [
    {
      "voice_id": "my-narrator",
      "mode": "voice_design",
      "prefix_len": 142,
      "language": "Auto",
      "is_icl_mode": false,
      "content_hash": "a1b2c3d4e5f6..."
    }
  ]
}
```

### DELETE /v1/audio/voices/{voice_id}

指定ボイスを削除します。

- **200**: `{"message": "Voice 'xxx' deleted."}`
- **404**: 該当ボイスなし

### GET /health

サーバーの状態を返します。

```json
{
  "status": "ok",
  "registered_voices": 2,
  "voice_design_queue": 0,
  "voice_clone_queue": 0,
  "gpu_0_free_mb": 20480,
  "gpu_0_total_mb": 24576
}
```

---

## クライアント例 (Python)

### 基本: Voice Design (instant)

```python
import httpx

BASE_URL = "http://localhost:8000"

# シンプルな音声合成
resp = httpx.post(f"{BASE_URL}/v1/audio/speech", json={
    "model": "voice-design",
    "input": "Hello, this is a test.",
    "instruct": "A young female voice with a cheerful tone.",
}, timeout=120)

with open("output.wav", "wb") as f:
    f.write(resp.content)
print(f"Saved {len(resp.content)} bytes")
```

### Auto-split で長文を高速処理

```python
import httpx

BASE_URL = "http://localhost:8000"

# 長い文章を句読点で分割してバッチ処理
resp = httpx.post(f"{BASE_URL}/v1/audio/speech", json={
    "model": "voice-design",
    "input": "今日はとてもいい天気ですね。桜も咲き始めて、春の訪れを感じます。週末はお花見に行きたいと思っています。",
    "instruct": "A gentle Japanese female narrator.",
    "auto_split": True,
    "split_chars": ["。", "、"],
}, timeout=120)

with open("output_split.wav", "wb") as f:
    f.write(resp.content)
print(f"Saved {len(resp.content)} bytes")
```

### Auto-split を無効化

```python
# 分割せずに一括処理 (短いテキストや分割が不要な場合)
resp = httpx.post(f"{BASE_URL}/v1/audio/speech", json={
    "model": "voice-design",
    "input": "Hello world",
    "instruct": "A calm male voice.",
    "auto_split": False,
}, timeout=120)
```

### Voice Clone (xvec)

```python
import base64
import httpx

BASE_URL = "http://localhost:8000"

# リファレンス音声を読み込み
with open("reference.wav", "rb") as f:
    ref_b64 = base64.b64encode(f.read()).decode()

resp = httpx.post(f"{BASE_URL}/v1/audio/speech", json={
    "model": "voice-clone",
    "input": "この声をクローンしています。",
    "ref_audio": ref_b64,
    "x_vector_only_mode": True,
}, timeout=120)

with open("clone_output.wav", "wb") as f:
    f.write(resp.content)
```

### Voice Clone (ICL - 高品質)

```python
import base64
import httpx

BASE_URL = "http://localhost:8000"

with open("reference.wav", "rb") as f:
    ref_b64 = base64.b64encode(f.read()).decode()

resp = httpx.post(f"{BASE_URL}/v1/audio/speech", json={
    "model": "voice-clone",
    "input": "ICL モードで高品質な音声クローンを行います。",
    "ref_audio": ref_b64,
    "ref_text": "リファレンス音声のトランスクリプトをここに記述します。",
}, timeout=120)

with open("clone_icl_output.wav", "wb") as f:
    f.write(resp.content)
```

### ボイスの事前登録と再利用

```python
import httpx

BASE_URL = "http://localhost:8000"

# 1. ボイスを登録 (KV キャッシュを事前計算)
reg = httpx.post(f"{BASE_URL}/v1/audio/voices/register", json={
    "mode": "voice_design",
    "instruct": "A professional Japanese female announcer.",
    "voice_id": "announcer",
})
print(reg.json())
# {"voice_id": "announcer", "mode": "voice_design", "prefix_len": 142, ...}

# 2. 登録済みボイスで音声合成 (prefix_cache 再利用で高速)
resp = httpx.post(f"{BASE_URL}/v1/audio/speech", json={
    "model": "voice-design",
    "input": "登録済みボイスを使った音声合成です。",
    "voice": "announcer",
}, timeout=120)

with open("announcer_output.wav", "wb") as f:
    f.write(resp.content)

# 3. ボイス一覧を確認
voices = httpx.get(f"{BASE_URL}/v1/audio/voices")
for v in voices.json()["voices"]:
    print(f"  {v['voice_id']} ({v['mode']}) prefix_len={v['prefix_len']}")

# 4. ボイスを削除
httpx.delete(f"{BASE_URL}/v1/audio/voices/announcer")
```

### 並列リクエスト (asyncio)

```python
import asyncio
import httpx

BASE_URL = "http://localhost:8000"

async def synthesize(text: str, filename: str):
    async with httpx.AsyncClient(timeout=120) as client:
        resp = await client.post(f"{BASE_URL}/v1/audio/speech", json={
            "model": "voice-design",
            "input": text,
            "instruct": "A calm narrator voice.",
            "auto_split": True,
        })
        with open(filename, "wb") as f:
            f.write(resp.content)
        print(f"Saved {filename} ({len(resp.content)} bytes)")

async def main():
    await asyncio.gather(
        synthesize("最初のテキストです。", "output_1.wav"),
        synthesize("二番目のテキストです。", "output_2.wav"),
        synthesize("三番目のテキストです。", "output_3.wav"),
    )

asyncio.run(main())
```

### 出力フォーマットの指定

```python
import httpx

BASE_URL = "http://localhost:8000"

# MP3 で出力
resp = httpx.post(f"{BASE_URL}/v1/audio/speech", json={
    "model": "voice-design",
    "input": "MP3 format output.",
    "instruct": "A male voice.",
    "response_format": "mp3",
}, timeout=120)

with open("output.mp3", "wb") as f:
    f.write(resp.content)

# 対応フォーマット: wav, mp3, flac, opus, pcm
```

---

## curl によるテスト例

### Voice Design (instant)

```bash
curl -X POST http://localhost:8000/v1/audio/speech \
  -H "Content-Type: application/json" \
  -d '{
    "model": "voice-design",
    "input": "Hello, this is a test.",
    "instruct": "A young female voice with a cheerful tone."
  }' \
  --output output.wav
```

### Auto-split 付き

```bash
curl -X POST http://localhost:8000/v1/audio/speech \
  -H "Content-Type: application/json" \
  -d '{
    "model": "voice-design",
    "input": "今日はいい天気ですね。明日も晴れるといいな。散歩に行きましょう。",
    "instruct": "A gentle Japanese female voice.",
    "auto_split": true,
    "split_chars": ["。"]
  }' \
  --output output_split.wav
```

### Auto-split 無効

```bash
curl -X POST http://localhost:8000/v1/audio/speech \
  -H "Content-Type: application/json" \
  -d '{
    "model": "voice-design",
    "input": "Short text without splitting.",
    "instruct": "A male voice.",
    "auto_split": false
  }' \
  --output output_nosplit.wav
```

### Voice Clone (xvec)

```bash
REF_B64=$(base64 -w0 reference.wav)

curl -X POST http://localhost:8000/v1/audio/speech \
  -H "Content-Type: application/json" \
  -d "{
    \"model\": \"voice-clone\",
    \"input\": \"This is voice cloning test.\",
    \"ref_audio\": \"$REF_B64\",
    \"x_vector_only_mode\": true
  }" \
  --output clone_output.wav
```

### Voice Clone (ICL)

```bash
REF_B64=$(base64 -w0 reference.wav)

curl -X POST http://localhost:8000/v1/audio/speech \
  -H "Content-Type: application/json" \
  -d "{
    \"model\": \"voice-clone\",
    \"input\": \"This is ICL voice cloning.\",
    \"ref_audio\": \"$REF_B64\",
    \"ref_text\": \"This is the reference transcript.\"
  }" \
  --output clone_icl_output.wav
```

### ボイス登録

```bash
curl -X POST http://localhost:8000/v1/audio/voices/register \
  -H "Content-Type: application/json" \
  -d '{
    "mode": "voice_design",
    "instruct": "A calm narrator voice.",
    "voice_id": "narrator"
  }'
```

### 登録済みボイスで音声合成

```bash
curl -X POST http://localhost:8000/v1/audio/speech \
  -H "Content-Type: application/json" \
  -d '{
    "model": "voice-design",
    "input": "Using registered voice.",
    "voice": "narrator"
  }' \
  --output narrator_output.wav
```

### ボイス一覧

```bash
curl http://localhost:8000/v1/audio/voices | python -m json.tool
```

### ボイス削除

```bash
curl -X DELETE http://localhost:8000/v1/audio/voices/narrator
```

### ヘルスチェック

```bash
curl http://localhost:8000/health | python -m json.tool
```

---

## 自動テスト

`test_server_client.py` は 21 テストケースを含むスタンドアロンのテストスクリプトです。

### Mock モード (デフォルト)

GPU 不要。ModelWorker をモックし、FastAPI を ASGI トランスポートでインプロセス実行します。

```bash
python test_server_client.py
```

```
=== Qwen3-TTS API Server Tests (mock mode) ===

[PASS] 1. Health check                          (2980ms)  voices=0
[PASS] 2. VD instant mode                       (52ms)  audio=15404B WAV
[PASS] 3. VD auto-cache hit                     (103ms)  cache reused, voices=1
  ...
[PASS] 20. Staggered timing (single model)      (553ms)  #0@0ms=51ms ...
[PASS] 21. Staggered timing (mixed VD+VC)       (453ms)  DE#0@0ms=51ms ...

=== Results: 21/21 passed, 0 failed ===
```

### E2E モード

実モデルをロードしたサーバーをサブプロセスで起動し、httpx でテストします。

```bash
# デフォルト (VD + VC、ポート 8000)
python test_server_client.py --e2e

# カスタムポート
python test_server_client.py --e2e --port 8765

# VoiceDesign のみ
python test_server_client.py --e2e --no-voice-clone
```

### テスト一覧

| # | テスト名 | 検証内容 |
|---|---------|---------|
| 1 | Health check | `GET /health` が status=ok を返す |
| 2 | VD instant mode | instruct 指定 → 音声生成 |
| 3 | VD auto-cache hit | 同一 instruct の再リクエスト → キャッシュ再利用 |
| 4 | Register VD voice | ボイス登録 → voice_id, prefix_len 取得 |
| 5 | Speech with registered voice | 登録済み voice_id で音声生成 |
| 6 | List voices | 登録済みボイス一覧の確認 |
| 7 | Delete voice | ボイス削除 → 再利用で 404 |
| 8 | VC instant (xvec) | ref_audio + x_vector_only → 音声生成 |
| 9 | VC instant (ICL) | ref_audio + ref_text → ICL 音声生成 |
| 10 | Register VC voice | VC ボイス登録 |
| 11 | Error: unknown model | 不明モデル名 → 400 |
| 12 | Error: missing instruct | VD で instruct なし → 400 |
| 13 | Error: missing ref_audio | VC で ref_audio なし → 400 |
| 14 | Error: voice not found | 存在しない voice_id → 404 |
| 15 | Error: model disabled | 無効モデルへのリクエスト → 503 |
| 16 | Audio format: WAV | `Content-Type: audio/wav` |
| 17 | Audio format: FLAC | `Content-Type: audio/flac` |
| 18 | Audio format: PCM | `Content-Type: application/octet-stream` |
| 19 | Concurrent requests | 4 並列リクエスト → 全成功 |
| 20 | Staggered timing (single) | 時間差 6 リクエスト → バッチ境界を跨いで全成功 |
| 21 | Staggered timing (mixed) | VD/VC 混在時間差リクエスト → ワーカー間で正しく振り分け |

---

## Streamlit テスト UI

ブラウザベースの対話的テスト UI です。

### 起動

```bash
streamlit run streamlit_client.py
```

ブラウザで `http://localhost:8501` が自動的に開きます。

### 画面構成

```
┌─────────────────────────────────────────────────────┐
│  Sidebar                │  Main Area                │
│  ───────                │                           │
│  Server URL             │  [Voice Design] [Voice    │
│  [Connect]              │   Cloning] [Voice Mgmt]   │
│                         │   [History]               │
│  ● Connected            │                           │
│  Voices: 3              │  ┌──────────┬──────────┐  │
│  VD Queue: 0            │  │Configure │ Result   │  │
│                         │  │          │          │  │
│  ── Registered Voices   │  │ Preset ▼ │ ✅ Gen.  │  │
│  VD my-voice pfx=142    │  │ Instruct │ ▶ Audio  │  │
│  VC clone-01 pfx=98     │  │ Text     │          │  │
│                         │  │ Lang/Fmt │          │  │
│                         │  │ [Generate]│         │  │
│                         │  └──────────┴──────────┘  │
└─────────────────────────────────────────────────────┘
```

### 使い方の流れ (典型例)

#### Voice Design で試す

```
1. Sidebar で Base URL を確認 → [Connect] クリック
2. Voice Design タブを開く
3. Preset から "Cheerful young woman" を選択
4. テキストに「こんにちは、音声合成のテストです。」と入力
5. Language: Auto, Format: wav
6. [Generate] クリック → 音声が右カラムに表示
7. ▶ で再生
```

#### Voice Cloning で試す

```
1. Voice Cloning タブを開く
2. リファレンス音声 (WAV/MP3/FLAC) をアップロード
3. (オプション) Reference text にリファレンスのトランスクリプトを入力
4. テキストに合成したい文を入力
5. [Generate] クリック
```

#### ボイスを登録して再利用

```
1. Voice Management タブ → 左カラムで新規登録
2. Mode: voice_design, Instruct 入力, Voice ID: "my-voice"
3. [Register VD Voice] クリック
4. Voice Design タブ → Voice source: "Registered voice" → "my-voice" 選択
5. テキスト入力 → [Generate] (キャッシュ済みで高速)
```

---

## トラブルシューティング

### サーバーが起動しない

| 症状 | 原因と対処 |
|------|-----------|
| `ModuleNotFoundError: pydantic_settings` | `pip install pydantic-settings` |
| `CUDA out of memory` | VD/VC を別 GPU に分ける (`VOICE_DESIGN_DEVICE=cuda:0 VOICE_CLONE_DEVICE=cuda:1`)、または片方を無効化 (`ENABLE_VOICE_CLONE=false`) |
| `Address already in use` | ポートを変更 (`PORT=8080`) または既存プロセスを停止 |

### リクエストが失敗する

| HTTP | 原因 |
|------|------|
| 400 | パラメータ不足 (instruct / ref_audio なし)、不明な model 名 |
| 404 | 存在しない voice_id を指定 |
| 503 | 指定した model が無効 (`ENABLE_VOICE_CLONE=false` など) |
| 504 | 生成タイムアウト (120 秒超過)。テキストが長すぎる場合は `auto_split` を有効にするか `DEFAULT_MAX_NEW_TOKENS` を増やす |

### Mock テストが失敗する

- `torch` が CPU のみでもインストールされていれば動作します
- `soundfile` が必要: `pip install soundfile`

### Streamlit UI が接続できない

- サーバーが起動済みか確認 (`curl http://localhost:8000/health`)
- Sidebar の Base URL がサーバーのアドレスと一致しているか確認
- [Connect] ボタンを押して接続状態を更新
