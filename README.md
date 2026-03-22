# Qwen3-Speech

Qwen3-TTS と Qwen3-ASR を OpenAI 互換 API サーバとして提供するパッケージです。

> バイブスで作ったので、バグは大量にあると思います。Issue / PR 歓迎です。

## 特徴

### TTS (Text-to-Speech)

- OpenAI 互換 API (`/v1/audio/speech`)
- **Voice Design**: テキストで音声の特徴を指示して合成
- **Voice Cloning**: リファレンス音声からクローン合成
- 動的 Pre-fill Cache — 同一ボイスの KV キャッシュを自動保持し、prefix 計算をスキップ
- 動的バッチ推論 — リクエストを自動集約してまとめて処理
- 自動文分割 — 句読点でテキストを分割し、マルチバッチで高速処理

### ASR (Automatic Speech Recognition)

- OpenAI 互換 API (`/v1/audio/transcriptions`)
- 動的バッチ推論 — 複数リクエストを自動集約
- Forced Aligner によるワードレベルタイムスタンプ
- WebSocket ストリーミング対応
- SRT / VTT 字幕出力

## 必要環境

- Linux (Ubuntu 24.04 で動作確認済み)
- Python >= 3.12
- ROCm,CUDA 対応 GPU
- conda 環境推奨

## インストール

### 1. PyTorch のインストール

ハードウェアに合った PyTorch をインストールしてください。`pytorch`, `torchvision`, `torchaudio` が必要です。

```bash
# 例: CUDA 12.4
pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu124
```

### 2. パッケージのインストール

```bash
git clone https://github.com/OpenMOSE/qwen3-speech
cd qwen3-speech
pip install -e .
```

## 設定

環境変数は `.env` ファイルで管理します。

| ファイル | 用途 | デフォルトポート |
|---|---|---|
| `tts.env` | TTS サーバ設定 | 10500 |
| `asr.env` | ASR サーバ設定 | 10000 |

詳細は各ファイルのコメントを参照してください。

### TTS 主要設定 (`tts.env`)

```bash
VOICE_DESIGN_MODEL_PATH=Qwen/Qwen3-TTS-12Hz-1.7B-VoiceDesign
VOICE_CLONE_MODEL_PATH=Qwen/Qwen3-TTS-12Hz-1.7B-Base
VOICE_DESIGN_DEVICE=cuda:0
VOICE_CLONE_DEVICE=cuda:0
PORT=10500
```

### ASR 主要設定 (`asr.env`)

```bash
ASR_MODEL_PATH=Qwen/Qwen3-ASR-1.7B
FORCED_ALIGNER_PATH=Qwen/Qwen3-ForcedAligner-0.6B
DEVICE=cuda:0
PORT=10000
```

## 使い方

### サーバ起動

```bash
# TTS サーバ
python server_tts.py

# ASR サーバ
python server_asr.py
```

### テスト UI (Streamlit)

```bash
# TTS テスト UI
streamlit run tts_ui.py

# ASR テスト UI
streamlit run asr_ui.py
```

---

## TTS Client

### 基本

```bash
# Voice Design (デフォルト音声)
python client_tts.py "こんにちは、世界！"

# 音声を説明で指定
python client_tts.py "Hello!" --voice-design "A deep male voice, authoritative and calm."

# 出力形式・ファイル名指定
python client_tts.py "テスト" --format mp3 -o test.mp3

# 登録済みボイスID指定
python client_tts.py "テスト" --voice my-voice-id

# サーバーURL指定
python client_tts.py "テスト" --server http://localhost:10500
```

### オプション一覧

| オプション | デフォルト | 説明 |
|---|---|---|
| `text` (位置引数) | 必須 | 合成するテキスト |
| `--server` | `http://localhost:10500` | サーバーURL |
| `--voice-design` | `A natural female voice, clear and calm.` | Voice Design の音声説明 |
| `--voice` | なし | 登録済みボイスID |
| `--format` | `wav` | 出力形式 (`wav`, `mp3`, `flac`, `opus`, `pcm`) |
| `--language` | 自動検出 | 言語指定 (`zh`, `en`, `ja` 等) |
| `-o`, `--output` | `output.<format>` | 出力ファイルパス |

---

## ASR Client

### 基本

```bash
# デフォルト (verbose_json, word+segment タイムスタンプ付き)
python client_asr.py asr_example.wav

# 言語ヒント指定
python client_asr.py asr_example.wav --language ja

# テキストのみ出力
python client_asr.py asr_example.wav --format text

# SRT 字幕として保存
python client_asr.py asr_example.wav --format srt -o subtitles.srt

# VTT 字幕として保存
python client_asr.py asr_example.wav --format vtt -o subtitles.vtt

# サーバーURL指定
python client_asr.py asr_example.wav --server http://localhost:10000
```

### オプション一覧

| オプション | デフォルト | 説明 |
|---|---|---|
| `file` (位置引数) | 必須 | 音声ファイルパス |
| `--server` | `http://localhost:10000` | サーバーURL |
| `--format` | `verbose_json` | 出力形式 (`json`, `text`, `verbose_json`, `srt`, `vtt`) |
| `--language` | 自動検出 | 言語ヒント (`ja`, `en`, `zh` 等) |
| `--timestamps` | `word segment` | タイムスタンプ粒度 (`word`, `segment`) |
| `-o`, `--output` | なし | 結果をファイルに保存 |

---

## API リファレンス

詳細な API 仕様については以下を参照してください。

- [TTS API リファレンス](API_REFERENCE_TTS.md)
- [ASR API リファレンス](API_REFERENCE_ASR.md)

### クイックリファレンス

#### TTS: 音声合成

```bash
curl http://localhost:10500/v1/audio/speech \
  -X POST -H "Content-Type: application/json" \
  -d '{"model":"voice-design","input":"こんにちは","instruct":"A warm female voice."}' \
  --output output.wav
```

#### ASR: 音声認識

```bash
curl http://localhost:10000/v1/audio/transcriptions \
  -F file=@asr_example.wav \
  -F model=qwen3-asr \
  -F response_format=verbose_json
```

#### ヘルスチェック

```bash
curl http://localhost:10500/health   # TTS
curl http://localhost:10000/health   # ASR
```

## ライセンス

Apache-2.0
