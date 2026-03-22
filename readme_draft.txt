Qwen3-TTS, ASRをサーバしたものです。
バイブスで作ったので、バグは大量にあると思います。

このレポの特徴は
TTS
・OpenAI互換APIベースサーバ
・動的pre-fill cache
動的にPre-fill履歴をキャッシュし、一部の処理をスキップします。
・マルチバッチ推論

ASR
・OpenAI互換APIベースサーバ
・マルチバッチ推論





インストールステップ

0. Linux環境を想定 (Ubuntu 24.04), conda環境をおすすめします

1. ハードウェアに合ったPytorchをインストール
pytorch torchvision torchaudioが必要です。

2.このレポをgit clone

2. pip install -e .



使い方

環境変数
tts: tts.env
asr: asr.env

サーバ起動
python server_tts.py
python server_asr.py

テストUI
python tts_ui.py
python asr_ui.py


---

## TTS Client

### 基本

```bash
# Voice Design (デフォルト音声)
python client_tts.py "こんにちは、世界！"

# Voice Design (音声を説明で指定)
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

# SRT字幕として保存
python client_asr.py asr_example.wav --format srt -o subtitles.srt

# VTT字幕として保存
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
