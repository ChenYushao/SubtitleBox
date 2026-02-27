# CLAUDE.md

This file provides guidance to Claude Code when working with code in this repository.

## 專案概述

SubtitleBox 是一個本地影片日語字幕自動生成工具。
- 輸入：本地影片檔案（日語音軌）
- 流程：Whisper 轉錄日語 → Qwen3:14b 翻譯成中文 → 輸出 SRT → 嵌入影片
- 翻譯模型：本地 Ollama，模型名稱 `qwen3:14b`
- 轉錄後端：mlx-whisper（Apple Silicon 優化）

## 主要指令

```bash
# 處理單一影片，輸出 SRT
uv run python -m src.main process <影片路徑>

# 處理並自動嵌入字幕（軟字幕）
uv run python -m src.main process <影片路徑> --embed

# 處理並嵌入硬字幕（燒錄進畫面）
uv run python -m src.main process <影片路徑> --embed --hard-sub

# 只輸出 SRT，不嵌入
uv run python -m src.main process <影片路徑> --srt-only
```

## 核心流程

```
本地影片（mp4/mkv/etc.）
  ↓ ffmpeg 抽取音軌（若輸入為影片）
  ↓ mlx-whisper（language="ja"）→ segments（含時間戳）
  ↓ Qwen3:14b 批次翻譯（每批 10 segments，保留上下文）
  ↓ 組合 SRT 檔案
  ↓ [可選] ffmpeg 嵌入影片
```

## 專案結構

```
SubtitleBox/
├── src/
│   ├── main.py          # CLI 入口（使用 argparse 或 typer）
│   ├── transcribe.py    # Whisper 轉錄，語言固定 ja，輸出 List[Segment]
│   ├── translate.py     # Ollama Qwen3:14b 翻譯，批次處理
│   ├── subtitle.py      # 組合 SRT 格式，處理時間戳格式化
│   └── embed.py         # ffmpeg 嵌入字幕（軟/硬字幕）
├── output/              # 預設輸出目錄（SRT 和處理後影片）
├── pyproject.toml
└── CLAUDE.md
```

## 模組規格

### transcribe.py
- 使用 `mlx_whisper`，model: `mlx-community/whisper-large-v3-mlx`
- `language="ja"`，`word_timestamps=False`（segment-level 時間戳即可）
- 回傳 `List[Segment]`，每個 Segment 包含 `start`, `end`, `text`
- 支援直接輸入影片檔（內部用 ffmpeg 抽音軌到暫存檔）

### translate.py
- 透過 Ollama HTTP API（`http://localhost:11434`）呼叫 `qwen3:14b`
- **批次翻譯**：每批 10 個 segments，整批送給模型，保留上下文連貫性
- Prompt 設計：要求模型只輸出譯文，不加解釋，保持原始分行數量
- 回傳與輸入等長的 `List[str]`（中文譯文）

### subtitle.py
- 輸入：`List[Segment]`（含時間戳）+ `List[str]`（中文譯文）
- 輸出：標準 SRT 格式字串，時間格式 `HH:MM:SS,mmm`
- 提供 `save_srt(content, output_path)` 工具函式

### embed.py
- 軟字幕：`ffmpeg -i video -i sub.srt -c copy -c:s mov_text output.mp4`
- 硬字幕：`ffmpeg -i video -vf "subtitles=sub.srt:force_style='FontName=Noto Sans CJK TC,FontSize=20'" output.mp4`
- 硬字幕需確認系統有安裝支援中文的字型

## 資料結構

```python
@dataclass
class Segment:
    start: float   # 秒
    end: float     # 秒
    text: str      # 原文（日語）
    translated: str = ""  # 翻譯後（中文）
```

## 環境與依賴

```toml
# pyproject.toml 應包含
[project]
dependencies = [
    "mlx-whisper",     # 轉錄
    "httpx",           # Ollama API 呼叫
    "typer",           # CLI
]
```

系統需求：
- `ffmpeg`（`brew install ffmpeg`）
- `ollama`（已安裝，`qwen3:14b` 已下載）
- Apple Silicon（mlx-whisper 需要）

## 翻譯 Prompt 範例

```
你是一個專業的日語轉中文字幕翻譯員。
以下是 {n} 段日語字幕，請逐行翻譯成繁體中文。
規則：
- 只輸出譯文，不加任何解釋或編號
- 每行對應一段字幕，保持行數與輸入相同
- 保持自然的口語表達

{segments}
```

## 輸出規則

- SRT 預設輸出到 `output/<原檔名>.srt`
- 嵌入後的影片輸出到 `output/<原檔名>_subtitled.mp4`
- 不覆蓋原始影片

## Claude Code 協作提醒

- NEVER add Claude Code attribution in commit messages
- Commit messages 用中文
- 使用 `uv run` 執行所有指令
