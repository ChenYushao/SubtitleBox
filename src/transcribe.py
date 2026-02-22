"""
transcribe.py - 使用 mlx-whisper (Large V3) 轉錄日語音軌
"""
import subprocess
import tempfile
from dataclasses import dataclass, field
from pathlib import Path
from typing import List


@dataclass
class Segment:
    start: float   # 秒
    end: float     # 秒
    text: str      # 原文（日語）
    translated: str = field(default="")  # 翻譯後（中文）


VIDEO_EXTENSIONS = {".mp4", ".mkv", ".mov", ".avi", ".webm", ".m4v", ".flv"}
MLX_MODEL = "mlx-community/whisper-large-v3-mlx"

# Whisper initial prompt：引導模型輸出日語，抑制幻覺與英文混入
INITIAL_PROMPT = "日本語のアダルトビデオ。あっ、はぁ、んっ、うぁ、ふぁ、ひゃ。いや、やだ、やめて、ダメ、ダメです。気持ちいい、気持ちいいです、すごい、いいよ、もっと、もっとして、もっと奥まで、全部入れて、いっぱい出して。イクイク、イキそう、イッちゃう、中に出さないで、出さないで。大きい、硬い、濡れてる、恥ずかしい、見ないで、声出ちゃう。感じてる、感じちゃう、もう限界、エロい。お願い、許して、そこダメ、気持ちよすぎる、止まらない、ずっとして、激しくして。射精、中出し、フェラ、クンニ、おちんちん、乳首、性感帯、クリトリス。"


def extract_audio(video_path: Path, audio_path: Path) -> None:
    """用 ffmpeg 從影片抽取音軌為 wav，存到指定路徑"""
    print(f"[transcribe] 抽取音軌 → {audio_path.name}")
    cmd = [
        "ffmpeg", "-y",
        "-i", str(video_path),
        "-vn",
        "-ar", "16000",
        "-ac", "1",
        "-f", "wav",
        str(audio_path),
    ]
    result = subprocess.run(cmd, capture_output=True, text=True)
    if result.returncode != 0:
        raise RuntimeError(f"ffmpeg 音軌抽取失敗:\n{result.stderr}")
    print(f"[transcribe] 音檔已儲存: {audio_path}")


def transcribe(input_path: str | Path, audio_save_path: Path | None = None) -> List[Segment]:
    """
    轉錄影片或音訊檔案。

    Args:
        input_path: 影片或音訊檔路徑
        audio_save_path: 音檔儲存路徑（None 則用暫存檔，影片輸入才有效）

    Returns:
        List[Segment]，每個 Segment 含 start、end、text
    """
    import mlx_whisper
    import mlx.core as mx

    input_path = Path(input_path)
    if not input_path.exists():
        raise FileNotFoundError(f"找不到檔案: {input_path}")

    is_video = input_path.suffix.lower() in VIDEO_EXTENSIONS

    # 1. 抽音軌
    if is_video:
        if audio_save_path is None:
            tmp = tempfile.NamedTemporaryFile(suffix=".wav", delete=False)
            audio_path = Path(tmp.name)
            tmp.close()
            cleanup = True
        else:
            audio_path = audio_save_path
            cleanup = False
        if audio_path.exists():
            print(f"[transcribe] 音檔已存在，跳過抽取: {audio_path.name}")
        else:
            try:
                extract_audio(input_path, audio_path)
            except Exception:
                if cleanup:
                    audio_path.unlink(missing_ok=True)
                raise
    else:
        audio_path = input_path
        cleanup = False

    mx.set_cache_limit(100_000_000)  # 防止 word_timestamps memory leak
    try:
        _tokenizer = mlx_whisper.tokenizer.get_tokenizer(multilingual=True, language="ja")
        token_count = len(_tokenizer.encode(INITIAL_PROMPT))
        if token_count > 224:
            print(f"[transcribe] 警告：initial_prompt 超過 224 tokens（{token_count} tokens），Whisper 會截斷")
        print(f"[transcribe] 開始轉錄（mlx-whisper Large V3，prompt={token_count} tokens）...")
        result = mlx_whisper.transcribe(
            str(audio_path),
            path_or_hf_repo=MLX_MODEL,
            language="ja",
            initial_prompt=INITIAL_PROMPT,
            word_timestamps=True,
            fp16=True,
            verbose=False,
            compression_ratio_threshold=1.8,
            logprob_threshold=-1.0,
            no_speech_threshold=0.6,
            hallucination_silence_threshold=3.0,
            condition_on_previous_text=True,
            suppress_tokens="",
            temperature=(0.0, 0.2, 0.4, 0.6, 0.8, 1.0),
            best_of=5,
            prepend_punctuations="\"'¿([{-「『【〔（",
            append_punctuations="\"'.。,，!！?？:：\")]}、」』】〕）～…",
        )
        mx.clear_cache()

        all_segments: List[Segment] = [
            Segment(start=s["start"], end=s["end"], text=s["text"].strip())
            for s in result["segments"]
            if s["text"].strip()
        ]
        print(f"[transcribe] 完成，共 {len(all_segments)} 段")
        return all_segments
    finally:
        if cleanup:
            audio_path.unlink(missing_ok=True)
