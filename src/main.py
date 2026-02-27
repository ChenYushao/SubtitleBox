"""
main.py - SubtitleBox CLI 入口
"""
from enum import Enum
from pathlib import Path

import typer

app = typer.Typer(
    name="subtitlebox",
    help="本地影片日語字幕自動生成工具",
    add_completion=False,
)


class Backend(str, Enum):
    whisper = "whisper"
    qwen3 = "qwen3"
    both = "both"
    hybrid = "hybrid"


@app.command()
def process(
    target: str = typer.Argument(..., help="本地影片路徑、完整網址、或影片 ID（搭配 --missav）"),
    missav: bool = typer.Option(False, "--missav", help="將 target 視為 missav.ws 影片 ID"),
    download_only: bool = typer.Option(False, "--download-only", help="只下載影片，不轉錄翻譯"),
    hard_sub: bool = typer.Option(False, "--hard-sub", help="嵌入硬字幕（燒錄進畫面）"),
    srt_only: bool = typer.Option(False, "--srt-only", help="只輸出 SRT，不嵌入影片"),
    force: bool = typer.Option(False, "--force", "-f", help="強制重新轉錄，刪除已有的 segments/srt"),
    backend: Backend = typer.Option(Backend.whisper, "--backend", "-b", help="ASR 後端：whisper / qwen3 / both"),
    output_dir: Path = typer.Option(Path("output"), "--output-dir", "-o", help="輸出目錄"),
) -> None:
    """轉錄日語 → 翻譯中文 → 輸出 SRT（可選嵌入字幕）

    支援三種輸入方式：
      本地檔案：process video.mp4
      完整網址：process https://missav.ws/fc2-ppv-1234
      影片 ID： process fc2-ppv-1234 --missav

    ASR 後端（--backend）：
      whisper  Whisper Large V3，時間戳準確（預設）
      qwen3    Qwen3-ASR，日語辨識品質較好
      both     兩者都跑，各輸出一份 SRT 供比較
    """
    from .transcribe import transcribe
    from .translate import translate
    from .subtitle import build_srt, save_srt
    from .embed import embed_soft, embed_hard

    # 決定影片來源
    if missav:
        url = f"https://missav.ws/{target}"
        slug = target
        work_dir = output_dir / slug
        work_dir.mkdir(parents=True, exist_ok=True)
        video = _download(url, work_dir)
    elif target.startswith("http"):
        from urllib.parse import urlparse
        slug = urlparse(target).path.strip("/").split("/")[-1] or "video"
        work_dir = output_dir / slug
        work_dir.mkdir(parents=True, exist_ok=True)
        video = _download(target, work_dir)
    else:
        video = Path(target)
        if not video.exists():
            typer.echo(f"找不到檔案: {video}", err=True)
            raise typer.Exit(1)
        work_dir = output_dir / video.stem
        work_dir.mkdir(parents=True, exist_ok=True)

    if download_only:
        typer.echo(f"下載完成: {video}")
        return

    stem = video.stem

    import json
    import gzip as _gzip

    def _is_hallucination(text: str) -> bool:
        if len(text) < 20:
            return False
        ratio = len(text) / len(_gzip.compress(text.encode()))
        return ratio > 2.4

    def _load_or_transcribe(segments_path: Path, label: str, transcribe_fn, audio_path: Path) -> list:
        if segments_path.exists():
            typer.echo(f"已有轉錄結果，跳過 {label} 轉錄: {segments_path.name}")
            from .transcribe import Segment
            data = json.loads(segments_path.read_text(encoding="utf-8"))
            return [Segment(**d) for d in data]
        typer.echo(f"[{label}] 轉錄: {video.name}")
        segs = transcribe_fn(video, audio_save_path=audio_path)
        if not segs:
            typer.echo(f"[{label}] 未偵測到任何字幕段落", err=True)
            return []
        segments_path.write_text(
            json.dumps([{"start": s.start, "end": s.end, "text": s.text} for s in segs],
                       ensure_ascii=False, indent=2),
            encoding="utf-8",
        )
        typer.echo(f"[{label}] 轉錄結果: {segments_path.name}")
        return segs

    def _filter_and_translate(segs: list, label: str) -> tuple:
        filtered = [s for s in segs if not _is_hallucination(s.text)]
        dropped = len(segs) - len(filtered)
        if dropped:
            typer.echo(f"[{label}] 過濾幻覺 segments：{dropped} 段")
        typer.echo(f"[{label}] 翻譯 {len(filtered)} 段字幕...")
        translations = translate([s.text for s in filtered])
        return filtered, translations

    def _run_backend(label: str, transcribe_fn, segs_path: Path, srt_path: Path) -> None:
        if srt_path.exists():
            typer.echo(f"{label} SRT 已存在，跳過: {srt_path.name}")
            return
        segs = _load_or_transcribe(segs_path, label, transcribe_fn, audio_path)
        if not segs:
            typer.echo(f"{label} 無結果，跳過", err=True)
            return
        filtered, translations = _filter_and_translate(segs, label)
        srt_content = build_srt(filtered, translations)
        save_srt(srt_content, srt_path)
        typer.echo(f"{label} SRT: {srt_path}")

    audio_path = work_dir / f"{stem}.wav"

    run_whisper = backend in (Backend.whisper, Backend.both, Backend.hybrid)
    run_qwen3 = backend in (Backend.qwen3, Backend.both, Backend.hybrid)

    # ── 清除快取（--force）─────────────────────────────────────────────────
    if force:
        targets = [audio_path]
        if run_whisper:
            targets += [work_dir / f"{stem}_whisper_segments.json",
                        work_dir / f"{stem}_whisper.srt"]
        if run_qwen3:
            targets += [work_dir / f"{stem}_qwen3_segments.json",
                        work_dir / f"{stem}_qwen3.srt"]
        if backend == Backend.hybrid:
            targets += [work_dir / f"{stem}_hybrid.srt"]
        for p in targets:
            if p.exists():
                p.unlink()
                typer.echo(f"刪除: {p.name}")

    # ── 跑各路 ASR ─────────────────────────────────────────────────────────
    if run_whisper and backend != Backend.hybrid:
        _run_backend(
            "Whisper",
            transcribe,
            work_dir / f"{stem}_whisper_segments.json",
            work_dir / f"{stem}_whisper.srt",
        )

    if run_qwen3 and backend != Backend.hybrid:
        from .transcribe_qwen3 import transcribe_qwen3
        _run_backend(
            "Qwen3-ASR",
            transcribe_qwen3,
            work_dir / f"{stem}_qwen3_segments.json",
            work_dir / f"{stem}_qwen3.srt",
        )

    if backend == Backend.hybrid:
        hybrid_srt_path = work_dir / f"{stem}_hybrid.srt"
        if hybrid_srt_path.exists():
            typer.echo(f"Hybrid SRT 已存在，跳過: {hybrid_srt_path.name}")
        else:
            from .transcribe_qwen3 import transcribe_qwen3 as _tq3
            from .translate import merge_with_llm
            whisper_segs = _load_or_transcribe(
                work_dir / f"{stem}_whisper_segments.json", "Whisper", transcribe, audio_path
            )
            qwen3_segs = _load_or_transcribe(
                work_dir / f"{stem}_qwen3_segments.json", "Qwen3-ASR",
                _tq3, audio_path,
            )
            if whisper_segs and qwen3_segs:
                typer.echo("[Hybrid] LLM 合併中（Whisper 時間戳 + Qwen3 文字）...")
                merged = merge_with_llm(whisper_segs, qwen3_segs)
                filtered, translations = _filter_and_translate(merged, "Hybrid")
                srt_content = build_srt(filtered, translations)
                save_srt(srt_content, hybrid_srt_path)
                typer.echo(f"Hybrid SRT: {hybrid_srt_path}")

    if srt_only:
        return

    # ── 嵌入字幕（單一路才嵌入）───────────────────────────────────────────
    if backend == Backend.both:
        typer.echo("both 模式不嵌入影片，請自行選擇 SRT 後重跑")
        return

    if run_whisper:
        srt_path = work_dir / f"{stem}_whisper.srt"
    else:
        srt_path = work_dir / f"{stem}_qwen3.srt"
    if not srt_path.exists():
        typer.echo(f"SRT 不存在，無法嵌入: {srt_path.name}", err=True)
        raise typer.Exit(1)

    typer.echo("嵌入字幕...")
    out_video = work_dir / f"{stem}_subtitled.mp4"
    if hard_sub:
        embed_hard(video, srt_path, out_video)
    else:
        embed_soft(video, srt_path, out_video)
    typer.echo(f"影片已輸出: {out_video}")


def _merge_segments(qwen3_segs: list, whisper_segs: list, threshold: float = 15.0) -> list:
    """
    Qwen3 segments + Whisper segments → 合併列表：
    - Qwen3 段 duration <= threshold：保留（Qwen3 文字 + Qwen3 時間戳）
    - Qwen3 段 duration >  threshold：換成同時間範圍的 Whisper segments
    """
    from .transcribe import Segment

    result = []
    for seg in qwen3_segs:
        dur = seg.end - seg.start
        if dur <= threshold:
            result.append(seg)
        else:
            overlapping = [w for w in whisper_segs if w.end > seg.start and w.start < seg.end]
            if overlapping:
                result.extend(overlapping)
            else:
                result.append(seg)

    result.sort(key=lambda s: s.start)
    return result


def _download(url: str, output_dir: Path) -> Path:
    from .download import download
    typer.echo(f"下載: {url}")
    return download(url, output_dir)


if __name__ == "__main__":
    app()
