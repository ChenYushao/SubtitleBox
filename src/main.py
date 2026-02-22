"""
main.py - SubtitleBox CLI 入口
"""
from pathlib import Path

import typer

app = typer.Typer(
    name="subtitlebox",
    help="本地影片日語字幕自動生成工具",
    add_completion=False,
)


@app.command()
def process(
    target: str = typer.Argument(..., help="本地影片路徑、完整網址、或影片 ID（搭配 --missav）"),
    missav: bool = typer.Option(False, "--missav", help="將 target 視為 missav.ws 影片 ID"),
    download_only: bool = typer.Option(False, "--download-only", help="只下載影片，不轉錄翻譯"),
    hard_sub: bool = typer.Option(False, "--hard-sub", help="嵌入硬字幕（燒錄進畫面）"),
    srt_only: bool = typer.Option(False, "--srt-only", help="只輸出 SRT，不嵌入影片"),
    force: bool = typer.Option(False, "--force", "-f", help="強制重新轉錄，刪除已有的 segments/raw/srt"),
    output_dir: Path = typer.Option(Path("output"), "--output-dir", "-o", help="輸出目錄"),
) -> None:
    """轉錄日語 → 翻譯中文 → 輸出 SRT（可選嵌入字幕）

    支援三種輸入方式：
      本地檔案：process video.mp4
      完整網址：process https://missav.ws/fc2-ppv-1234
      影片 ID： process fc2-ppv-1234 --missav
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

    # 1. 轉錄（若已有 segments.json 則跳過）
    import json
    segments_path = work_dir / f"{stem}_segments.json"

    if force:
        for p in [segments_path, work_dir / f"{stem}_raw.json", work_dir / f"{stem}.srt",
                  work_dir / f"{stem}.wav"]:
            if p.exists():
                p.unlink()
                typer.echo(f"刪除: {p.name}")
    if segments_path.exists():
        typer.echo(f"已有轉錄結果，跳過轉錄: {segments_path.name}")
        from .transcribe import Segment
        data = json.loads(segments_path.read_text(encoding="utf-8"))
        segments = [Segment(**d) for d in data]
    else:
        typer.echo(f"轉錄: {video.name}")
        audio_path = work_dir / f"{stem}.wav"
        segments = transcribe(video, audio_save_path=audio_path)

        if not segments:
            typer.echo("未偵測到任何字幕段落，請確認影片有日語音軌", err=True)
            raise typer.Exit(1)

        # 儲存完整 segments（含時間戳，供重跑翻譯用）
        segments_path.write_text(
            json.dumps([{"start": s.start, "end": s.end, "text": s.text} for s in segments],
                       ensure_ascii=False, indent=2),
            encoding="utf-8",
        )
        typer.echo(f"轉錄結果: {segments_path.name}")

    # 2. 過濾幻覺 segments（gzip 壓縮比 > 2.4）
    import gzip as _gzip
    def _is_hallucination(text: str) -> bool:
        if len(text) < 20:
            return False
        ratio = len(text) / len(_gzip.compress(text.encode()))
        return ratio > 2.4

    filtered = [s for s in segments if not _is_hallucination(s.text)]
    dropped = len(segments) - len(filtered)
    if dropped:
        typer.echo(f"過濾幻覺 segments：{dropped} 段")
    segments = filtered

    # 3. 翻譯
    typer.echo(f"翻譯 {len(segments)} 段字幕...")
    translations = translate([seg.text for seg in segments])

    # 4. 組合 SRT
    srt_content = build_srt(segments, translations)
    srt_path = work_dir / f"{stem}.srt"
    save_srt(srt_content, srt_path)
    typer.echo(f"SRT 已儲存: {srt_path}")

    if srt_only:
        return

    # 5. 嵌入字幕
    typer.echo("嵌入字幕...")
    out_video = work_dir / f"{stem}_subtitled.mp4"
    if hard_sub:
        embed_hard(video, srt_path, out_video)
    else:
        embed_soft(video, srt_path, out_video)

    typer.echo(f"影片已輸出: {out_video}")


def _download(url: str, output_dir: Path) -> Path:
    from .download import download
    typer.echo(f"下載: {url}")
    return download(url, output_dir)


if __name__ == "__main__":
    app()
