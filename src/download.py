"""
download.py - 從網址下載影片（支援 missav 等使用 JS packer 混淆影片 URL 的網站）
"""
import re
import subprocess
from pathlib import Path
from urllib.parse import urlparse


def _decode_packer(encoded: str, base: int, keys: list[str]) -> str:
    """解碼 p,a,c,k,e,r 混淆的 JS 字串"""
    def replace_word(match: re.Match) -> str:
        word = match.group(0)
        try:
            idx = int(word, base)
            return keys[idx] if idx < len(keys) and keys[idx] else word
        except ValueError:
            return word

    return re.sub(r'\b\w+\b', replace_word, encoded)


def _extract_m3u8_from_page(url: str) -> str:
    """
    從頁面 HTML 提取 m3u8 URL。
    使用 curl_cffi 繞過 Cloudflare，解碼 JS packer 得到影片來源。
    """
    from curl_cffi import requests

    print(f"[download] 抓取頁面: {url}")
    r = requests.get(url, impersonate="chrome")
    if r.status_code != 200:
        raise RuntimeError(f"頁面請求失敗: HTTP {r.status_code}")

    # 找 p,a,c,k,e,r 混淆片段
    # 格式: return p}('encoded_str', base, count, 'k1|k2|...'.split('|'), 0, {})
    match = re.search(
        r"return p\}\('((?:[^'\\]|\\.)*)',\s*(\d+),\s*\d+,\s*'([\w|]+)'\.split\('",
        r.text,
    )
    if not match:
        raise RuntimeError("找不到 JS packer，此頁面可能不支援自動解析")

    encoded = match.group(1).replace("\\'", "'")
    base = int(match.group(2))
    keys = match.group(3).split("|")

    decoded = _decode_packer(encoded, base, keys)

    # 從解碼結果提取 m3u8 URL
    # decoded 類似: source='https://...playlist.m3u8';source842='...720p/video.m3u8';source1280='...1080p/video.m3u8'
    urls = re.findall(r"https?://[^\s'\"]+\.m3u8", decoded)
    if not urls:
        raise RuntimeError(f"解碼後找不到 m3u8 URL，decoded: {decoded[:200]}")

    # 優先使用 playlist（主 manifest）
    for u in urls:
        if "playlist" in u:
            return u

    return urls[0]


def _best_quality_from_playlist(playlist_url: str) -> tuple[str, str]:
    """
    解析 HLS playlist，回傳最高畫質的 (m3u8_url, quality_label)。
    例如 ('https://.../1080p/video.m3u8', '1080p')
    """
    from curl_cffi import requests

    r = requests.get(playlist_url, impersonate="chrome")
    base_url = playlist_url.rsplit("/", 1)[0]

    # 解析各畫質 stream
    QUALITY_ORDER = ["1080p", "720p", "480p", "360p"]
    streams: dict[str, str] = {}  # quality -> url

    for line in r.text.splitlines():
        line = line.strip()
        if line and not line.startswith("#"):
            for q in QUALITY_ORDER:
                if q in line:
                    full_url = line if line.startswith("http") else f"{base_url}/{line}"
                    streams[q] = full_url
                    break

    for q in QUALITY_ORDER:
        if q in streams:
            print(f"[download] 選擇畫質: {q}")
            return streams[q], q

    # fallback: 直接用 playlist
    return playlist_url, "best"


def _ytdlp_download(m3u8_url: str, output_path: Path) -> None:
    """用 yt-dlp 下載 HLS 串流（對非標準片段格式相容性較好）"""
    cmd = [
        "yt-dlp",
        m3u8_url,
        "-o", str(output_path),
        "--no-part",
        "-q", "--no-warnings",
    ]
    print(f"[download] 下載中...")
    result = subprocess.run(cmd, capture_output=True, text=True)
    if result.returncode != 0:
        raise RuntimeError(f"yt-dlp 下載失敗:\n{result.stderr[-2000:]}")


def download(url: str, output_dir: Path) -> Path:
    """
    從網址下載影片，回傳下載後的檔案路徑。

    支援：
    - 直接 m3u8/mp4 URL
    - missav 等使用 JS packer 的頁面 URL

    Args:
        url: 影片頁面網址或直接媒體 URL
        output_dir: 下載目標目錄

    Returns:
        下載完成的影片 Path
    """
    output_dir.mkdir(parents=True, exist_ok=True)

    # 判斷是直接媒體 URL 還是頁面 URL
    if url.endswith(".m3u8") or url.endswith(".mp4"):
        playlist_url = url
        slug = urlparse(url).path.split("/")[-1].split(".")[0]
    else:
        playlist_url = _extract_m3u8_from_page(url)
        slug = urlparse(url).path.strip("/").split("/")[-1] or "video"

    m3u8_url, quality = _best_quality_from_playlist(playlist_url)
    output_path = output_dir / f"{slug}_{quality}.mp4"
    _ytdlp_download(m3u8_url, output_path)

    print(f"[download] 完成: {output_path.name}")
    return output_path
