"""Download the original video file from a social-media link (Instagram, Threads,
Facebook, TikTok, YouTube, X ...) using yt-dlp."""
from __future__ import annotations

import glob
import os
import shutil


class DownloadError(RuntimeError):
    pass


def download_video(
    url: str,
    out_dir: str,
    cookies_path: str | None = None,
    item: int = 1,
    timeout: int = 30,
) -> str:
    """Download the best-quality video of `url` into `out_dir` and return the file path.

    item: for carousel / multi-video posts, which video (1-based) to take.
    cookies_path: Netscape cookies.txt for sites that require login (e.g. Instagram).
    timeout: socket timeout in seconds so hung connections never block the queue forever.
    """
    import yt_dlp

    url = (url or "").strip()
    if not url.startswith(("http://", "https://")):
        raise DownloadError("請貼上完整的網址（以 http:// 或 https:// 開頭）")

    shutil.rmtree(out_dir, ignore_errors=True)
    os.makedirs(out_dir, exist_ok=True)
    opts = {
        "outtmpl": os.path.join(out_dir, "source.%(ext)s"),
        # Prefer mp4/h264 for maximum compatibility, fall back to anything.
        "format": "bv*[ext=mp4]+ba[ext=m4a]/bv*+ba/b[ext=mp4]/b",
        "merge_output_format": "mp4",
        "playlist_items": str(max(1, int(item or 1))),
        "quiet": True,
        "no_warnings": True,
        "noprogress": True,
        "retries": 3,
        "fragment_retries": 3,
        "socket_timeout": int(timeout),
    }
    if cookies_path:
        opts["cookiefile"] = cookies_path

    try:
        with yt_dlp.YoutubeDL(opts) as ydl:
            ydl.extract_info(url, download=True)
    except Exception as e:  # yt_dlp raises its own DownloadError subclasses
        msg = str(e)
        hint = ""
        low = msg.lower()
        if any(k in low for k in ("login", "cookies", "rate-limit", "private", "401", "403", "not available")):
            hint = ("\n\n💡 這個網站需要登入或暫時擋下了請求。請在「進階：cookies」上傳你帳號的 cookies.txt 後再試，"
                    "或先把影片存到手機再直接上傳。")
        elif "timed out" in low or "timeout" in low:
            hint = "\n\n💡 連線逾時，網站沒有回應。請再試一次，或先把影片存到手機再直接上傳。"
        elif "no video" in low:
            hint = "\n\n💡 這則貼文可能沒有影片（只有照片），或輪播中的第幾則設定錯了。"
        raise DownloadError(f"下載失敗：{msg[-600:]}{hint}") from e

    files = [f for f in glob.glob(os.path.join(out_dir, "source.*")) if not f.endswith((".part", ".ytdl"))]
    if not files:
        raise DownloadError("下載完成但找不到影片檔，這則貼文可能沒有影片。")
    return max(files, key=os.path.getsize)
