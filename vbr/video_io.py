"""Probe videos and extract frames / audio with ffmpeg."""
from __future__ import annotations

import glob
import json
import os
import shutil

import cv2
import numpy as np

from .utils import run


def probe(path: str) -> dict:
    out = run(["ffprobe", "-v", "error", "-print_format", "json", "-show_streams", "-show_format", path])
    info = json.loads(out)
    streams = info.get("streams", [])
    v = next((s for s in streams if s.get("codec_type") == "video"), None)
    if v is None:
        raise ValueError("檔案中找不到影片軌")

    def _rate(s: str) -> float:
        try:
            n, d = s.split("/")
            return float(n) / float(d) if float(d) else 0.0
        except (ValueError, ZeroDivisionError):
            return 0.0

    fps = _rate(v.get("avg_frame_rate", "0/0")) or _rate(v.get("r_frame_rate", "0/0")) or 30.0
    if fps > 120:
        fps = 30.0
    duration = float(info.get("format", {}).get("duration") or v.get("duration") or 0)
    return {
        "fps": fps,
        "duration": duration,
        "width": int(v.get("width", 0)),
        "height": int(v.get("height", 0)),
        "has_audio": any(s.get("codec_type") == "audio" for s in streams),
    }


def extract(src: str, work_dir: str, start: float = 0, end: float = 0, fps: float | None = None,
            max_side: int = 720, max_frames: int = 300) -> dict:
    """Extract JPEG frames (00000.jpg ...) into work_dir/frames and the audio track.

    Frames are resized so the longer side is at most `max_side`. If the clip would
    have more than `max_frames` frames, the FPS is reduced automatically.
    """
    info = probe(src)
    total = info["duration"]
    start = max(0.0, float(start or 0))
    end = float(end or 0)
    if end <= 0 or (total and end > total):
        end = total
    if end and start >= end:
        raise ValueError("開始時間必須小於結束時間")
    seg = (end - start) if end else 0.0

    target_fps = float(fps) if fps else info["fps"]
    notes = []
    if seg and seg * target_fps > max_frames:
        new_fps = max(1.0, max_frames / seg)
        notes.append(f"⚠️ 影格數會超過上限 {max_frames}，已自動把 FPS 從 {target_fps:.1f} 降為 {new_fps:.1f}"
                     f"（可縮短片段或調高上限）")
        target_fps = new_fps

    frames_dir = os.path.join(work_dir, "frames")
    shutil.rmtree(frames_dir, ignore_errors=True)
    os.makedirs(frames_dir, exist_ok=True)

    m = int(max_side)
    vf = (f"fps={target_fps:.5f},"
          f"scale=w='if(gte(iw,ih),min(iw,{m}),-2)':h='if(gte(iw,ih),-2,min(ih,{m}))':flags=lanczos,"
          f"scale=trunc(iw/2)*2:trunc(ih/2)*2")
    # Use -ss + -t (duration) after -i for frame-accurate trimming and tighter A/V sync.
    trim = []
    if start > 0:
        trim += ["-ss", f"{start:.3f}"]
    if seg > 0:
        trim += ["-t", f"{seg:.3f}"]
    run(["ffmpeg", "-y", "-v", "error", "-i", src, *trim, "-vf", vf, "-frames:v", str(int(max_frames)),
         "-q:v", "2", "-start_number", "0", os.path.join(frames_dir, "%05d.jpg")])

    files = sorted(glob.glob(os.path.join(frames_dir, "*.jpg")))
    if not files:
        raise ValueError("無法從影片中讀出任何影格，請確認時間範圍")
    h, w = cv2.imread(files[0]).shape[:2]

    audio = None
    if info["has_audio"]:
        audio = os.path.join(work_dir, "audio.m4a")
        actual_dur = len(files) / max(target_fps, 0.1)
        a_trim = []
        if start > 0:
            a_trim += ["-ss", f"{start:.3f}"]
        a_trim += ["-t", f"{actual_dur:.3f}"]
        try:
            run(["ffmpeg", "-y", "-v", "error", "-i", src, *a_trim, "-vn", "-c:a", "aac", "-b:a", "160k", audio])
        except RuntimeError:
            audio = None

    return {"files": files, "frames_dir": frames_dir, "n": len(files), "fps": target_fps,
            "width": w, "height": h, "audio": audio, "notes": notes, "source_info": info}


def read_rgb(path: str) -> np.ndarray:
    img = cv2.imread(path, cv2.IMREAD_COLOR)
    if img is None:
        raise FileNotFoundError(path)
    return cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
