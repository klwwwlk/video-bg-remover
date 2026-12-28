"""Export the cut-out subject as MP4 / transparent WebM / GIF / PNG sequence / APNG."""
from __future__ import annotations

import os
import shutil
import subprocess
import zipfile
from concurrent.futures import ThreadPoolExecutor
from typing import Callable

import cv2
import numpy as np

from .utils import parse_color, run

FMT_MP4 = "MP4（影片＋背景）"
FMT_WEBM = "透明 WebM"
FMT_GIF = "GIF"
FMT_PNG = "PNG 序列（ZIP）"
FMT_APNG = "動態 PNG（APNG）"
ALL_FORMATS = [FMT_MP4, FMT_WEBM, FMT_GIF, FMT_PNG, FMT_APNG]

BG_PRESETS = {"綠幕": (0, 255, 0), "藍幕": (0, 71, 187), "白色": (255, 255, 255), "黑色": (0, 0, 0)}
BG_CUSTOM_COLOR = "自訂顏色"
BG_BLUR = "模糊原背景"
BG_IMAGE = "自訂背景圖片"
BG_MODES = list(BG_PRESETS) + [BG_CUSTOM_COLOR, BG_BLUR, BG_IMAGE]

EVEN = "scale=trunc(iw/2)*2:trunc(ih/2)*2"


def _cover(img: np.ndarray, w: int, h: int) -> np.ndarray:
    ih, iw = img.shape[:2]
    s = max(w / iw, h / ih)
    nw, nh = max(w, int(round(iw * s))), max(h, int(round(ih * s)))
    img = cv2.resize(img, (nw, nh), interpolation=cv2.INTER_AREA)
    x, y = (nw - w) // 2, (nh - h) // 2
    return img[y:y + h, x:x + w]


def make_static_background(bg_mode: str, h: int, w: int, color=None, image: np.ndarray | None = None) -> np.ndarray | None:
    """Precompute static background once before the frame loop (returns None for per-frame blur)."""
    if bg_mode == BG_BLUR:
        return None
    if bg_mode == BG_IMAGE and image is not None:
        if image.ndim == 2:
            image = cv2.cvtColor(image, cv2.COLOR_GRAY2RGB)
        return _cover(image[..., :3], w, h)
    c = parse_color(color) if bg_mode == BG_CUSTOM_COLOR else BG_PRESETS.get(bg_mode, (0, 255, 0))
    return np.full((h, w, 3), c, dtype=np.uint8)


def make_background(bg_mode: str, rgb: np.ndarray, color=None, image: np.ndarray | None = None) -> np.ndarray:
    h, w = rgb.shape[:2]
    if bg_mode == BG_BLUR:
        return cv2.GaussianBlur(rgb, (0, 0), sigmaX=max(h, w) / 40)
    return make_static_background(bg_mode, h, w, color=color, image=image)  # type: ignore[return-value]


def composite(rgb: np.ndarray, alpha: np.ndarray, bg: np.ndarray) -> np.ndarray:
    a = alpha[..., None]
    return (rgb.astype(np.float32) * a + bg.astype(np.float32) * (1 - a)).round().astype(np.uint8)


def export_all(
    files: list[str],
    alpha_fn: Callable[[int, np.ndarray], np.ndarray | tuple[np.ndarray, np.ndarray]],
    fps: float,
    out_dir: str,
    formats: list[str],
    bg_mode: str = "綠幕",
    bg_color=None,
    bg_image: np.ndarray | None = None,
    audio: str | None = None,
    keep_audio: bool = True,
    gif_transparent: bool = True,
    gif_fps: int = 15,
    gif_width: int = 480,
    name: str = "output",
    progress: Callable[[float, str], None] | None = None,
) -> list[str]:
    """Render every frame and encode the requested formats. Returns output file paths.

    `alpha_fn(i, rgb)` may return either `alpha` (float32 HxW) or `(clean_rgb, alpha)`.
    """
    if not formats:
        raise ValueError("請至少選擇一種輸出格式")
    os.makedirs(out_dir, exist_ok=True)
    tmp = os.path.join(out_dir, "_tmp")
    shutil.rmtree(tmp, ignore_errors=True)
    rgba_dir, comp_dir = os.path.join(tmp, "rgba"), os.path.join(tmp, "comp")
    need_rgba = any(f in formats for f in (FMT_WEBM, FMT_PNG, FMT_APNG)) or (FMT_GIF in formats and gif_transparent)
    need_comp = FMT_MP4 in formats or (FMT_GIF in formats and not gif_transparent)
    if need_rgba:
        os.makedirs(rgba_dir)
    if need_comp:
        os.makedirs(comp_dir)

    from .video_io import read_rgb

    # Precompute static background once instead of resizing/allocating on every frame
    static_bg = None
    if need_comp and files:
        sample = read_rgb(files[0])
        static_bg = make_static_background(bg_mode, sample.shape[0], sample.shape[1], bg_color, bg_image)

    def work(i: int):
        rgb = read_rgb(files[i])
        res = alpha_fn(i, rgb)
        if isinstance(res, tuple):
            rgb_out, alpha = res
        else:
            rgb_out, alpha = rgb, res
        if need_rgba:
            a8 = (alpha * 255).round().astype(np.uint8)
            bgra = np.dstack([cv2.cvtColor(rgb_out, cv2.COLOR_RGB2BGR), a8])
            cv2.imwrite(os.path.join(rgba_dir, f"{i:05d}.png"), bgra, [cv2.IMWRITE_PNG_COMPRESSION, 3])
        if need_comp:
            bg = static_bg if static_bg is not None else cv2.GaussianBlur(rgb, (0, 0), sigmaX=max(rgb.shape[:2]) / 40)
            out = composite(rgb_out, alpha, bg)
            cv2.imwrite(os.path.join(comp_dir, f"{i:05d}.jpg"), cv2.cvtColor(out, cv2.COLOR_RGB2BGR),
                        [cv2.IMWRITE_JPEG_QUALITY, 95])

    n = len(files)
    with ThreadPoolExecutor(max_workers=max(2, (os.cpu_count() or 2))) as ex:
        for k, _ in enumerate(ex.map(work, range(n)), 1):
            if progress and (k % 5 == 0 or k == n):
                progress(0.7 * k / n, f"處理影格 {k}/{n}")

    fr = f"{fps:.5f}"
    use_audio = bool(keep_audio and audio and os.path.exists(audio))
    outputs: list[str] = []

    def step(p, msg):
        if progress:
            progress(p, msg)

    if FMT_MP4 in formats:
        step(0.75, "編碼 MP4…")
        out = os.path.join(out_dir, f"{name}.mp4")
        cmd = ["ffmpeg", "-y", "-v", "error", "-framerate", fr, "-i", os.path.join(comp_dir, "%05d.jpg")]
        if use_audio:
            cmd += ["-i", audio, "-map", "0:v", "-map", "1:a", "-c:a", "aac", "-shortest"]
        cmd += ["-vf", EVEN, "-c:v", "libx264", "-preset", "medium", "-crf", "18", "-pix_fmt", "yuv420p",
                "-movflags", "+faststart", out]
        run(cmd)
        outputs.append(out)

    if FMT_WEBM in formats:
        step(0.82, "編碼透明 WebM…")
        out = os.path.join(out_dir, f"{name}_transparent.webm")
        cmd = ["ffmpeg", "-y", "-v", "error", "-framerate", fr, "-i", os.path.join(rgba_dir, "%05d.png")]
        if use_audio:
            cmd += ["-i", audio, "-map", "0:v", "-map", "1:a", "-c:a", "libopus", "-shortest"]
        cmd += ["-vf", f"{EVEN},format=yuva420p", "-c:v", "libvpx-vp9", "-pix_fmt", "yuva420p", "-b:v", "0",
                "-crf", "28", "-auto-alt-ref", "0", "-row-mt", "1", "-deadline", "good", "-cpu-used", "4", out]
        run(cmd)
        outputs.append(out)

    scale = f"fps={int(gif_fps)},scale='min({int(gif_width)},iw)':-1:flags=lanczos"
    if FMT_GIF in formats:
        step(0.9, "產生 GIF…")
        out = os.path.join(out_dir, f"{name}.gif")
        if gif_transparent:
            src = os.path.join(rgba_dir, "%05d.png")
            fc = (f"{scale},split[a][b];[a]palettegen=reserve_transparent=1:stats_mode=full[p];"
                  f"[b][p]paletteuse=dither=sierra2_4a:alpha_threshold=128")
        else:
            src = os.path.join(comp_dir, "%05d.jpg")
            fc = f"{scale},split[a][b];[a]palettegen=stats_mode=full[p];[b][p]paletteuse=dither=sierra2_4a"
        run(["ffmpeg", "-y", "-v", "error", "-framerate", fr, "-i", src, "-filter_complex", fc, "-loop", "0", out])
        outputs.append(out)

    if FMT_APNG in formats:
        step(0.94, "產生動態 PNG…")
        out = os.path.join(out_dir, f"{name}_animated.png")
        run(["ffmpeg", "-y", "-v", "error", "-framerate", fr, "-i", os.path.join(rgba_dir, "%05d.png"),
             "-vf", scale, "-plays", "0", "-f", "apng", out])
        outputs.append(out)

    if FMT_PNG in formats:
        step(0.97, "打包 PNG 序列…")
        out = os.path.join(out_dir, f"{name}_png_frames.zip")
        with zipfile.ZipFile(out, "w", zipfile.ZIP_STORED) as z:
            for f in sorted(os.listdir(rgba_dir)):
                z.write(os.path.join(rgba_dir, f), arcname=f"{name}_{f}")
        outputs.append(out)

    shutil.rmtree(tmp, ignore_errors=True)
    step(1.0, "完成")
    return outputs


class PreviewWriter:
    """Pipe RGB frames into a small H.264 preview video."""

    def __init__(self, path: str, w: int, h: int, fps: float):
        self.w, self.h = w, h
        self.proc = subprocess.Popen(
            ["ffmpeg", "-y", "-v", "error", "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{w}x{h}",
             "-r", f"{fps:.5f}", "-i", "-", "-c:v", "libx264", "-preset", "veryfast", "-crf", "26",
             "-pix_fmt", "yuv420p", "-movflags", "+faststart", path],
            stdin=subprocess.PIPE, stderr=subprocess.PIPE)

    def write(self, rgb: np.ndarray):
        if rgb.shape[1] != self.w or rgb.shape[0] != self.h:
            rgb = cv2.resize(rgb, (self.w, self.h), interpolation=cv2.INTER_AREA)
        self.proc.stdin.write(np.ascontiguousarray(rgb).tobytes())

    def close(self):
        self.proc.stdin.close()
        self.proc.wait()
        if self.proc.returncode != 0:
            raise RuntimeError(self.proc.stderr.read().decode(errors="ignore")[-800:])
