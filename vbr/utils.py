"""Shared helpers (subprocess, color parsing, disk cleanup, Gradio compat, hardware detection)."""
from __future__ import annotations

import gc
import inspect
import os
import shutil
import subprocess
from typing import Any


def run(cmd: list[str]) -> str:
    """Run a command, raising a readable error (with stderr tail) on failure."""
    proc = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
    if proc.returncode != 0:
        raise RuntimeError(f"指令執行失敗：{cmd[0]}\n{proc.stderr[-1500:]}")
    return proc.stdout


def parse_color(value, default=(0, 255, 0)) -> tuple[int, int, int]:
    """Parse '#rrggbb', '#rgb', 'rgb(r,g,b)' or 'rgba(r,g,b,a)' into an RGB tuple."""
    if not value:
        return default
    s = str(value).strip().lower()
    try:
        if s.startswith("#"):
            s = s[1:]
            if len(s) == 3:
                s = "".join(c * 2 for c in s)
            return tuple(int(s[i:i + 2], 16) for i in (0, 2, 4))  # type: ignore[return-value]
        if s.startswith("rgb"):
            nums = s[s.index("(") + 1:s.index(")")].split(",")
            return tuple(int(round(float(n))) for n in nums[:3])  # type: ignore[return-value]
    except (ValueError, IndexError):
        pass
    return default


def prune_old_files(directory: str, keep_latest: int = 12, protected: set[str] | None = None,
                    pattern_prefix: str = "") -> None:
    """Delete older files/subdirs in `directory`, keeping the newest `keep_latest` entries."""
    if not directory or not os.path.isdir(directory):
        return
    protected = {os.path.abspath(p) for p in (protected or set()) if p}
    entries: list[tuple[float, str]] = []
    try:
        for name in os.listdir(directory):
            if pattern_prefix and not name.startswith(pattern_prefix):
                continue
            path = os.path.join(directory, name)
            if os.path.abspath(path) in protected:
                continue
            try:
                entries.append((os.path.getmtime(path), path))
            except OSError:
                continue
    except OSError:
        return
    entries.sort(key=lambda t: t[0], reverse=True)
    for _, path in entries[keep_latest:]:
        try:
            if os.path.isdir(path):
                shutil.rmtree(path, ignore_errors=True)
            else:
                os.remove(path)
        except OSError:
            pass


def free_gpu_memory() -> None:
    """Best-effort GC + CUDA cache release."""
    gc.collect()
    try:
        import torch
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    except Exception:
        pass


def has_nvidia_gpu() -> bool:
    if shutil.which("nvidia-smi") is None:
        return False
    res = subprocess.run(["nvidia-smi"], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    return res.returncode == 0


def get_onnx_providers() -> list[str]:
    try:
        import onnxruntime as ort
        avail = ort.get_available_providers()
        if "CUDAExecutionProvider" in avail:
            return ["CUDAExecutionProvider", "CPUExecutionProvider"]
        return ["CPUExecutionProvider"]
    except Exception:
        return ["CPUExecutionProvider"]


def get_device_summary() -> str:
    gpu_name = None
    cc_note = ""
    try:
        import torch
        if torch.cuda.is_available():
            gpu_name = torch.cuda.get_device_name(0)
            major, minor = torch.cuda.get_device_capability(0)
            prec = "BF16" if major >= 8 else ("FP16" if major >= 7 else "FP32")
            cc_note = f" · {prec}"
    except Exception:
        pass
    onnx_cuda = "CUDAExecutionProvider" in get_onnx_providers()
    if gpu_name and onnx_cuda:
        return f"GPU 加速已啟用 ({gpu_name}{cc_note} · ONNX CUDA)"
    if gpu_name:
        return f"GPU 已啟用 ({gpu_name}{cc_note})，ONNX 為 CPU"
    return "CPU 模式（建議切換至 T4 GPU 可快 10 倍）"


def gradio_css_kwargs(
    gr_module: Any,
    title: str,
    css: str,
    js: str | None = None,
) -> tuple[dict[str, Any], dict[str, Any]]:
    """Return (blocks_kwargs, launch_kwargs) compatible with Gradio 4.x, 5.x, and 6.x."""
    blocks_kw: dict[str, Any] = {"title": title}
    launch_kw: dict[str, Any] = {"share": True, "debug": False}
    try:
        blocks_params = inspect.signature(gr_module.Blocks.__init__).parameters
        if "css" in blocks_params:
            blocks_kw["css"] = css
        else:
            launch_kw["css"] = css
        if js:
            if "js" in blocks_params:
                blocks_kw["js"] = js
            else:
                launch_kw["js"] = js
    except Exception:
        blocks_kw["css"] = css
        if js:
            blocks_kw["js"] = js
    return blocks_kw, launch_kw
