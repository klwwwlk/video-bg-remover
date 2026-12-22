"""Shared helpers."""
from __future__ import annotations

import subprocess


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
