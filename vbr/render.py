"""Drawing helpers for previews (mask tint, contours, points, detection boxes)."""
from __future__ import annotations

import cv2
import numpy as np

COLORS = [(255, 64, 129), (0, 176, 255), (255, 196, 0), (118, 255, 3), (213, 0, 249), (255, 109, 0),
          (29, 233, 182), (255, 23, 68)]


def obj_color(obj: int) -> tuple[int, int, int]:
    return COLORS[(obj - 1) % len(COLORS)]


def overlay(rgb: np.ndarray, masks: dict | None = None, points: list | None = None,
            boxes: list | None = None, tint: float = 0.45) -> np.ndarray:
    """masks: {obj: uint8 prob}; points: [(x, y, label, obj)]; boxes: [(box, text)]."""
    out = rgb.copy()
    h, w = out.shape[:2]
    t = max(2, int(round(min(h, w) / 300)))
    for obj, m in (masks or {}).items():
        mb = m >= 128
        if not mb.any():
            continue
        c = np.array(obj_color(obj), np.float32)
        out[mb] = (out[mb].astype(np.float32) * (1 - tint) + c * tint).astype(np.uint8)
        cs, _ = cv2.findContours(mb.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        cv2.drawContours(out, cs, -1, tuple(int(v) for v in c), t)
    for box, text in boxes or []:
        x0, y0, x1, y1 = (int(round(v)) for v in box)
        cv2.rectangle(out, (x0, y0), (x1, y1), (255, 235, 59), t)
        fs = max(0.5, min(h, w) / 700)
        (tw, th), _ = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, fs, t)
        cv2.rectangle(out, (x0, max(0, y0 - th - 8)), (x0 + tw + 8, y0), (255, 235, 59), -1)
        cv2.putText(out, text, (x0 + 4, max(th, y0 - 5)), cv2.FONT_HERSHEY_SIMPLEX, fs, (0, 0, 0), t)
    r = max(5, int(round(min(h, w) / 90)))
    for x, y, label, obj in points or []:
        c = (0, 230, 118) if label == 1 else (255, 23, 68)
        cv2.circle(out, (int(x), int(y)), r + 2, (255, 255, 255), -1)
        cv2.circle(out, (int(x), int(y)), r, c, -1)
        if label == 1:
            cv2.line(out, (int(x) - r // 2, int(y)), (int(x) + r // 2, int(y)), (255, 255, 255), max(1, t // 2))
            cv2.line(out, (int(x), int(y) - r // 2), (int(x), int(y) + r // 2), (255, 255, 255), max(1, t // 2))
        else:
            cv2.line(out, (int(x) - r // 2, int(y)), (int(x) + r // 2, int(y)), (255, 255, 255), max(1, t // 2))
    return out


def checkerboard(h: int, w: int, size: int = 16) -> np.ndarray:
    yy, xx = np.mgrid[0:h, 0:w]
    board = ((yy // size + xx // size) % 2).astype(np.uint8)
    return np.where(board[..., None] == 1, 205, 255).astype(np.uint8).repeat(3, axis=2)
