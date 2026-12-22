"""Alpha-matte refinement: clean small specks / holes, grow or shrink edges and use a
guided filter so hair and soft edges follow the real image instead of a blocky mask."""
from __future__ import annotations

import cv2
import numpy as np


def _box(x: np.ndarray, r: int) -> np.ndarray:
    return cv2.boxFilter(x, -1, (2 * r + 1, 2 * r + 1), borderType=cv2.BORDER_REFLECT)


def guided_filter(guide: np.ndarray, src: np.ndarray, r: int, eps: float) -> np.ndarray:
    mean_i, mean_p = _box(guide, r), _box(src, r)
    cov_ip = _box(guide * src, r) - mean_i * mean_p
    var_i = _box(guide * guide, r) - mean_i * mean_i
    a = cov_ip / (var_i + eps)
    b = mean_p - a * mean_i
    return _box(a, r) * guide + _box(b, r)


def clean_mask(mask: np.ndarray) -> np.ndarray:
    """Remove tiny isolated specks and fill tiny holes (uint8 0/1 in, uint8 0/1 out)."""
    h, w = mask.shape
    n, lab, stats, _ = cv2.connectedComponentsWithStats(mask, connectivity=8)
    if n > 2:
        areas = stats[1:, cv2.CC_STAT_AREA]
        min_keep = max(30, 0.003 * areas.max())
        keep = np.zeros(n, np.uint8)
        keep[1:] = areas >= min_keep
        mask = keep[lab]
    inv = (1 - mask).astype(np.uint8)
    n, lab, stats, _ = cv2.connectedComponentsWithStats(inv, connectivity=4)
    max_hole = 0.0005 * h * w
    for i in range(1, n):
        x, y, bw, bh, area = stats[i]
        touches = x == 0 or y == 0 or x + bw >= w or y + bh >= h
        if not touches and area <= max_hole:
            mask[lab == i] = 1
    return mask


def refine_alpha(frame_rgb: np.ndarray, prob_u8: np.ndarray | None, strength: float = 1.0,
                 shift: int = 0, clean: bool = True) -> np.ndarray:
    """Return float32 alpha in [0, 1]."""
    h, w = frame_rgb.shape[:2]
    if prob_u8 is None:
        return np.zeros((h, w), np.float32)
    hard = (prob_u8 >= 128).astype(np.uint8)
    if clean and hard.any():
        hard = clean_mask(hard)
    if shift:
        k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * abs(shift) + 1, 2 * abs(shift) + 1))
        hard = cv2.dilate(hard, k) if shift > 0 else cv2.erode(hard, k)
    alpha = hard.astype(np.float32)
    if strength <= 0 or not hard.any() or hard.all():
        return alpha

    r = max(1, int(round(min(h, w) / 120 * strength)))
    gray = cv2.cvtColor(frame_rgb, cv2.COLOR_RGB2GRAY).astype(np.float32) / 255.0
    soft = np.clip(guided_filter(gray, alpha, r, 2e-3), 0, 1)
    # Only let the filter change pixels near the boundary, never the interior.
    k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * r + 1, 2 * r + 1))
    band = cv2.dilate(hard, k) != cv2.erode(hard, k)
    alpha[band] = soft[band]
    return alpha


def combine(masks: dict | None) -> np.ndarray | None:
    """Union of all objects' probability maps."""
    if not masks:
        return None
    it = iter(masks.values())
    out = next(it).copy()
    for m in it:
        np.maximum(out, m, out=out)
    return out
