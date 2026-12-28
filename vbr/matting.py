"""Alpha-matte refinement & edge color decontamination (ported and adapted from
Ultimate-AI-BG-remover):
  - Intuitive sensitivity slider (0=crisp/smooth, 50=balanced, 85=hair/fur detail)
  - Resolution-scaled feather & sub-pixel edge shift (-15..+15 px)
  - Guided filter restricted to a narrow boundary band
  - Tight ROI Color Decontamination (defringe white / green / colored halos)
  - Safe speck/hole cleanup that won't wipe out small kept accessories or pets
"""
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


def map_sensitivity(sensitivity: float) -> dict:
    """Map 0..100 sensitivity to edge parameters (at 1024px reference)."""
    s = float(np.clip(sensitivity, 0.0, 100.0))
    if s <= 50.0:
        t = s / 50.0
        return {
            "alpha_low": 0.34 - 0.30 * t,
            "alpha_high": 0.66 + 0.30 * t,
            "shift_offset": -2.2 + 2.2 * t,
            "smooth_sigma": 1.2 * (1.0 - t),
            "guided_strength": 0.6 + 0.4 * t,
            "decontam_boost": 0.0,
            "despeckle_px": int(round(200 - 150 * t)),
        }
    t = (s - 50.0) / 50.0
    return {
        "alpha_low": 0.04 - 0.039 * t,
        "alpha_high": 0.96 + 0.039 * t,
        "shift_offset": 1.2 * t,
        "smooth_sigma": 0.0,
        "guided_strength": 1.0 + 1.2 * t,
        "decontam_boost": 0.30 * t,
        "despeckle_px": int(round(50 * (1.0 - t))),
    }


def clean_mask(mask: np.ndarray, min_px: int = 30, min_ratio: float = 0.001) -> np.ndarray:
    """Remove tiny isolated specks and fill tiny holes (uint8 0/1 in, uint8 0/1 out)."""
    h, w = mask.shape
    n, lab, stats, _ = cv2.connectedComponentsWithStats(mask, connectivity=8)
    if n > 2:
        areas = stats[1:, cv2.CC_STAT_AREA]
        min_keep = max(int(min_px), int(min_ratio * areas.max()))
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


def _bbox(cond: np.ndarray, pad: int = 0) -> tuple[int, int, int, int] | None:
    ys, xs = np.nonzero(cond)
    if ys.size == 0:
        return None
    h, w = cond.shape
    return (
        max(0, int(ys.min()) - pad),
        min(h, int(ys.max()) + 1 + pad),
        max(0, int(xs.min()) - pad),
        min(w, int(xs.max()) + 1 + pad),
    )


def decontaminate_edge_colors(
    rgb_np: np.ndarray,
    alpha: np.ndarray,
    strength: float = 0.65,
    max_radius: int = 8,
) -> np.ndarray:
    """ROI Color Decontamination (defringe) — removes white/green/colored edge halos."""
    strength = float(np.clip(strength, 0.0, 1.0))
    if strength <= 1e-3:
        return rgb_np
    bbox = _bbox(alpha > 0.01, pad=max_radius + 4)
    if bbox is None:
        return rgb_np
    y0, y1, x0, x1 = bbox
    sub_alpha = alpha[y0:y1, x0:x1]
    solid_fg = sub_alpha >= 0.92
    if not np.any(solid_fg) or np.all(solid_fg):
        return rgb_np
    edge_band = (sub_alpha > 0.01) & (~solid_fg)
    if not np.any(edge_band):
        return rgb_np

    sub_rgb = rgb_np[y0:y1, x0:x1]
    dist, indices = None, None
    try:
        from scipy import ndimage
        dist, indices = ndimage.distance_transform_edt(~solid_fg, return_indices=True)
        nearest_rgb = sub_rgb[indices[0], indices[1]].astype(np.float32)
    except Exception:
        # OpenCV fallback if scipy isn't available
        dist, labels = cv2.distanceTransformWithLabels((~solid_fg).astype(np.uint8), cv2.DIST_L2, 5)
        nearest_rgb = sub_rgb.astype(np.float32)
        fg_ys, fg_xs = np.nonzero(solid_fg)
        fg_vals = sub_rgb[fg_ys, fg_xs].astype(np.float32)
        # Approximate using mean foreground color in a dilated neighborhood
        k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (max_radius * 2 + 1, max_radius * 2 + 1))
        fg_f = solid_fg.astype(np.float32)
        denom = np.maximum(cv2.dilate(fg_f, k), 1e-5)
        if fg_vals.size > 0:
            wsum = cv2.GaussianBlur(sub_rgb.astype(np.float32) * fg_f[..., None], (0, 0), sigmaX=max(1.0, max_radius / 2))
            wnorm = np.maximum(cv2.GaussianBlur(fg_f, (0, 0), sigmaX=max(1.0, max_radius / 2))[..., None], 1e-5)
            nearest_rgb = wsum / wnorm
        _ = denom, labels

    nearest_rgb = cv2.GaussianBlur(nearest_rgb, (0, 0), sigmaX=1.0)
    dist_fade = np.clip(1.0 - (dist / max(1.0, float(max_radius) * 1.5)), 0.0, 1.0)
    blend = np.where(edge_band, strength * (1.0 - sub_alpha) * dist_fade, 0.0)[..., None]

    out = rgb_np.copy()
    blended_sub = sub_rgb.astype(np.float32) * (1.0 - blend) + nearest_rgb * blend
    out[y0:y1, x0:x1] = np.clip(np.rint(blended_sub), 0, 255).astype(np.uint8)
    return out


def refine_alpha(
    frame_rgb: np.ndarray,
    prob_u8: np.ndarray | None,
    strength: float | None = None,
    shift: float = 0.0,
    clean: bool = True,
    *,
    sensitivity: float = 50.0,
    feather_px: float = 0.5,
) -> np.ndarray:
    """Return float32 alpha in [0, 1].

    Accepts either legacy `strength` (guided filter factor) or Ultimate-style
    `sensitivity` (0..100) + `feather_px` (0..25) + `shift` (-15..+15 px).
    """
    h, w = frame_rgb.shape[:2]
    if prob_u8 is None:
        return np.zeros((h, w), np.float32)

    res_scale = max(0.35, max(h, w) / 1024.0)
    p = map_sensitivity(sensitivity)
    g_strength = p["guided_strength"] if strength is None else float(strength)

    # Preserve soft probabilities when coming from BiRefNet (not strictly binary)
    raw = prob_u8.astype(np.float32) / 255.0
    if p["smooth_sigma"] > 0.05:
        raw = cv2.GaussianBlur(raw, (0, 0), sigmaX=p["smooth_sigma"] * res_scale)

    hard = (raw >= 0.5).astype(np.uint8)
    if clean and hard.any():
        hard = clean_mask(hard, min_px=max(20, int(p["despeckle_px"] * res_scale * res_scale)))
    if not hard.any():
        return np.zeros((h, w), np.float32)

    total_shift = int(round((float(shift) + p["shift_offset"]) * res_scale))
    if total_shift:
        k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * abs(total_shift) + 1, 2 * abs(total_shift) + 1))
        hard = cv2.dilate(hard, k) if total_shift > 0 else cv2.erode(hard, k)

    # Combine cleaned binary mask with soft ramp from sensitivity
    lo, hi = p["alpha_low"], p["alpha_high"]
    soft_prob = np.clip((raw - lo) / max(1e-4, hi - lo), 0.0, 1.0)
    if strength is None:
        # Respect clean removal / shift while keeping BiRefNet/SAM soft transitions
        alpha = np.where(hard > 0, np.maximum(soft_prob, 0.0), np.minimum(soft_prob, 0.25 if sensitivity > 65 else 0.0)).astype(np.float32)
        if total_shift < 0:
            alpha = np.minimum(alpha, hard.astype(np.float32))
        elif total_shift > 0:
            alpha = np.maximum(alpha, hard.astype(np.float32))
    else:
        alpha = hard.astype(np.float32)

    if g_strength > 0 and hard.any() and not hard.all():
        r = max(1, int(round(min(h, w) / 140 * g_strength)))
        gray = cv2.cvtColor(frame_rgb, cv2.COLOR_RGB2GRAY).astype(np.float32) / 255.0
        soft = np.clip(guided_filter(gray, alpha, r, 2e-3), 0, 1)
        k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * r + 1, 2 * r + 1))
        band = cv2.dilate(hard, k) != cv2.erode(hard, k)
        alpha[band] = soft[band]

    f_px = float(feather_px) * res_scale
    if f_px > 0.25:
        alpha = cv2.GaussianBlur(alpha, (0, 0), sigmaX=f_px * 0.5)

    return np.clip(alpha, 0.0, 1.0).astype(np.float32)


def refine_frame(
    frame_rgb: np.ndarray,
    prob_u8: np.ndarray | None,
    sensitivity: float = 50.0,
    feather_px: float = 0.5,
    shift: float = 0.0,
    decontam: float = 0.65,
    clean: bool = True,
) -> tuple[np.ndarray, np.ndarray]:
    """Return (decontaminated_rgb_uint8, alpha_float32)."""
    alpha = refine_alpha(frame_rgb, prob_u8, strength=None, shift=shift, clean=clean,
                         sensitivity=sensitivity, feather_px=feather_px)
    if decontam > 1e-3 and prob_u8 is not None:
        h, w = frame_rgb.shape[:2]
        p = map_sensitivity(sensitivity)
        rad = max(3, int(round(8 * max(0.35, max(h, w) / 1024.0))))
        rgb_clean = decontaminate_edge_colors(frame_rgb, alpha, strength=float(decontam) + p["decontam_boost"], max_radius=rad)
    else:
        rgb_clean = frame_rgb
    return rgb_clean, alpha


def combine(masks: dict | None) -> np.ndarray | None:
    """Union of all objects' probability maps."""
    if not masks:
        return None
    it = iter(masks.values())
    out = next(it).copy()
    for m in it:
        np.maximum(out, m, out=out)
    return out
