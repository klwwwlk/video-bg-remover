"""Drive the v2 single-page UI handlers directly (no browser) to verify the full flow."""
import base64
import json
import os
import sys
import tempfile

import cv2
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from tests.smoke_test import make_video  # noqa: E402
from vbr import detector, exporter as ex, ui  # noqa: E402
from vbr.canvas import decode_mask_png, encode_canvas_payload  # noqa: E402
from vbr.matting import refine_frame  # noqa: E402


def _make_brush_png_url(h: int, w: int, mask_bool: np.ndarray) -> str:
    rgba = np.zeros((h, w, 4), dtype=np.uint8)
    rgba[mask_bool] = (0, 255, 85, 255)
    ok, buf = cv2.imencode(".png", rgba)
    assert ok
    return "data:image/png;base64," + base64.b64encode(buf.tobytes()).decode("ascii")


def main():
    # 1. Verify notebook JSON validity
    nb_path = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "VideoBGRemover.ipynb")
    nb = json.load(open(nb_path, encoding="utf-8"))
    assert len(nb["cells"]) >= 3

    work = tempfile.mkdtemp(prefix="vbr_v2_ui_")
    src = os.path.join(work, "src.mp4")
    centers = make_video(src, n=12, w=320, h=240)
    ui.S.work = work

    # 2. Canvas encode/decode round-trip test
    dummy_rgb = np.full((240, 320, 3), 120, dtype=np.uint8)
    dummy_mask = np.zeros((240, 320), dtype=np.uint8)
    dummy_mask[60:140, 80:160] = 255
    payload = json.loads(encode_canvas_payload(dummy_rgb, dummy_mask, frame_idx=0, version=1))
    assert payload["origW"] == 320 and payload["origH"] == 240 and payload["mask"].startswith("data:image/png")
    decoded = decode_mask_png(payload["mask"], 240, 320)
    assert decoded[100, 120] and not decoded[10, 10]

    # 3. Matting + color decontamination test
    clean_rgb, alpha = refine_frame(dummy_rgb, dummy_mask, sensitivity=85, feather_px=2.0, shift=-1.0, decontam=0.7)
    assert clean_rgb.shape == dummy_rgb.shape and alpha.shape == (240, 320)
    assert alpha[100, 120] > 0.9 and alpha[10, 10] < 0.05

    # 4. Stub auto_detect_subject (to avoid downloading huge BiRefNet weights in unit test)
    #    while exercising real SAM 2.1 tiny tracking, point union/subtract, brush, undo, reset, and export.
    orig_auto = detector.auto_detect_subject

    def fake_auto(rgb, person_only=False, custom_prompt="", box_threshold=0.32, **kw):
        m = np.zeros(rgb.shape[:2], dtype=np.uint8)
        cx, cy = centers[0]
        cv2.circle(m, (cx, cy), 35, 255, -1)
        return {"mode": "mask", "mask": m, "note": "Mock BiRefNet 完成", "warn": ""}

    detector.auto_detect_subject = fake_auto
    try:
        steps = list(ui.on_load_and_detect(
            src, 0, 0, "原始", 320, 300, "tiny（最快）",
            False, "", 0.32,
            "棋盤格（透明）", 50, 0.5, 0, 0.65, True,
        ))
        final_badge, pv, _, cjs, *_ = steps[-1]
        assert "✅" in final_badge and pv is not None and len(cjs) > 100
        assert ui.S.clip["n"] == 12

        # Point union: tap empty spot? tap on the ball area with subtract, then undo!
        cx, cy = centers[0]
        ev_sub = json.dumps({"type": "point", "action": "sub", "x": cx, "y": cy, "frameIdx": 0, "seq": 1, "ts": 1001})
        b_sub, _, _ = ui.on_canvas_event(ev_sub, 0, "棋盤格（透明）", 50, 0.5, 0, 0.65, True)
        assert "點擊排除" in b_sub
        b_undo, _, _ = ui.on_undo(0, "棋盤格（透明）", 50, 0.5, 0, 0.65, True)
        assert "復原" in b_undo
        assert (ui.S.current_mask_u8(0)[cy, cx]) >= 128

        # Same seq:ts must be deduped; different ts (page reload!) must run!
        ev_dup = json.dumps({"type": "point", "action": "add", "x": 10, "y": 10, "frameIdx": 0, "seq": 1, "ts": 1001})
        r_dup = ui.on_canvas_event(ev_dup, 0, "棋盤格（透明）", 50, 0.5, 0, 0.65, True)
        assert r_dup[1] == ui.gr.update()

        # Brush add + subtract
        add_m = np.zeros((240, 320), dtype=bool)
        add_m[10:35, 10:35] = True
        ev_b1 = json.dumps({"type": "brush", "action": "add", "maskPng": _make_brush_png_url(240, 320, add_m),
                            "frameIdx": 0, "seq": 1, "ts": 2002})
        ui.on_canvas_event(ev_b1, 0, "棋盤格（透明）", 50, 0.5, 0, 0.65, True)
        assert ui.S.current_mask_u8(0)[20, 20] >= 128

        sub_m = np.zeros((240, 320), dtype=bool)
        sub_m[cy - 5:cy + 5, cx - 5:cx + 5] = True
        ev_b2 = json.dumps({"type": "brush", "action": "sub", "maskPng": _make_brush_png_url(240, 320, sub_m),
                            "frameIdx": 0, "seq": 2, "ts": 2003})
        ui.on_canvas_event(ev_b2, 0, "棋盤格（透明）", 50, 0.5, 0, 0.65, True)
        assert ui.S.current_mask_u8(0)[cy, cx] < 128

        # Reset back to auto-detected mask
        b_rst, _, _ = ui.on_reset_mask(0, "棋盤格（透明）", 50, 0.5, 0, 0.65, True)
        assert "重設" in b_rst and ui.S.current_mask_u8(0)[cy, cx] >= 128

        # Track
        t_steps = list(ui.on_track())
        t_badge, t_vid, _ = t_steps[-1]
        assert "✅" in t_badge and t_vid and os.path.exists(t_vid) and ui.S.tracked

        # Sensitivity preset & preview background switch
        val, pv2 = ui.on_preset(85, 0, "純白", 0.5, 0, 0.65, True)
        assert val == 85 and pv2 is not None

        # Export all 5 formats with blur/custom background
        e_steps = list(ui.on_export(ex.ALL_FORMATS, "自訂顏色", "#ff00ff", None, 50, 0.5, 0, 0.65, True,
                                    True, True, 12, 240))
        e_badge, files, mp4, gif = e_steps[-1]
        assert "完成" in e_badge and len(files) == 5 and mp4 and gif
        print("V2 UI FLOW OK:", [os.path.basename(f) for f in files])
    finally:
        detector.auto_detect_subject = orig_auto


if __name__ == "__main__":
    main()
