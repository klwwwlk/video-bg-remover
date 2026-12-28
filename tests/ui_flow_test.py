"""Verify v2.1 flow: B+A bidirectional multi-object tracking, auto-retrack toggle,
canvas bounds JS syntax, thumb-only slider CSS, undo snapshots, and all 5 exports."""
import base64
import json
import os
import subprocess
import sys
import tempfile

import cv2
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from vbr import detector, exporter as ex, ui  # noqa: E402
from vbr.canvas import APP_CUSTOM_CSS, CANVAS_JS, decode_mask_png, encode_canvas_payload  # noqa: E402
from vbr.matting import refine_frame  # noqa: E402


def _make_two_object_video(path, n=12, w=320, h=240):
    bg = np.full((h, w, 3), 90, dtype=np.uint8)
    vw = cv2.VideoWriter(path, cv2.VideoWriter_fourcc(*"mp4v"), 12, (w, h))
    red_centers, blue_centers = [], []
    for i in range(n):
        f = bg.copy()
        rx, ry = int(70 + i * 5), 90
        bx, by = int(220 - i * 4), 165
        cv2.circle(f, (rx, ry), 28, (30, 30, 230), -1)   # red ball (BGR)
        cv2.circle(f, (bx, by), 22, (230, 80, 30), -1)   # blue ball (BGR)
        red_centers.append((rx, ry))
        blue_centers.append((bx, by))
        vw.write(f)
    vw.release()
    return red_centers, blue_centers


def _make_brush_png_url(h: int, w: int, mask_bool: np.ndarray) -> str:
    rgba = np.zeros((h, w, 4), dtype=np.uint8)
    rgba[mask_bool] = (0, 255, 85, 255)
    ok, buf = cv2.imencode(".png", rgba)
    assert ok
    return "data:image/png;base64," + base64.b64encode(buf.tobytes()).decode("ascii")


def main():
    # 1. JS syntax + CSS thumb-only + notebook JSON checks
    with tempfile.NamedTemporaryFile("w", suffix=".js", delete=False) as f:
        f.write("const fn = " + CANVAS_JS + ";")
        jsp = f.name
    try:
        r = subprocess.run(["node", "--check", jsp], capture_output=True, text=True)
        assert r.returncode == 0, f"JS syntax error: {r.stderr}"
    finally:
        os.remove(jsp)
    assert "pointer-events: none !important;" in APP_CUSTOM_CSS
    assert "::-webkit-slider-thumb" in APP_CUSTOM_CSS
    assert "::-moz-range-thumb" in APP_CUSTOM_CSS
    assert "isInsideImage" in CANVAS_JS and "pts[0].inside && pts[1].inside" in CANVAS_JS

    nb_path = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "VideoBGRemover.ipynb")
    assert len(json.load(open(nb_path, encoding="utf-8"))["cells"]) >= 3

    # 2. Canvas round-trip + matting check
    dummy_rgb = np.full((240, 320, 3), 120, dtype=np.uint8)
    dummy_mask = np.zeros((240, 320), dtype=np.uint8)
    dummy_mask[60:140, 80:160] = 255
    payload = json.loads(encode_canvas_payload(dummy_rgb, dummy_mask, frame_idx=0, version=1))
    decoded = decode_mask_png(payload["mask"], 240, 320)
    assert decoded[100, 120] and not decoded[10, 10]
    clean_rgb, alpha = refine_frame(dummy_rgb, dummy_mask, sensitivity=85, feather_px=2.0, shift=-1.0, decontam=0.7)
    assert clean_rgb.shape == dummy_rgb.shape and alpha[100, 120] > 0.9

    # 3. Real SAM 2.1 B+A bidirectional tracking test!
    work = tempfile.mkdtemp(prefix="vbr_v21_ui_")
    src = os.path.join(work, "src.mp4")
    red_c, blue_c = _make_two_object_video(src, n=12, w=320, h=240)
    ui.S.work = work

    orig_auto = detector.auto_detect_subject

    def fake_auto_red_only(rgb, **kw):
        m = np.zeros(rgb.shape[:2], dtype=np.uint8)
        cv2.circle(m, red_c[0], 28, 255, -1)
        return {"mode": "mask", "mask": m, "note": "Mock auto red ball", "warn": ""}

    detector.auto_detect_subject = fake_auto_red_only
    try:
        steps = list(ui.on_load_and_detect(
            src, 0, 0, "原始", 320, 300, "tiny（最快）",
            False, "", 0.32, "棋盤格（透明）", 50, 0.5, 0, 0.65, True,
        ))
        assert "✅" in steps[-1][0] and (0, 1) in ui.S.seg.auto_keys

        # Strategy B: jump to frame 6 and click-add the BLUE ball (which wasn't detected on frame 0!)
        bx6, by6 = blue_c[6]
        ev_add_blue = json.dumps({
            "type": "point", "action": "add", "x": bx6, "y": by6,
            "frameIdx": 6, "seq": 1, "ts": 1001,
        })
        # Use auto_retrack=True to verify automatic bidirectional propagation right after editing!
        b_add, _, _, vid_path, _ = ui.on_canvas_event(
            ev_add_blue, 6, True, "棋盤格（透明）", 50, 0.5, 0, 0.65, True
        )
        assert "獨立追蹤物件" in b_add and vid_path and os.path.exists(vid_path)
        assert ui.S.seg.obj_ids == [1, 2], f"Expected [1, 2], got {ui.S.seg.obj_ids}"

        # BOTH frame 0 (backward from frame 6!) AND frame 11 (forward from frame 6!)
        # must contain BOTH the red ball AND the blue ball!
        m0 = ui.S.current_mask_u8(0)
        m11 = ui.S.current_mask_u8(11)
        assert m0[red_c[0][1], red_c[0][0]] >= 128, "frame 0 missing red ball"
        assert m0[blue_c[0][1], blue_c[0][0]] >= 128, "frame 0 missing blue ball (reverse tracking failed!)"
        assert m11[red_c[11][1], red_c[11][0]] >= 128, "frame 11 missing red ball"
        assert m11[blue_c[11][1], blue_c[11][0]] >= 128, "frame 11 missing blue ball (forward tracking failed!)"
        print("B-MODE BIDIRECTIONAL OK: frame 0 & frame 11 both have red + blue!")

        # Undo must cleanly remove obj=2 snapshot
        b_undo, _, _ = ui.on_undo(6, "棋盤格（透明）", 50, 0.5, 0, 0.65, True)
        assert "復原" in b_undo and ui.S.seg.obj_ids == [1]

        # Strategy A: brush-add on frame 6 must drop stale auto (0, 1) and anchor obj=1 at frame 6
        stroke_m = np.zeros((240, 320), dtype=bool)
        stroke_m[10:35, 10:35] = True
        ev_brush = json.dumps({
            "type": "brush", "action": "add", "maskPng": _make_brush_png_url(240, 320, stroke_m),
            "frameIdx": 6, "seq": 2, "ts": 1002,
        })
        ui.on_canvas_event(ev_brush, 6, False, "棋盤格（透明）", 50, 0.5, 0, 0.65, True)
        assert (0, 1) not in ui.S.seg.auto_keys, "stale auto (0, 1) should be dropped on manual brush edit!"
        assert ui.S.seg.last_anchor_frame == 6

        # Manual Track button works from frame 6 bidirectionally
        t_steps = list(ui.on_track())
        assert "✅" in t_steps[-1][0] and ui.S.tracked
        print("A-MODE ANCHOR + MANUAL TRACK OK!")

        # Export all 5 formats
        e_steps = list(ui.on_export(ex.ALL_FORMATS, "綠幕", "#00ff00", None, 50, 0.5, 0, 0.65, True,
                                    True, True, 12, 240))
        _, files, mp4, gif = e_steps[-1]
        assert len(files) == 5 and mp4 and gif
        print("V2.1 ALL TESTS OK:", [os.path.basename(f) for f in files])
    finally:
        detector.auto_detect_subject = orig_auto


if __name__ == "__main__":
    main()
