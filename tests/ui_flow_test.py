"""Drive the UI handlers directly (no browser) to check the full click/brush/export flow."""
import os
import sys
import tempfile
import types

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from tests.smoke_test import make_video  # noqa: E402
from vbr import exporter as ex  # noqa: E402
from vbr import ui  # noqa: E402

noprog = lambda *a, **k: None  # noqa: E731

work = tempfile.mkdtemp(prefix="vbr_ui_")
src = os.path.join(work, "src.mp4")
centers = make_video(src, n=12)
ui.S.work = work

out = ui.on_prepare(src, 0, 0, "原始", 320, 300, "tiny（最快）", progress=noprog)
print(out[0])
evt = types.SimpleNamespace(index=list(centers[0]))
img, *_ = ui.on_click(0, ui.MODE_POS, ui.NEW_OBJ, evt)
assert 1 in ui.S.masks[0]
img, _, st = ui.on_detect(0, "球", 0.3)
print(st)

ui.on_track(progress=noprog)
# brush: paint green square on frame 5 (add region) and red over the ball (remove part)
h, w = ui.S.clip["height"], ui.S.clip["width"]
layer = np.zeros((h, w, 4), np.uint8)
layer[10:40, 10:40] = (0, 255, 0, 255)
cx, cy = centers[5]
layer[cy - 5:cy + 5, cx - 40:cx + 40] = (255, 0, 0, 255)
ev = ui.on_to_editor(5)
ev["layers"] = [layer]
ui.on_apply_brush(5, "主體 1", ev)
m = ui.S.masks[5][1] >= 128
assert m[20, 20] and not m[cy, cx], "brush not applied"
files, preview, gif, st = ui.on_export(ex.ALL_FORMATS, "自訂顏色", "rgba(255, 0, 255, 1)", None, 1, -1, True, True,
                                       True, 12, 240, progress=noprog)
print(st, files)
assert ui.S.tracked and len(files) == 5
print("UI FLOW OK")
