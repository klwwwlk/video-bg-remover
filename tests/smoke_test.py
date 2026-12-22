"""End-to-end smoke test (works on CPU): synthetic video -> SAM 2 tracking -> export all formats.

    python tests/smoke_test.py [--detector]
"""
import argparse
import os
import subprocess
import sys
import tempfile

import cv2
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from vbr import exporter as ex  # noqa: E402
from vbr.matting import combine, refine_alpha  # noqa: E402
from vbr.video_io import extract  # noqa: E402


def make_video(path, n=24, w=320, h=240):
    rng = np.random.default_rng(0)
    bg = (rng.random((h, w, 3)) * 80 + 60).astype(np.uint8)
    bg = cv2.GaussianBlur(bg, (0, 0), 3)
    vw = cv2.VideoWriter(path, cv2.VideoWriter_fourcc(*"mp4v"), 12, (w, h))
    centers = []
    for i in range(n):
        f = bg.copy()
        cx, cy = int(60 + i * 8), int(120 + 30 * np.sin(i / 4))
        cv2.circle(f, (cx, cy), 35, (30, 30, 230), -1)  # red ball (BGR)
        centers.append((cx, cy))
        vw.write(f)
    vw.release()
    return centers


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--detector", action="store_true")
    ap.add_argument("--model", default="tiny（最快）")
    args = ap.parse_args()

    work = tempfile.mkdtemp(prefix="vbr_test_")
    src = os.path.join(work, "src.mp4")
    centers = make_video(src)
    clip = extract(src, os.path.join(work, "clip"), max_side=320, max_frames=300)
    print("frames:", clip["n"], clip["width"], clip["height"], clip["fps"])

    from vbr.segmenter import VideoSegmenter

    seg = VideoSegmenter(args.model)
    seg.load_video(clip["frames_dir"], clip["n"])
    if args.detector:
        from vbr.detector import TextDetector, normalize_prompt
        from vbr.video_io import read_rgb

        text, _ = normalize_prompt("球")
        dets = TextDetector().detect(read_rgb(clip["files"][0]), text)
        print("detections:", dets)
        assert dets, "detector found nothing"
        m0 = seg.set_prompt(0, 1, box=dets[0]["box"])
    else:
        m0 = seg.set_prompt(0, 1, points=[list(centers[0])], labels=[1])
    print("frame0 area:", int((m0[1] >= 128).sum()))

    # brush correction on a later frame (exercises add_new_mask + replay paths)
    masks = seg.propagate()
    k = clip["n"] // 2
    brushed = masks[k][1] >= 128
    seg.set_mask(k, 1, brushed)
    seg.set_prompt(0, 2, points=[[10, 10]], labels=[1])  # new object after tracking
    seg.remove_object(2)
    masks = seg.propagate()
    assert len(masks) == clip["n"], (len(masks), clip["n"])

    ious = []
    for i, (cx, cy) in enumerate(centers[:clip["n"]]):
        gt = np.zeros((clip["height"], clip["width"]), np.uint8)
        cv2.circle(gt, (cx, cy), 35, 1, -1)
        pr = masks[i][1] >= 128
        ious.append((pr & (gt > 0)).sum() / max(1, (pr | (gt > 0)).sum()))
    print(f"mean IoU {np.mean(ious):.3f}  min {np.min(ious):.3f}")
    assert np.mean(ious) > 0.85

    files = ex.export_all(
        clip["files"], lambda i, rgb: refine_alpha(rgb, combine(masks.get(i))), clip["fps"],
        os.path.join(work, "out"), ex.ALL_FORMATS, bg_mode=ex.BG_BLUR, name="test")
    for f in files:
        print(f, os.path.getsize(f))
    webm = next(f for f in files if f.endswith(".webm"))
    pix = subprocess.run(["ffprobe", "-v", "error", "-show_entries", "stream_tags=alpha_mode", webm],
                         capture_output=True, text=True).stdout
    assert "alpha_mode=1" in pix, pix
    print("OK", work)


if __name__ == "__main__":
    main()
