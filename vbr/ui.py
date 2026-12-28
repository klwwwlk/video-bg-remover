"""Mobile-first single-page Gradio UI (combining Ultimate-AI-BG-remover UX with SAM 2.1 video tracking)."""
from __future__ import annotations

import itertools
import json
import os
import re
import shutil
import subprocess
import tempfile
import threading
import time

import cv2
import gradio as gr
import numpy as np

from . import exporter as ex
from .canvas import APP_CUSTOM_CSS, CANVAS_HTML, CANVAS_JS, badge_html, decode_mask_png, encode_canvas_payload
from .downloader import DownloadError, download_video
from .matting import combine, refine_frame
from .render import checkerboard, overlay
from .segmenter import DEFAULT_MODEL, SAM2_MODELS
from .utils import free_gpu_memory, get_device_summary, gradio_css_kwargs, prune_old_files
from .video_io import extract, read_rgb

WORK_ROOT = os.environ.get("VBR_WORK", os.path.join(tempfile.gettempdir(), "vbr_work"))
UNIFIED_OBJ = 1
FPS_CHOICES = ["原始", "30", "24", "15", "10"]
PREVIEW_BG_MODES = {
    "棋盤格（透明）": "checkerboard",
    "純白": "#FFFFFF",
    "純黑": "#000000",
    "綠幕": "#00FF00",
    "藍幕": "#0047BB",
}

_VER = itertools.count(1)


class Session:
    """Single-user session state (Colab runtime belongs to one user)."""

    def __init__(self):
        self.lock = threading.RLock()
        self.clip: dict | None = None
        self.seg = None
        self.masks: dict[int, dict] = {}
        self.base_auto_masks: dict[int, np.ndarray] = {}    # frame -> uint8 prob mask from auto-detect
        self.edit_history: list[tuple[int, dict, dict]] = []  # (frame, seg_snapshot, frame_masks_copy)
        self.tracked = False
        self.work = WORK_ROOT
        self._rgb_cache: dict[int, np.ndarray] = {}
        self._last_canvas_seq = ""

    def rgb(self, i: int) -> np.ndarray:
        if i not in self._rgb_cache:
            if len(self._rgb_cache) > 24:
                self._rgb_cache.clear()
            self._rgb_cache[i] = read_rgb(self.clip["files"][i])
        return self._rgb_cache[i]

    def current_mask_u8(self, i: int) -> np.ndarray | None:
        return combine(self.masks.get(i))

    def canvas_json(self, i: int) -> str:
        if not self.clip:
            return ""
        i = int(np.clip(i, 0, self.clip["n"] - 1))
        return encode_canvas_payload(self.rgb(i), self.current_mask_u8(i), i, version=next(_VER))


S = Session()


# ------------------------------------------------------------------ helpers
def _need_clip():
    if not S.clip or S.seg is None:
        raise gr.Error("請先在「① 載入影片」完成「⚡ 載入並自動偵測主體」")


def _preview_bg_rgb(h: int, w: int, label: str) -> np.ndarray:
    val = PREVIEW_BG_MODES.get(label, "checkerboard")
    if val == "checkerboard":
        return checkerboard(h, w, size=max(10, min(h, w) // 28))
    hval = val.lstrip("#")
    c = (int(hval[0:2], 16), int(hval[2:4], 16), int(hval[4:6], 16))
    return np.full((h, w, 3), c, dtype=np.uint8)


def _render_preview(i: int, bg_label: str, sens: float, feather: float, shift: float, decontam: float, clean: bool) -> np.ndarray | None:
    if not S.clip:
        return None
    i = int(np.clip(i, 0, S.clip["n"] - 1))
    rgb = S.rgb(i)
    # Fast 768px preview (same Stage 1 strategy as Ultimate-AI-BG-remover)
    h, w = rgb.shape[:2]
    s = min(1.0, 768 / max(h, w))
    if s < 1.0:
        pw, ph = max(2, int(round(w * s))), max(2, int(round(h * s)))
        prgb = cv2.resize(rgb, (pw, ph), interpolation=cv2.INTER_AREA)
    else:
        prgb = rgb
    mask = S.current_mask_u8(i)
    if mask is not None and s < 1.0:
        pmask = cv2.resize(mask, (prgb.shape[1], prgb.shape[0]), interpolation=cv2.INTER_LINEAR)
    else:
        pmask = mask
    if pmask is None:
        return prgb
    rgb_clean, alpha = refine_frame(prgb, pmask, sensitivity=sens, feather_px=feather,
                                    shift=shift, decontam=decontam, clean=clean)
    return ex.composite(rgb_clean, alpha, _preview_bg_rgb(prgb.shape[0], prgb.shape[1], bg_label))


def _meta_detail(extra: str = "") -> str:
    if not S.clip:
        return extra
    c = S.clip
    track = "已追蹤" if S.tracked else "尚未追蹤／有修改"
    base = f"{c['width']}×{c['height']} · {c['n']} 影格 · {c['fps']:.1f} fps · {track}"
    return f"{base} ｜ {extra}" if extra else base


def _push_history(i: int):
    frame_masks = {o: m.copy() for o, m in S.masks.get(i, {}).items()}
    S.edit_history.append((i, S.seg.snapshot(), frame_masks))
    if len(S.edit_history) > 15:
        S.edit_history.pop(0)


def _apply_auto_detect(frame_idx: int, person_only: bool, custom_prompt: str, thr: float) -> dict:
    """Run smart auto-detect on frame_idx and commit as unified obj=1 mask in SAM 2.1."""
    from .detector import auto_detect_subject

    rgb = S.rgb(frame_idx)
    res = auto_detect_subject(
        rgb,
        person_only=bool(person_only),
        custom_prompt=custom_prompt,
        box_threshold=float(thr),
        release_after=True,  # Free detection VRAM before SAM 2.1 runs
    )
    S.seg.reset()
    S.masks.clear()
    S.edit_history.clear()
    S.tracked = False

    if res["mode"] == "boxes":
        m = S.seg.set_boxes_union(frame_idx, res["boxes"], obj=UNIFIED_OBJ, is_auto=True)
        S.masks[frame_idx] = {UNIFIED_OBJ: m}
        S.base_auto_masks[frame_idx] = m.copy()
    else:
        mask_u8 = res["mask"]
        mask_bool = mask_u8 >= 128
        if mask_bool.any():
            S.seg.set_mask(frame_idx, UNIFIED_OBJ, mask_bool, is_auto=True)
        S.masks[frame_idx] = {UNIFIED_OBJ: mask_u8}
        S.base_auto_masks[frame_idx] = mask_u8.copy()
    return res


def _suspicious_frames() -> list[str]:
    if not S.clip:
        return []
    n = S.clip["n"]
    areas = []
    for f in range(n):
        m = S.current_mask_u8(f)
        areas.append(int((m >= 128).sum()) if m is not None else 0)
    out = []
    for f in range(n):
        prev = areas[f - 1] if f else areas[f]
        if areas[f] == 0:
            out.append(f"影格 {f}：主體消失")
        elif prev and abs(areas[f] - prev) / prev > 0.25:
            out.append(f"影格 {f}：面積突變 {100 * (areas[f] - prev) / prev:+.0f}%")
    return out[:40]


def _clear_old_artifacts():
    prune_old_files(S.work, keep_latest=3, pattern_prefix="track_preview_")
    prune_old_files(os.path.join(S.work, "exports"), keep_latest=4)


# ------------------------------------------------------------------ ① load & auto-detect
def on_download(url, item, cookies):
    t0 = time.perf_counter()
    try:
        path = download_video(url, os.path.join(S.work, "download"), cookies_path=cookies, item=int(item or 1), timeout=30)
    except DownloadError as e:
        return gr.update(), badge_html(f"❌ {str(e).splitlines()[0]}", state="error", pct=0, detail=str(e)[-180:])
    ms = time.perf_counter() - t0
    return path, badge_html("✅ 影片下載完成！點「⚡ 載入並自動偵測主體」", state="done", pct=100, detail=f"耗時 {ms:.1f}s")


def on_load_and_detect(
    video, start, end, fps_choice, max_side, max_frames, model_key,
    person_only, custom_prompt, thr,
    bg_label, sens, feather, shift, decontam, clean,
):
    """One-click prepare video + load SAM 2.1 + smart auto-detect frame 0 with real progress bar."""
    if not video:
        yield (badge_html("⚠️ 請先貼上連結下載，或上傳一支影片", state="warn", pct=0),
               gr.update(), gr.update(), "", gr.update(), None, None, None, None)
        return

    t0 = time.perf_counter()
    timings = []
    with S.lock:
        try:
            yield (badge_html("⏳ 正在擷取影片影格…", state="busy", pct=12),
                   gr.update(), gr.update(), "", gr.update(), None, None, None, None)
            t1 = time.perf_counter()
            os.makedirs(S.work, exist_ok=True)
            _clear_old_artifacts()
            clip_dir = os.path.join(S.work, "clip")
            shutil.rmtree(clip_dir, ignore_errors=True)
            os.makedirs(clip_dir)
            fps = None if fps_choice == "原始" else float(fps_choice)
            clip = extract(video, clip_dir, start, end, fps, int(max_side), int(max_frames))
            S.clip = clip
            S._rgb_cache.clear()
            S.masks.clear()
            S.base_auto_masks.clear()
            S.edit_history.clear()
            S.tracked = False
            timings.append(f"擷取 {time.perf_counter() - t1:.1f}s")

            yield (badge_html("⏳ 載入 SAM 2.1 追蹤模型…", state="busy", pct=38, detail=_meta_detail(" · ".join(timings))),
                   gr.update(), gr.update(), "", gr.update(), None, None, None, None)
            t2 = time.perf_counter()
            from .segmenter import VideoSegmenter

            target_id = SAM2_MODELS.get(model_key, model_key)
            if S.seg is None or S.seg.model_id != target_id:
                if S.seg is not None:
                    S.seg.unload()
                    S.seg = None
                S.seg = VideoSegmenter(model_key)
            S.seg.load_video(clip["frames_dir"], clip["n"])
            timings.append(f"SAM2 {time.perf_counter() - t2:.1f}s")

            mode_txt = "人物優先" if person_only else "BiRefNet 萬用前景"
            yield (badge_html(f"⏳ 自動偵測主體（{mode_txt}）…", state="busy", pct=68, detail=_meta_detail(" · ".join(timings))),
                   gr.update(), gr.update(), "", gr.update(), None, None, None, None)
            t3 = time.perf_counter()
            det = _apply_auto_detect(0, person_only, custom_prompt, thr)
            timings.append(f"偵測 {time.perf_counter() - t3:.1f}s")

            pv = _render_preview(0, bg_label, sens, feather, shift, decontam, clean)
            cjs = S.canvas_json(0)
            total = time.perf_counter() - t0
            notes = list(clip["notes"])
            if det.get("warn"):
                notes.append("⚠️ " + det["warn"])
            msg = f"✅ {det['note']}"
            st = "warn" if det.get("warn") else "done"
            detail = _meta_detail(" · ".join(timings) + f" · 總計 {total:.1f}s")
            if notes:
                detail += " ｜ " + " / ".join(notes)
            yield (badge_html(msg, state=st, pct=100, detail=detail),
                   pv,
                   gr.update(maximum=max(1, clip["n"] - 1), value=0, interactive=clip["n"] > 1),
                   cjs,
                   gr.update(choices=[], value=None),
                   None, None, None, None)
        except Exception as e:
            yield (badge_html(f"❌ 失敗：{e}", state="error", pct=0),
                   gr.update(), gr.update(), "", gr.update(), None, None, None, None)


def on_redetect(i, person_only, custom_prompt, thr, bg_label, sens, feather, shift, decontam, clean):
    _need_clip()
    i = int(np.clip(int(i), 0, S.clip["n"] - 1))
    t0 = time.perf_counter()
    with S.lock:
        det = _apply_auto_detect(i, person_only, custom_prompt, thr)
        pv = _render_preview(i, bg_label, sens, feather, shift, decontam, clean)
        cjs = S.canvas_json(i)
    dt = time.perf_counter() - t0
    st = "warn" if det.get("warn") else "done"
    detail = _meta_detail(f"影格 {i} 偵測 {dt:.1f}s" + (f" ｜ {det['warn']}" if det.get("warn") else ""))
    return badge_html(f"✅ {det['note']}", state=st, pct=100, detail=detail), pv, cjs, gr.update(choices=[], value=None)


# ------------------------------------------------------------- navigation (NO double render!)
def _show_frame(i, bg_label, sens, feather, shift, decontam, clean):
    if not S.clip:
        return 0, None, ""
    i = int(np.clip(int(i), 0, S.clip["n"] - 1))
    return i, _render_preview(i, bg_label, sens, feather, shift, decontam, clean), S.canvas_json(i)


def on_frame_release(i, bg_label, sens, feather, shift, decontam, clean):
    if not S.clip:
        return None, ""
    i = int(np.clip(int(i), 0, S.clip["n"] - 1))
    return _render_preview(i, bg_label, sens, feather, shift, decontam, clean), S.canvas_json(i)


def on_step(i, d, bg_label, sens, feather, shift, decontam, clean):
    return _show_frame(int(i) + d, bg_label, sens, feather, shift, decontam, clean)


def on_jump(choice, bg_label, sens, feather, shift, decontam, clean):
    if not choice or not S.clip:
        return gr.update(), gr.update(), gr.update()
    f = int(choice.split("：")[0].split()[-1])
    return _show_frame(f, bg_label, sens, feather, shift, decontam, clean)


# ------------------------------------------------------------- HTML5 canvas events (B+A unified mask!)
def _render_track_preview() -> tuple[str, list[str]]:
    n = S.clip["n"]
    h, w = S.clip["height"], S.clip["width"]
    s = min(1.0, 540 / max(h, w))
    pw, ph = max(2, int(w * s) // 2 * 2), max(2, int(h * s) // 2 * 2)
    path = os.path.join(S.work, f"track_preview_{int(time.time())}.mp4")
    writer = ex.PreviewWriter(path, pw, ph, S.clip["fps"])
    for f in range(n):
        # Always render unioned foreground as a single clean subject overlay
        u = S.current_mask_u8(f)
        writer.write(overlay(S.rgb(f), {UNIFIED_OBJ: u} if u is not None else None))
    writer.close()
    prune_old_files(S.work, keep_latest=3, protected={path}, pattern_prefix="track_preview_")
    return path, _suspicious_frames()


def on_canvas_event(payload_json, frame_idx, auto_retrack, bg_label, sens, feather, shift, decontam, clean):
    _need_clip()
    if not payload_json:
        return gr.update(), gr.update(), gr.update(), gr.update(), gr.update()
    try:
        ev = json.loads(payload_json)
    except json.JSONDecodeError:
        return gr.update(), gr.update(), gr.update(), gr.update(), gr.update()

    ev_key = f"{ev.get('seq', -1)}:{ev.get('ts', '')}"
    if ev.get("seq", -1) != -1 and ev_key == S._last_canvas_seq:
        return gr.update(), gr.update(), gr.update(), gr.update(), gr.update()
    S._last_canvas_seq = ev_key

    i = int(np.clip(int(ev.get("frameIdx", frame_idx)), 0, S.clip["n"] - 1))
    action = ev.get("action", "add")  # 'add' | 'sub'
    ev_type = ev.get("type", "point")
    h, w = S.clip["height"], S.clip["width"]
    t0 = time.perf_counter()

    with S.lock:
        _push_history(i)
        frame_dict = dict(S.masks.get(i, {}))
        cur_u8 = combine(frame_dict)
        base = (cur_u8 >= 128) if cur_u8 is not None else np.zeros((h, w), dtype=bool)
        extra_note = ""

        if ev_type == "brush":
            stroke = decode_mask_png(ev.get("maskPng", ""), h, w)
            if not stroke.any():
                S.edit_history.pop()
                return badge_html("⚠️ 筆刷沒有畫到任何區域", state="warn", pct=0), gr.update(), gr.update(), gr.update(), gr.update()
            if action == "add":
                # Strategy A: brush-add updates obj=1 at frame i as the authoritative anchor
                # and supersedes stale auto-detected conditioning frames for obj=1
                S.seg.drop_auto_for_obj(UNIFIED_OBJ, keep_frame=i)
                cur1 = frame_dict.get(UNIFIED_OBJ)
                m1 = ((cur1 >= 128) if cur1 is not None else np.zeros((h, w), dtype=bool)) | stroke
                S.seg.set_mask(i, UNIFIED_OBJ, m1, is_auto=False)
                frame_dict[UNIFIED_OBJ] = m1.astype(np.uint8) * 255
                tag = "筆刷加入"
            else:
                # Subtract stroke from every object overlapping the stroke on frame i
                hit_any = False
                for o in list(frame_dict.keys()):
                    om = frame_dict[o] >= 128
                    if not (om & stroke).any():
                        continue
                    hit_any = True
                    new_m = om & ~stroke
                    S.seg.drop_auto_for_obj(o, keep_frame=i)
                    if new_m.any():
                        S.seg.set_mask(i, o, new_m, is_auto=False)
                        frame_dict[o] = new_m.astype(np.uint8) * 255
                    else:
                        S.seg.remove_object(o)
                        frame_dict.pop(o, None)
                if not hit_any:
                    S.edit_history.pop()
                    return badge_html("ℹ️ 筆刷沒有碰到已選取的區域", state="idle", pct=0), gr.update(), gr.update(), gr.update(), gr.update()
                tag = "筆刷排除"
        else:
            x, y = float(ev.get("x", 0)), float(ev.get("y", 0))
            if not S.seg.has_prompts():
                if action == "sub":
                    S.edit_history.pop()
                    return badge_html("⚠️ 目前沒有選取區域，請先切換「➕ 加入」", state="warn", pct=0), gr.update(), gr.update(), gr.update(), gr.update()
                res = S.seg.set_prompt(i, UNIFIED_OBJ, points=[[x, y]], labels=[1], is_auto=False)
                frame_dict[UNIFIED_OBJ] = res[UNIFIED_OBJ]
                tag = "點擊加入"
            elif action == "add":
                # Strategy B: add clicked item as its own independent SAM 2 object anchored at frame i!
                # It tracks forward & backward independently without fighting frame 0's mask,
                # and is automatically unioned with everything else in preview & export.
                clicked = S.seg.segment_single_point(i, x, y)
                if not clicked.any():
                    S.edit_history.pop()
                    return badge_html("⚠️ 這個位置沒有辨識出物件，試試改用筆刷", state="warn", pct=0), gr.update(), gr.update(), gr.update(), gr.update()
                new_obj = S.seg.next_obj_id()
                S.seg.set_mask(i, new_obj, clicked, is_auto=False)
                frame_dict[new_obj] = clicked.astype(np.uint8) * 255
                tag = "點擊加入（獨立追蹤物件）"
                extra_note = f"共 {len(S.seg.obj_ids)} 個追蹤層自動聯集"
            else:
                clicked = S.seg.segment_single_point(i, x, y)
                hit_any = False
                for o in list(frame_dict.keys()):
                    om = frame_dict[o] >= 128
                    if not (om & clicked).any():
                        continue
                    hit_any = True
                    new_m = om & ~clicked
                    S.seg.drop_auto_for_obj(o, keep_frame=i)
                    if new_m.any():
                        S.seg.set_mask(i, o, new_m, is_auto=False)
                        frame_dict[o] = new_m.astype(np.uint8) * 255
                    else:
                        S.seg.remove_object(o)
                        frame_dict.pop(o, None)
                if not hit_any:
                    S.edit_history.pop()
                    return badge_html("ℹ️ 點擊位置不在目前選取範圍內", state="idle", pct=0), gr.update(), gr.update(), gr.update(), gr.update()
                tag = "點擊排除"

        S.masks[i] = frame_dict
        S.tracked = False

        vid_upd = gr.update()
        sus_upd = gr.update()
        if auto_retrack and S.seg.has_prompts():
            _run_propagation(anchor_frame=i)
            path, sus_list = _render_track_preview()
            vid_upd = path
            sus_upd = gr.update(choices=sus_list, value=None)
            extra_note = (extra_note + " · " if extra_note else "") + f"已自動從影格 {i} 雙向重追蹤全片"
        else:
            extra_note = (extra_note + " · " if extra_note else "") + f"影格 {i} 已更新，按「▶️ 追蹤全片」即可套用到整部影片"

        pv = _render_preview(i, bg_label, sens, feather, shift, decontam, clean)
        cjs = S.canvas_json(i)

    ms = time.perf_counter() - t0
    dur = f"{ms:.1f}s" if ms >= 1.0 else f"{ms * 1000:.0f}ms"
    return (badge_html(f"✅ {tag}成功（影格 {i}）", state="done", pct=100,
                       detail=_meta_detail(f"耗時 {dur} ｜ {extra_note}")),
            pv, cjs, vid_upd, sus_upd)


def on_undo(i, bg_label, sens, feather, shift, decontam, clean):
    _need_clip()
    i = int(np.clip(int(i), 0, S.clip["n"] - 1))
    if not S.edit_history:
        return badge_html("⚠️ 沒有可復原的操作", state="warn", pct=0), gr.update(), gr.update()
    with S.lock:
        prev_frame, snap, prev_frame_masks = S.edit_history.pop()
        S.seg.restore(snap)
        S.masks[prev_frame] = prev_frame_masks
        S.tracked = False
        pv = _render_preview(i, bg_label, sens, feather, shift, decontam, clean)
        cjs = S.canvas_json(i)
    return badge_html(f"↩️ 已復原一步（影格 {prev_frame}）", state="done", pct=100, detail=_meta_detail()), pv, cjs


def on_reset_mask(i, bg_label, sens, feather, shift, decontam, clean):
    _need_clip()
    i = int(np.clip(int(i), 0, S.clip["n"] - 1))
    base = S.base_auto_masks.get(i)
    if base is None:
        return badge_html("ℹ️ 這個影格沒有自動偵測紀錄，可按「重新自動偵測」", state="idle", pct=0), gr.update(), gr.update()
    with S.lock:
        S.edit_history.clear()
        S.seg.reset()
        S.masks.clear()
        if (base >= 128).any():
            S.seg.set_mask(i, UNIFIED_OBJ, base >= 128, is_auto=True)
        S.masks[i] = {UNIFIED_OBJ: base.copy()}
        S.tracked = False
        pv = _render_preview(i, bg_label, sens, feather, shift, decontam, clean)
        cjs = S.canvas_json(i)
    return badge_html(f"🔄 已重設回自動偵測結果（影格 {i}）", state="done", pct=100, detail=_meta_detail()), pv, cjs


# -------------------------------------------------------------- edge preview (0.01s!)
def on_edge_update(i, bg_label, sens, feather, shift, decontam, clean):
    if not S.clip:
        return gr.update()
    return _render_preview(int(i), bg_label, sens, feather, shift, decontam, clean)


def on_preset(val, i, bg_label, feather, shift, decontam, clean):
    return val, on_edge_update(i, bg_label, val, feather, shift, decontam, clean)


# -------------------------------------------------------------- ③ track
def _run_propagation(progress_fn=None, anchor_frame: int | None = None):
    if anchor_frame is None:
        anchor_frame = S.seg.last_anchor_frame
    S.masks = S.seg.propagate(progress_fn, anchor_frame=anchor_frame)
    S.tracked = True


def on_track():
    _need_clip()
    if not S.seg.has_prompts():
        yield badge_html("⚠️ 請先選取要保留的主體", state="warn", pct=0), gr.update(), gr.update()
        return

    t0 = time.perf_counter()
    with S.lock:
        n_objs = len(S.seg.obj_ids)
        yield badge_html(f"⏳ 正在雙向追蹤全片（{n_objs} 層自動聯集）…", state="busy", pct=8, detail=_meta_detail()), gr.update(), gr.update()
        t_track = time.perf_counter()
        _run_propagation()
        dt_track = time.perf_counter() - t_track

        yield (badge_html("⏳ 正在產生預覽影片…", state="busy", pct=82,
                          detail=_meta_detail(f"追蹤 {dt_track:.1f}s")),
               gr.update(), gr.update())
        t_pv = time.perf_counter()
        path, sus = _render_track_preview()
        dt_pv = time.perf_counter() - t_pv

    total = time.perf_counter() - t0
    msg = "✅ 追蹤完成！播放檢查，有錯可直接跳轉到該影格微調"
    if sus:
        msg = f"✅ 追蹤完成（發現 {len(sus)} 個可疑影格，建議下拉跳轉檢查）"
    yield (badge_html(msg, state="warn" if sus else "done", pct=100,
                      detail=_meta_detail(f"追蹤 {dt_track:.1f}s · 預覽 {dt_pv:.1f}s · 總計 {total:.1f}s")),
           path, gr.update(choices=sus, value=None))


# -------------------------------------------------------------- ④ export
def on_export(formats, bg_mode, bg_color, bg_image, sens, feather, shift, decontam, clean,
              keep_audio, gif_transparent, gif_fps, gif_width):
    _need_clip()
    if not S.seg.has_prompts():
        yield badge_html("⚠️ 請先選取主體並追蹤", state="warn", pct=0), gr.update(), gr.update(), gr.update()
        return
    if not formats:
        yield badge_html("⚠️ 請至少選擇一種輸出格式", state="warn", pct=0), gr.update(), gr.update(), gr.update()
        return

    t0 = time.perf_counter()
    with S.lock:
        if not S.tracked:
            yield badge_html("⏳ 偵測到有未追蹤的修改，先自動追蹤全片…", state="busy", pct=10), gr.update(), gr.update(), gr.update()
            _run_propagation()

        yield badge_html("⏳ 正在精修邊緣並編碼輸出…", state="busy", pct=45, detail=_meta_detail()), gr.update(), gr.update(), gr.update()
        name = time.strftime("nobg_%Y%m%d_%H%M%S")
        out_dir = os.path.join(S.work, "exports", name)

        def alpha_fn(i, rgb):
            return refine_frame(rgb, S.current_mask_u8(i), sensitivity=sens, feather_px=feather,
                                shift=shift, decontam=decontam, clean=clean)

        files = ex.export_all(
            S.clip["files"], alpha_fn, S.clip["fps"], out_dir, formats,
            bg_mode=bg_mode, bg_color=bg_color, bg_image=bg_image, audio=S.clip.get("audio"),
            keep_audio=keep_audio, gif_transparent=gif_transparent, gif_fps=int(gif_fps),
            gif_width=int(gif_width), name=name)
        prune_old_files(os.path.join(S.work, "exports"), keep_latest=4, protected={out_dir})

    preview = next((f for f in files if f.endswith(".mp4")), None)
    gif = next((f for f in files if f.endswith(".gif")), None)
    dt = time.perf_counter() - t0
    yield (badge_html(f"🎉 匯出完成！共 {len(files)} 個檔案", state="done", pct=100,
                      detail=_meta_detail(f"耗時 {dt:.1f}s")),
           files, preview, gif)


def on_clear_cache():
    from .segmenter import clear_predictor_cache
    S._rgb_cache.clear()
    free_gpu_memory()
    if S.seg is None:
        clear_predictor_cache()
    return badge_html("🧹 已釋放暫存與 GPU 快取", state="done", pct=100, detail=_meta_detail())


# ------------------------------------------------------------------- UI
def build_ui() -> tuple[gr.Blocks, dict]:
    blocks_kw, launch_kw = gradio_css_kwargs(gr, "影片自動去背工具", css=APP_CUSTOM_CSS, js=CANVAS_JS)
    with gr.Blocks(**blocks_kw) as demo:
        # Hidden JS <-> Python bridges
        canvas_data = gr.Textbox(value="", elem_id="vbr-canvas-data", elem_classes=["vbr-bridge-hidden"], show_label=False, container=False)
        canvas_event = gr.Textbox(value="", elem_id="vbr-canvas-event", elem_classes=["vbr-bridge-hidden"], show_label=False, container=False)
        canvas_trigger = gr.Button("trigger", elem_id="vbr-canvas-trigger", elem_classes=["vbr-bridge-hidden"])

        with gr.Row():
            with gr.Column(scale=8):
                gr.Markdown(
                    f"## 🎬 影片自動去背工具\n**單頁極速流程**：貼連結／上傳 → 自動偵測 → 點擊／筆刷微調 → 追蹤 → 輸出 ｜ **硬體**：`{get_device_summary()}`"
                )
            with gr.Column(scale=2):
                clear_btn = gr.Button("🧹 釋放快取", variant="secondary", size="sm")

        with gr.Row(elem_id="vbr-main-row"):
            # ---- LEFT COLUMN: Single-page top-to-bottom workflow ----
            with gr.Column(scale=6, elem_id="vbr-left-col"):
                # ① 載入影片
                with gr.Group():
                    gr.Markdown("### ① 載入影片")
                    url = gr.Textbox(label="貼上社群影片連結（IG／Threads／FB／TikTok／YT…）",
                                     placeholder="https://www.instagram.com/reel/…")
                    with gr.Row():
                        dl_btn = gr.Button("⬇️ 下載連結影片", variant="secondary", scale=2)
                    with gr.Accordion("進階：輪播第幾則／cookies（IG 需要登入時）", open=False):
                        item = gr.Number(value=1, precision=0, minimum=1, label="輪播貼文中的第幾則影片")
                        cookies = gr.File(label="cookies.txt（Netscape 格式）", file_types=[".txt"], type="filepath")
                    video = gr.Video(label="影片（也可以直接從手機上傳）", sources=["upload"], height=220)
                    person_only = gr.Checkbox(
                        value=False,
                        label="僅保留人物（開啟後優先只抓人，沒偵測到人自動改用 BiRefNet；關閉則預設連同手中物品／寵物／建築一起留）",
                    )
                    with gr.Accordion("⚙️ 處理設定（裁切／FPS／解析度／模型）", open=False):
                        with gr.Row():
                            start = gr.Number(value=0, label="開始秒數", minimum=0)
                            end = gr.Number(value=0, label="結束秒數（0＝到結尾）", minimum=0)
                        with gr.Row():
                            fps_choice = gr.Dropdown(FPS_CHOICES, value="原始", label="FPS")
                            max_side = gr.Dropdown([480, 720, 1080], value=720, label="解析度（長邊）")
                        max_frames = gr.Slider(30, 900, value=300, step=10, label="最多影格數")
                        model_key = gr.Dropdown(list(SAM2_MODELS), value=DEFAULT_MODEL, label="追蹤模型（T4 推薦 base_plus）")
                    load_btn = gr.Button("⚡ 載入並自動偵測主體", variant="primary", size="lg")

                # ② 主體預覽與微調（單一聯集遮罩）
                with gr.Group():
                    gr.Markdown("### ② 主體預覽與微調（不用切分頁，放大直接點或塗）")
                    with gr.Row():
                        prev_btn = gr.Button("◀ 上一格", scale=1, min_width=80)
                        frame = gr.Slider(0, 1, value=0, step=1, label="影格", interactive=False, scale=4)
                        next_btn = gr.Button("下一格 ▶", scale=1, min_width=80)
                    gr.HTML(CANVAS_HTML)
                    with gr.Row():
                        undo_btn = gr.Button("↩️ 復原一步", variant="secondary", size="sm")
                        reset_btn = gr.Button("🔄 重設回自動偵測", variant="secondary", size="sm")
                    with gr.Accordion("🔍 進階：在目前影格重新偵測／文字指定主體", open=False):
                        custom_prompt = gr.Textbox(value="", label="指定主體（留空＝自動；例：red cup、狗）")
                        thr = gr.Slider(0.1, 0.8, value=0.32, step=0.05, label="文字偵測門檻")
                        redet_btn = gr.Button("🔍 重新自動偵測目前影格", variant="secondary")
                    auto_retrack = gr.Checkbox(
                        value=False,
                        label="⚡ 微調後自動重追蹤全片（開啟＝每次點擊／筆刷自動套用到整部影片；關閉＝手動按下方按鈕）",
                    )
                    track_btn = gr.Button("▶️ 追蹤全片／從修正影格重追蹤", variant="primary", size="lg")

                # ③ 追蹤結果預覽與問題影格
                with gr.Group():
                    gr.Markdown("### ③ 追蹤結果檢查")
                    sus = gr.Dropdown(label="⚠️ 可疑影格（點選立刻跳回上方畫布修正）", choices=[], value=None)
                    track_vid = gr.Video(label="追蹤結果預覽（彩色＝保留的主體）", interactive=False, height=280)

                # ④ 邊緣精修與輸出
                with gr.Group():
                    gr.Markdown("### ④ 邊緣精修與輸出")
                    with gr.Row():
                        preset_smooth = gr.Button("平滑俐落 (20)", size="sm", variant="secondary")
                        preset_std = gr.Button("標準均衡 (50)", size="sm", variant="secondary")
                        preset_hair = gr.Button("極致髮絲 / 毛髮 (85)", size="sm", variant="secondary")
                    sens = gr.Slider(0, 100, value=50, step=1, label="敏銳度（右側預覽即時更新）")
                    feather = gr.Slider(0.0, 25.0, value=0.5, step=0.5, label="羽化柔邊 (px)")
                    with gr.Accordion("⚙️ 進階邊緣微調（去白邊／內縮外擴）", open=False):
                        decontam = gr.Slider(0.0, 1.0, value=0.65, step=0.05, label="去白邊／去溢色強度")
                        shift = gr.Slider(-15, 15, value=0, step=0.5, label="邊緣內縮(−)／外擴(+) px")
                        clean = gr.Checkbox(value=True, label="自動清除小雜點與小破洞")
                    formats = gr.CheckboxGroup(ex.ALL_FORMATS, value=[ex.FMT_MP4, ex.FMT_WEBM], label="輸出格式")
                    with gr.Accordion("MP4 背景與 GIF 設定", open=False):
                        bg_mode = gr.Radio(ex.BG_MODES, value="綠幕", label="MP4 背景（MP4 不支援透明）")
                        bg_color = gr.ColorPicker(value="#00ff00", label="自訂顏色")
                        bg_image = gr.Image(label="自訂背景圖片", type="numpy", sources=["upload"], height=150)
                        gif_transparent = gr.Checkbox(value=True, label="GIF 使用透明背景")
                        gif_fps = gr.Slider(5, 30, value=15, step=1, label="GIF / APNG FPS")
                        gif_width = gr.Slider(160, 1080, value=480, step=20, label="GIF / APNG 寬度")
                    keep_audio = gr.Checkbox(value=True, label="保留原音（MP4 / WebM）")
                    export_btn = gr.Button("💾 產生並下載", variant="primary", size="lg")
                    out_files = gr.File(label="下載檔案", file_count="multiple", interactive=False)
                    out_vid = gr.Video(label="MP4 預覽", interactive=False, height=260)
                    out_gif = gr.Image(label="GIF 預覽", interactive=False, type="filepath", height=240)

            # ---- RIGHT COLUMN: Sticky / Mobile Top-Pinned Live Cutout Preview ----
            with gr.Column(scale=5, elem_id="vbr-right-col"):
                with gr.Column(elem_id="vbr-preview-sticky"):
                    status = gr.HTML(
                        value=badge_html("⚪ 尚未載入影片", state="idle", pct=0),
                        elem_id="vbr-status-badge",
                    )
                    preview_bg = gr.Radio(
                        choices=list(PREVIEW_BG_MODES.keys()),
                        value="棋盤格（透明）",
                        label="👁️ 預覽底色（0.01s 即時切換）",
                    )
                    out_preview = gr.Image(
                        label="目前影格去背預覽",
                        elem_id="vbr-main-preview",
                        show_label=False,
                        interactive=False,
                    )

        # ---------------------------------------------------------- events
        edge_args = [preview_bg, sens, feather, shift, decontam, clean]

        clear_btn.click(on_clear_cache, None, status)
        dl_btn.click(on_download, [url, item, cookies], [video, status])
        load_btn.click(
            on_load_and_detect,
            [video, start, end, fps_choice, max_side, max_frames, model_key,
             person_only, custom_prompt, thr] + edge_args,
            [status, out_preview, frame, canvas_data, sus, track_vid, out_files, out_vid, out_gif],
        )

        # Only fire on slider release (no double render with prev/next/jump!)
        frame.release(on_frame_release, [frame] + edge_args, [out_preview, canvas_data], show_progress="hidden")
        prev_btn.click(lambda i, *a: on_step(i, -1, *a), [frame] + edge_args, [frame, out_preview, canvas_data], show_progress="hidden")
        next_btn.click(lambda i, *a: on_step(i, 1, *a), [frame] + edge_args, [frame, out_preview, canvas_data], show_progress="hidden")
        sus.change(on_jump, [sus] + edge_args, [frame, out_preview, canvas_data], show_progress="hidden")

        canvas_trigger.click(
            on_canvas_event,
            [canvas_event, frame, auto_retrack] + edge_args,
            [status, out_preview, canvas_data, track_vid, sus],
            show_progress="hidden",
        )
        undo_btn.click(on_undo, [frame] + edge_args, [status, out_preview, canvas_data], show_progress="hidden")
        reset_btn.click(on_reset_mask, [frame] + edge_args, [status, out_preview, canvas_data], show_progress="hidden")
        redet_btn.click(on_redetect, [frame, person_only, custom_prompt, thr] + edge_args, [status, out_preview, canvas_data, sus])

        track_btn.click(on_track, None, [status, track_vid, sus])

        for btn, val in [(preset_smooth, 20), (preset_std, 50), (preset_hair, 85)]:
            btn.click(lambda *a, v=val: on_preset(v, *a),
                      [frame, preview_bg, feather, shift, decontam, clean],
                      [sens, out_preview], show_progress="hidden")

        for sl in (sens, feather, decontam, shift):
            sl.release(on_edge_update, [frame] + edge_args, out_preview, show_progress="hidden", trigger_mode="always_last")
        clean.change(on_edge_update, [frame] + edge_args, out_preview, show_progress="hidden")
        preview_bg.change(on_edge_update, [frame] + edge_args, out_preview, show_progress="hidden")

        export_btn.click(
            on_export,
            [formats, bg_mode, bg_color, bg_image, sens, feather, shift, decontam, clean,
             keep_audio, gif_transparent, gif_fps, gif_width],
            [status, out_files, out_vid, out_gif],
        )

    return demo, launch_kw


def start_cloudflare_tunnel(port: int) -> tuple[subprocess.Popen | None, str | None]:
    """Start a free trycloudflare.com tunnel pointing at localhost:port (backup for mobile)."""
    cf = shutil.which("cloudflared")
    if not cf:
        return None, None
    proc = subprocess.Popen(
        [cf, "tunnel", "--no-autoupdate", "--url", f"http://127.0.0.1:{port}"],
        stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, bufsize=1,
    )
    deadline = time.time() + 25
    pat = re.compile(r"https://[a-zA-Z0-9-]+\.trycloudflare\.com")
    while time.time() < deadline:
        line = proc.stdout.readline() if proc.stdout else ""
        if not line:
            if proc.poll() is not None:
                break
            time.sleep(0.2)
            continue
        m = pat.search(line)
        if m:
            return proc, m.group(0)
    return proc, None


def launch(
    share: bool = True,
    password: str | None = None,
    port: int | None = None,
    debug: bool = False,
    tunnel: str = "gradio",
):
    """Launch the single-page UI.

    tunnel: 'gradio' (default gradio.live), 'cloudflare' (trycloudflare.com), or 'both'.
    """
    os.makedirs(WORK_ROOT, exist_ok=True)
    demo, launch_kw = build_ui()
    demo.queue(max_size=24)
    use_port = port or 7860
    use_share = share and tunnel in ("gradio", "both")
    auth = ("user", password) if password else None
    launch_kw.update(
        share=use_share,
        auth=auth,
        server_name="0.0.0.0",
        server_port=use_port,
        debug=debug,
        allowed_paths=[WORK_ROOT],
        show_error=True,
    )

    cf_proc = None
    if tunnel in ("cloudflare", "both"):
        cf_proc, cf_url = start_cloudflare_tunnel(use_port)
        if cf_url:
            print(f"\n🌐 Cloudflare 備援連結（安卓手機較穩）：{cf_url}\n")
        else:
            print("\n⚠️ Cloudflare Tunnel 未能啟動（請確認已安裝 cloudflared），改用 gradio.live\n")
            launch_kw["share"] = True

    try:
        return demo.launch(**launch_kw)
    finally:
        if cf_proc is not None:
            cf_proc.terminate()
