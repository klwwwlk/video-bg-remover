"""Mobile-friendly Gradio interface."""
from __future__ import annotations

import os
import shutil
import tempfile
import threading
import time

import cv2
import gradio as gr
import numpy as np

from . import exporter as ex
from .downloader import DownloadError, download_video
from .matting import combine, refine_alpha
from .render import checkerboard, overlay
from .segmenter import DEFAULT_MODEL, SAM2_MODELS
from .video_io import extract, read_rgb

WORK_ROOT = os.environ.get("VBR_WORK", os.path.join(tempfile.gettempdir(), "vbr_work"))
NEW_OBJ = "➕ 新主體"
MODE_POS = "➕ 點選＝保留"
MODE_NEG = "➖ 點選＝排除"
FPS_CHOICES = ["原始", "30", "24", "15", "10"]

QUICK_PROMPTS = {"🧑 人物": "person", "🐶 寵物": "dog. cat", "📦 物品": "object", "🚗 車輛": "car. motorcycle"}


class Session:
    """Single-user state (the Colab runtime belongs to one person)."""

    def __init__(self):
        self.lock = threading.RLock()
        self.clip: dict | None = None
        self.seg = None
        self.detector = None
        self.masks: dict[int, dict] = {}
        self.dets: list[dict] = []
        self.det_frame = -1
        self.tracked = False
        self.next_obj = 1
        self.work = WORK_ROOT
        self._rgb_cache: dict[int, np.ndarray] = {}

    def rgb(self, i: int) -> np.ndarray:
        if i not in self._rgb_cache:
            if len(self._rgb_cache) > 32:
                self._rgb_cache.clear()
            self._rgb_cache[i] = read_rgb(self.clip["files"][i])
        return self._rgb_cache[i]

    def frame_points(self, i: int) -> list:
        pts = []
        if self.seg is None:
            return pts
        for (f, o), p in self.seg.prompts.items():
            if f == i:
                pts += [(x, y, lab, o) for (x, y), lab in zip(p["points"], p["labels"])]
        return pts

    def render(self, i: int) -> np.ndarray | None:
        if not self.clip:
            return None
        i = int(np.clip(i, 0, self.clip["n"] - 1))
        boxes = None
        if self.dets and self.det_frame == i:
            boxes = [(d["box"], f"#{k + 1} {d['label']} {d['score']:.2f}") for k, d in enumerate(self.dets)]
        return overlay(self.rgb(i), self.masks.get(i), self.frame_points(i), boxes)


S = Session()


# ------------------------------------------------------------------ helpers
def _need_clip():
    if not S.clip or S.seg is None:
        raise gr.Error("請先在「① 載入影片」完成「準備影片」")


def _obj_choices(selected=None):
    ids = S.seg.obj_ids if S.seg else []
    choices = [NEW_OBJ] + [f"主體 {o}" for o in ids]
    if selected is None or selected not in choices:
        selected = choices[-1] if ids else NEW_OBJ
    return gr.update(choices=choices, value=selected)


def _brush_obj_choices(selected=None):
    ids = S.seg.obj_ids if S.seg else []
    choices = [f"主體 {o}" for o in ids] or ["主體 1"]
    if selected not in choices:
        selected = choices[0]
    return gr.update(choices=choices, value=selected)


def _parse_obj(label: str | None, create: bool = True) -> int:
    if label and label.startswith("主體 "):
        return int(label.split()[-1])
    if not create:
        raise gr.Error("請先選擇主體")
    o = S.next_obj
    S.next_obj += 1
    return o


def _status(msg: str) -> str:
    if not S.clip:
        return msg
    c = S.clip
    objs = len(S.seg.obj_ids) if S.seg else 0
    track = "✅ 已追蹤" if S.tracked else ("⚠️ 尚未追蹤／需重新追蹤" if objs else "—")
    return (f"{msg}\n\n`{c['width']}×{c['height']} · {c['n']} 影格 · {c['fps']:.1f} fps` · "
            f"主體數：**{objs}** · 追蹤狀態：{track}")


# ------------------------------------------------------------------ ① load
def on_download(url, item, cookies):
    try:
        path = download_video(url, os.path.join(S.work, "download"), cookies_path=cookies, item=int(item or 1))
    except DownloadError as e:
        raise gr.Error(str(e), duration=None)
    return path, "✅ 下載完成！確認影片後按「準備影片」。"


def on_prepare(video, start, end, fps_choice, max_side, max_frames, model_key, progress=gr.Progress()):
    if not video:
        raise gr.Error("請先貼上連結下載，或上傳一支影片")
    with S.lock:
        progress(0.05, desc="擷取影格…")
        os.makedirs(S.work, exist_ok=True)
        clip_dir = os.path.join(S.work, "clip")
        shutil.rmtree(clip_dir, ignore_errors=True)
        os.makedirs(clip_dir)
        fps = None if fps_choice == "原始" else float(fps_choice)
        try:
            clip = extract(video, clip_dir, start, end, fps, int(max_side), int(max_frames))
        except Exception as e:
            raise gr.Error(f"讀取影片失敗：{e}")
        S.clip = clip
        S._rgb_cache.clear()
        S.masks, S.dets, S.det_frame, S.tracked, S.next_obj = {}, [], -1, False, 1

        progress(0.35, desc="載入 SAM 2 模型（第一次需下載，約 1 分鐘）…")
        from .segmenter import VideoSegmenter

        if S.seg is None or S.seg.model_id != SAM2_MODELS.get(model_key, model_key):
            S.seg = None
            S.seg = VideoSegmenter(model_key)
        progress(0.7, desc="分析影片…")
        S.seg.load_video(clip["frames_dir"], clip["n"])

    notes = "\n".join(clip["notes"])
    msg = "✅ 影片準備完成！到「② 選主體」用自動偵測或直接點畫面選擇要保留的主體。" + (f"\n\n{notes}" if notes else "")
    return (_status(msg), gr.update(maximum=clip["n"] - 1, value=0, interactive=True), S.render(0),
            _obj_choices(), gr.update(choices=[], value=[]), gr.update(choices=[], value=None), None)


# ------------------------------------------------------------- navigation
def on_frame(i):
    return S.render(int(i)) if S.clip else None


def on_step(i, d):
    if not S.clip:
        return 0, None
    i = int(np.clip(int(i) + d, 0, S.clip["n"] - 1))
    return i, S.render(i)


# ------------------------------------------------------------ ② select
def on_detect(i, prompt, thr):
    _need_clip()
    from .detector import TextDetector, normalize_prompt

    text, unknown = normalize_prompt(prompt)
    if unknown:
        gr.Warning(f"看不懂的中文詞：{'、'.join(unknown)}，請改用英文（例如 dog、red cup）")
    if not text:
        raise gr.Error("請輸入要偵測的主體，例如 person、dog、cup")
    with S.lock:
        if S.detector is None:
            gr.Info("第一次使用，正在下載偵測模型…")
            S.detector = TextDetector()
        i = int(i)
        S.dets = S.detector.detect(S.rgb(i), text, box_threshold=float(thr))
        S.det_frame = i
    if not S.dets:
        gr.Warning("沒有偵測到，試著降低「偵測門檻」、換個描述，或直接點畫面選取")
    choices = [f"#{k + 1} {d['label']} ({d['score']:.2f})" for k, d in enumerate(S.dets)]
    default = choices[:1]
    return S.render(i), gr.update(choices=choices, value=default), _status(
        f"🔍 偵測到 {len(S.dets)} 個，勾選要保留的再按「加入勾選的主體」")


def on_add_dets(i, selected):
    _need_clip()
    i = int(i)
    if not S.dets or S.det_frame != i:
        raise gr.Error("請先在這個影格按「自動偵測」")
    if not selected:
        raise gr.Error("請至少勾選一個")
    with S.lock:
        for label in selected:
            k = int(label.split()[0][1:]) - 1
            obj = _parse_obj(None)
            S.masks.setdefault(i, {}).update(S.seg.set_prompt(i, obj, box=S.dets[k]["box"]))
        S.dets, S.det_frame, S.tracked = [], -1, False
    return (S.render(i), _obj_choices(), gr.update(choices=[], value=[]), _brush_obj_choices(),
            _status("✅ 已加入！不準的地方可以點選修正，然後到「③ 追蹤」"))


def on_click(i, mode, target, evt: gr.SelectData):
    _need_clip()
    i = int(i)
    x, y = evt.index[0], evt.index[1]
    label = 1 if mode == MODE_POS else 0
    with S.lock:
        if target == NEW_OBJ and label == 0:
            raise gr.Error("新主體請先用「保留」點一下")
        obj = _parse_obj(target)
        p = S.seg.prompts.get((i, obj), {"box": None, "points": [], "labels": []})
        if (i, obj) in S.seg.mask_prompts:
            gr.Warning("這個影格原本的筆刷修正會被點選取代")
        pts, labs = p["points"] + [[float(x), float(y)]], p["labels"] + [label]
        S.masks.setdefault(i, {}).update(S.seg.set_prompt(i, obj, box=p["box"], points=pts, labels=labs))
        S.tracked = False
    return S.render(i), _obj_choices(f"主體 {obj}"), _brush_obj_choices(f"主體 {obj}"), _status(
        f"已在主體 {obj} 加入{'保留' if label else '排除'}點")


def on_undo(i, target):
    _need_clip()
    i = int(i)
    obj = _parse_obj(target, create=False)
    with S.lock:
        p = S.seg.prompts.get((i, obj))
        if not p or not p["points"]:
            raise gr.Error("這個影格沒有可以復原的點")
        res = S.seg.set_prompt(i, obj, box=p["box"], points=p["points"][:-1], labels=p["labels"][:-1])
        if res:
            S.masks.setdefault(i, {}).update(res)
        else:
            S.masks.get(i, {}).pop(obj, None)
        S.tracked = False
    return S.render(i), _obj_choices(target), _brush_obj_choices(), _status("↩️ 已復原")


def on_remove_obj(i, target):
    _need_clip()
    obj = _parse_obj(target, create=False)
    with S.lock:
        S.seg.remove_object(obj)
        for m in S.masks.values():
            m.pop(obj, None)
    return S.render(int(i)), _obj_choices(), _brush_obj_choices(), _status(f"🗑️ 已刪除主體 {obj}")


def on_reset(i):
    _need_clip()
    with S.lock:
        S.seg.reset()
        S.masks, S.dets, S.det_frame, S.tracked, S.next_obj = {}, [], -1, False, 1
    return S.render(int(i)), _obj_choices(), _brush_obj_choices(), _status("🔄 已清除所有選取")


# -------------------------------------------------------------- ③ track
def _suspicious_frames() -> list[str]:
    n = S.clip["n"]
    areas = []
    for f in range(n):
        m = combine(S.masks.get(f))
        areas.append(int((m >= 128).sum()) if m is not None else 0)
    out = []
    for f in range(n):
        prev = areas[f - 1] if f else areas[f]
        if areas[f] == 0:
            out.append(f"影格 {f}：主體消失")
        elif prev and abs(areas[f] - prev) / prev > 0.25:
            out.append(f"影格 {f}：面積突變 {100 * (areas[f] - prev) / prev:+.0f}%")
    return out[:40]


def on_track(progress=gr.Progress()):
    _need_clip()
    if not S.seg.has_prompts():
        raise gr.Error("請先在「② 選主體」選擇要保留的主體")
    t0 = time.time()
    with S.lock:
        n = S.clip["n"]
        progress(0, desc="追蹤中…")
        S.masks = S.seg.propagate(lambda d, tot: progress(0.85 * d / tot, desc=f"追蹤中 {d}/{tot}"))
        S.tracked = True
        progress(0.88, desc="產生預覽影片…")
        h, w = S.clip["height"], S.clip["width"]
        s = min(1.0, 540 / max(h, w))
        pw, ph = int(w * s) // 2 * 2, int(h * s) // 2 * 2
        path = os.path.join(S.work, f"track_preview_{int(time.time())}.mp4")
        writer = ex.PreviewWriter(path, pw, ph, S.clip["fps"])
        for f in range(n):
            writer.write(overlay(S.rgb(f), S.masks.get(f)))
        writer.close()
    sus = _suspicious_frames()
    msg = f"✅ 追蹤完成（{time.time() - t0:.0f} 秒）。播放預覽檢查，有錯的影格用「④ 筆刷微調」修正後再重新追蹤。"
    if sus:
        msg += f"\n\n⚠️ 有 {len(sus)} 個可疑影格，可從下拉選單跳過去檢查。"
    return path, gr.update(choices=sus, value=None), _status(msg)


def on_jump(choice):
    if not choice or not S.clip:
        return gr.update(), gr.update()
    f = int(choice.split("：")[0].split()[-1])
    return f, S.render(f)


# -------------------------------------------------------------- ④ brush
def on_to_editor(i):
    _need_clip()
    i = int(i)
    img = overlay(S.rgb(i), S.masks.get(i), tint=0.35)
    return {"background": img, "layers": [], "composite": img}


def _parse_brush(ev, h: int, w: int):
    add = np.zeros((h, w), bool)
    rem = np.zeros((h, w), bool)
    if not ev:
        return add, rem
    layers = [L for L in (ev.get("layers") or []) if L is not None]
    for L in layers:
        L = np.asarray(L)
        if L.shape[:2] != (h, w):
            L = cv2.resize(L, (w, h), interpolation=cv2.INTER_NEAREST)
        a = L[..., 3] > 10 if L.shape[-1] == 4 else L[..., :3].sum(-1) > 0
        r, g = L[..., 0].astype(int), L[..., 1].astype(int)
        add |= a & (g > r)
        rem |= a & (r >= g)
    return add, rem


def on_apply_brush(i, target, ev):
    _need_clip()
    i = int(i)
    obj = _parse_obj(target, create=False)
    if obj not in S.seg.obj_ids:
        raise gr.Error("請先在「② 選主體」建立主體")
    h, w = S.clip["height"], S.clip["width"]
    add, rem = _parse_brush(ev, h, w)
    if not add.any() and not rem.any():
        raise gr.Error("畫布上沒有筆刷痕跡：綠色＝新增、紅色＝移除")
    with S.lock:
        cur = S.masks.get(i, {}).get(obj)
        base = (cur >= 128) if cur is not None else np.zeros((h, w), bool)
        new = (base | add) & ~rem
        S.masks.setdefault(i, {}).update(S.seg.set_mask(i, obj, new))
        S.tracked = False
    img = overlay(S.rgb(i), S.masks.get(i), tint=0.35)
    return (S.render(i), {"background": img, "layers": [], "composite": img},
            _status(f"✅ 已套用筆刷到影格 {i}（主體 {obj}）。修完所有問題影格後，按「重新追蹤」。"))


# -------------------------------------------------------------- ⑤ export
def _alpha_fn(strength, shift, clean):
    def fn(i, rgb):
        return refine_alpha(rgb, combine(S.masks.get(i)), float(strength), int(shift), bool(clean))
    return fn


def on_preview_cutout(i, strength, shift, clean):
    _need_clip()
    i = int(i)
    rgb = S.rgb(i)
    a = _alpha_fn(strength, shift, clean)(i, rgb)
    return ex.composite(rgb, a, checkerboard(*rgb.shape[:2]))


def on_export(formats, bg_mode, bg_color, bg_image, strength, shift, clean, keep_audio,
              gif_transparent, gif_fps, gif_width, progress=gr.Progress()):
    _need_clip()
    if not S.seg.has_prompts():
        raise gr.Error("請先選擇主體並追蹤")
    if not S.tracked:
        gr.Info("偵測到尚未追蹤或有新的修正，先自動追蹤全片…")
        on_track(progress)
    name = time.strftime("nobg_%Y%m%d_%H%M%S")
    out_dir = os.path.join(S.work, "exports", name)
    with S.lock:
        files = ex.export_all(
            S.clip["files"], _alpha_fn(strength, shift, clean), S.clip["fps"], out_dir, formats,
            bg_mode=bg_mode, bg_color=bg_color, bg_image=bg_image, audio=S.clip.get("audio"),
            keep_audio=keep_audio, gif_transparent=gif_transparent, gif_fps=int(gif_fps),
            gif_width=int(gif_width), name=name, progress=lambda p, m: progress(p, desc=m))
    preview = next((f for f in files if f.endswith(".mp4")), None)
    gif = next((f for f in files if f.endswith(".gif")), None)
    return files, preview, gif, _status(f"🎉 完成！共 {len(files)} 個檔案，點檔名即可下載。")


# ------------------------------------------------------------------- UI
CSS = """
.gradio-container {max-width: 860px !important; margin: auto;}
button {min-height: 46px;}
#frame-img img {touch-action: manipulation;}
footer {display: none !important;}
"""

HELP = """
**使用步驟：** ① 貼連結或上傳 → 準備影片　② 自動偵測或點畫面選主體　③ 追蹤全片
④（需要時）筆刷修正錯誤影格 → 重新追蹤　⑤ 選格式輸出
"""


def build_ui() -> gr.Blocks:
    with gr.Blocks(title="影片自動去背") as demo:
        gr.Markdown("## 🎬 影片自動去背\n" + HELP)
        status = gr.Markdown("👋 從「① 載入影片」開始")

        img = gr.Image(label="目前影格（點畫面可新增／排除選取點）", interactive=False, elem_id="frame-img",
                       type="numpy", height=420, buttons=["fullscreen"])
        with gr.Row():
            prev_btn = gr.Button("◀ 上一格", scale=1, min_width=80)
            frame = gr.Slider(0, 1, value=0, step=1, label="影格", interactive=False, scale=4)
            next_btn = gr.Button("下一格 ▶", scale=1, min_width=80)

        with gr.Tabs():
            # ① ---------------------------------------------------------
            with gr.Tab("① 載入影片"):
                url = gr.Textbox(label="貼上社群影片連結", placeholder="https://www.instagram.com/reel/…")
                with gr.Accordion("進階：輪播第幾則／cookies（IG 要求登入時使用）", open=False):
                    item = gr.Number(value=1, precision=0, minimum=1, label="輪播貼文中的第幾則影片")
                    cookies = gr.File(label="cookies.txt（Netscape 格式）", file_types=[".txt"], type="filepath")
                dl_btn = gr.Button("⬇️ 下載連結影片", variant="secondary")
                video = gr.Video(label="影片（也可以直接從手機上傳）", sources=["upload"], height=280)
                with gr.Accordion("處理設定", open=False):
                    with gr.Row():
                        start = gr.Number(value=0, label="開始秒數", minimum=0)
                        end = gr.Number(value=0, label="結束秒數（0＝到結尾）", minimum=0)
                    with gr.Row():
                        fps_choice = gr.Dropdown(FPS_CHOICES, value="原始", label="FPS")
                        max_side = gr.Dropdown([480, 720, 1080], value=720, label="解析度（長邊）")
                    max_frames = gr.Slider(30, 900, value=300, step=10, label="最多影格數（越多越慢、越吃記憶體）")
                    model_key = gr.Dropdown(list(SAM2_MODELS), value=DEFAULT_MODEL, label="追蹤模型")
                prep_btn = gr.Button("✅ 準備影片", variant="primary")

            # ② ---------------------------------------------------------
            with gr.Tab("② 選主體"):
                gr.Markdown("**自動偵測**：輸入任何主體（英文最準，常用中文也可），或用快速按鈕。")
                with gr.Row():
                    quick = [gr.Button(k, size="sm", min_width=60) for k in QUICK_PROMPTS]
                prompt = gr.Textbox(value="person", label="要保留的主體", placeholder="person / dog / red cup / 吉他")
                thr = gr.Slider(0.1, 0.8, value=0.3, step=0.05, label="偵測門檻（偵測不到就調低）")
                det_btn = gr.Button("🔍 自動偵測此影格", variant="primary")
                dets = gr.CheckboxGroup(label="偵測結果（勾選要保留的）", choices=[])
                add_btn = gr.Button("➕ 加入勾選的主體")
                gr.Markdown("**點選修正**：選好模式後直接點上方畫面。綠點＝保留、紅點＝排除。")
                with gr.Row():
                    mode = gr.Radio([MODE_POS, MODE_NEG], value=MODE_POS, label="點選模式")
                    target = gr.Dropdown([NEW_OBJ], value=NEW_OBJ, label="作用在哪個主體")
                with gr.Row():
                    undo_btn = gr.Button("↩️ 復原上一點", size="sm")
                    rm_btn = gr.Button("🗑️ 刪除此主體", size="sm")
                    reset_btn = gr.Button("🔄 全部重來", size="sm", variant="stop")

            # ③ ---------------------------------------------------------
            with gr.Tab("③ 追蹤"):
                track_btn = gr.Button("▶️ 追蹤全片／重新追蹤", variant="primary")
                track_vid = gr.Video(label="追蹤結果預覽（彩色＝保留的主體）", interactive=False, height=320)
                sus = gr.Dropdown(label="⚠️ 可疑影格（點選跳過去檢查）", choices=[], value=None)

            # ④ ---------------------------------------------------------
            with gr.Tab("④ 筆刷微調"):
                gr.Markdown("1. 用上方滑桿切到有錯的影格 → 2. 按「送到畫布」→ 3. **綠色筆刷＝新增、紅色筆刷＝移除** → "
                            "4. 套用 → 5. 全部修完後到「③」重新追蹤（修正會自動延伸到前後影格）")
                brush_target = gr.Dropdown(["主體 1"], value="主體 1", label="修正哪個主體")
                to_editor_btn = gr.Button("🖌️ 把目前影格送到畫布")
                editor = gr.ImageEditor(
                    label="筆刷畫布", type="numpy", image_mode="RGBA", sources=[], transforms=[], layers=False,
                    brush=gr.Brush(colors=["#00ff00", "#ff0000"], default_color="#00ff00", color_mode="fixed"),
                    eraser=gr.Eraser(), height=460)
                apply_btn = gr.Button("✅ 套用筆刷", variant="primary")

            # ⑤ ---------------------------------------------------------
            with gr.Tab("⑤ 輸出"):
                formats = gr.CheckboxGroup(ex.ALL_FORMATS, value=[ex.FMT_MP4, ex.FMT_WEBM], label="輸出格式")
                with gr.Accordion("MP4 背景", open=True):
                    bg_mode = gr.Radio(ex.BG_MODES, value="綠幕", label="背景（MP4 不支援透明）")
                    bg_color = gr.ColorPicker(value="#00ff00", label="自訂顏色")
                    bg_image = gr.Image(label="自訂背景圖片", type="numpy", sources=["upload"], height=160)
                with gr.Accordion("邊緣精修", open=False):
                    strength = gr.Slider(0, 3, value=1, step=0.25, label="邊緣柔化／髮絲精修強度（0＝關閉）")
                    shift = gr.Slider(-6, 6, value=0, step=1, label="邊緣內縮(−)／外擴(+)像素（有殘留背景就往負調）")
                    clean = gr.Checkbox(value=True, label="自動清除小雜點與小破洞")
                    pv_btn = gr.Button("👀 預覽目前影格去背效果", size="sm")
                    pv_img = gr.Image(label="去背預覽（格子＝透明）", interactive=False, height=300)
                with gr.Accordion("GIF / 動態 PNG 設定", open=False):
                    gif_transparent = gr.Checkbox(value=True, label="GIF 使用透明背景（否則使用 MP4 背景）")
                    gif_fps = gr.Slider(5, 30, value=15, step=1, label="GIF / APNG FPS")
                    gif_width = gr.Slider(160, 1080, value=480, step=20, label="GIF / APNG 寬度")
                keep_audio = gr.Checkbox(value=True, label="保留原音（MP4 / WebM）")
                export_btn = gr.Button("💾 產生檔案", variant="primary")
                out_files = gr.File(label="下載", file_count="multiple", interactive=False)
                out_vid = gr.Video(label="MP4 預覽", interactive=False, height=300)
                out_gif = gr.Image(label="GIF 預覽", interactive=False, type="filepath", height=300)

        # ---------------------------------------------------------- events
        dl_btn.click(on_download, [url, item, cookies], [video, status])
        prep_btn.click(on_prepare, [video, start, end, fps_choice, max_side, max_frames, model_key],
                       [status, frame, img, target, dets, sus, track_vid])
        frame.change(on_frame, frame, img, show_progress="hidden", trigger_mode="always_last")
        prev_btn.click(lambda i: on_step(i, -1), frame, [frame, img], show_progress="hidden")
        next_btn.click(lambda i: on_step(i, 1), frame, [frame, img], show_progress="hidden")

        for b, (k, v) in zip(quick, QUICK_PROMPTS.items()):
            b.click(lambda v=v: v, None, prompt).then(on_detect, [frame, prompt, thr], [img, dets, status])
        det_btn.click(on_detect, [frame, prompt, thr], [img, dets, status])
        add_btn.click(on_add_dets, [frame, dets], [img, target, dets, brush_target, status])
        img.select(on_click, [frame, mode, target], [img, target, brush_target, status])
        undo_btn.click(on_undo, [frame, target], [img, target, brush_target, status])
        rm_btn.click(on_remove_obj, [frame, target], [img, target, brush_target, status])
        reset_btn.click(on_reset, frame, [img, target, brush_target, status])

        track_btn.click(on_track, None, [track_vid, sus, status])
        sus.change(on_jump, sus, [frame, img])

        to_editor_btn.click(on_to_editor, frame, editor)
        apply_btn.click(on_apply_brush, [frame, brush_target, editor], [img, editor, status])

        pv_btn.click(on_preview_cutout, [frame, strength, shift, clean], pv_img)
        export_btn.click(on_export, [formats, bg_mode, bg_color, bg_image, strength, shift, clean, keep_audio,
                                     gif_transparent, gif_fps, gif_width], [out_files, out_vid, out_gif, status])
    return demo


def launch(share: bool = True, password: str | None = None, port: int | None = None, debug: bool = False):
    os.makedirs(WORK_ROOT, exist_ok=True)
    demo = build_ui()
    demo.queue(default_concurrency_limit=1)
    auth = ("user", password) if password else None
    return demo.launch(share=share, auth=auth, server_name="0.0.0.0", server_port=port, debug=debug,
                       allowed_paths=[WORK_ROOT], css=CSS, theme=gr.themes.Soft(), show_error=True)
