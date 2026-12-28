"""HTML5 Pan/Zoom/Point/Brush Canvas + Responsive Single-Page CSS/Badge
(adapted from Ultimate-AI-BG-remover and extended with direct brush painting & video frame sync).
"""
from __future__ import annotations

import base64
import html
import json

import cv2
import numpy as np

CANVAS_MAX_SIDE = 960


def _encode_jpg(rgb: np.ndarray, quality: int = 85) -> str:
    ok, buf = cv2.imencode(".jpg", cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR), [cv2.IMWRITE_JPEG_QUALITY, quality])
    if not ok:
        raise RuntimeError("JPEG encode failed")
    return "data:image/jpeg;base64," + base64.b64encode(buf.tobytes()).decode("ascii")


def _encode_mask_png(mask_u8: np.ndarray) -> str:
    ok, buf = cv2.imencode(".png", mask_u8, [cv2.IMWRITE_PNG_COMPRESSION, 4])
    if not ok:
        raise RuntimeError("PNG encode failed")
    return "data:image/png;base64," + base64.b64encode(buf.tobytes()).decode("ascii")


def decode_mask_png(data_url: str, target_h: int, target_w: int) -> np.ndarray:
    """Decode a base64 PNG data URL sent by the browser brush into a bool HxW mask."""
    if not data_url:
        return np.zeros((target_h, target_w), dtype=bool)
    b64 = data_url.split(",", 1)[-1]
    raw = base64.b64decode(b64)
    arr = np.frombuffer(raw, dtype=np.uint8)
    img = cv2.imdecode(arr, cv2.IMREAD_UNCHANGED)
    if img is None:
        return np.zeros((target_h, target_w), dtype=bool)
    if img.ndim == 3:
        mask = img[..., 3] > 20 if img.shape[2] == 4 else img.max(axis=2) > 20
    else:
        mask = img > 20
    if mask.shape != (target_h, target_w):
        mask = cv2.resize(mask.astype(np.uint8), (target_w, target_h), interpolation=cv2.INTER_NEAREST) > 0
    return mask


def encode_canvas_payload(
    rgb: np.ndarray,
    mask_u8: np.ndarray | None,
    frame_idx: int,
    points: list | None = None,
    version: int = 1,
    max_side: int = CANVAS_MAX_SIDE,
) -> str:
    """Pack resized RGB + mask + click markers into JSON for the HTML5 canvas."""
    oh, ow = rgb.shape[:2]
    s = min(1.0, max_side / max(oh, ow))
    dw, dh = max(1, int(round(ow * s))), max(1, int(round(oh * s)))
    if (dw, dh) != (ow, oh):
        disp_rgb = cv2.resize(rgb, (dw, dh), interpolation=cv2.INTER_AREA)
    else:
        disp_rgb = rgb
    if mask_u8 is not None:
        disp_mask = cv2.resize(mask_u8, (dw, dh), interpolation=cv2.INTER_NEAREST) if (dw, dh) != (ow, oh) else mask_u8
        mask_url = _encode_mask_png(disp_mask)
    else:
        mask_url = ""
    pts = [
        {"x": float(x), "y": float(y), "label": int(lab)}
        for x, y, lab, *_ in (points or [])
    ]
    return json.dumps({
        "rgb": _encode_jpg(disp_rgb),
        "mask": mask_url,
        "origW": int(ow),
        "origH": int(oh),
        "dispW": int(dw),
        "dispH": int(dh),
        "frameIdx": int(frame_idx),
        "points": pts,
        "version": int(version),
    })


def badge_html(text: str, state: str = "idle", pct: int = 0, detail: str = "") -> str:
    cls_map = {
        "idle": ("bg-pill bg-pill-idle", "is-busy"),
        "busy": ("bg-pill bg-pill-busy", "is-busy"),
        "stage1": ("bg-pill bg-pill-stage1", "is-stage1"),
        "done": ("bg-pill bg-pill-done", "is-done"),
        "warn": ("bg-pill bg-pill-warn", "is-warn"),
        "error": ("bg-pill bg-pill-err", "is-error"),
    }
    pill_cls, fill_cls = cls_map.get(state, cls_map["idle"])
    p = int(max(0, min(100, pct)))
    detail_html = f'<div class="bg-prog-detail">{html.escape(detail)}</div>' if detail else ""
    return (
        f'<div class="bg-status-row">'
        f'<span class="{pill_cls}" data-state="{html.escape(state)}">{html.escape(text)}</span>'
        f'<button type="button" id="vbr-pin-toggle" class="bg-pin-btn active">📌 已固定預覽</button>'
        f'</div>'
        f'<div class="bg-prog-wrap">'
        f'<div class="bg-prog-head"><span>處理進度</span><span class="bg-prog-pct">{p}%</span></div>'
        f'<div class="bg-prog-track"><div class="bg-prog-fill {fill_cls}" style="width:{p}%;"></div></div>'
        f'{detail_html}'
        f'</div>'
    )


APP_CUSTOM_CSS = """
.gradio-container { max-width: 1180px !important; margin: auto; }
button { min-height: 44px; }
footer { display: none !important; }
.vbr-bridge-hidden {
    position: fixed !important; left: -9999px !important; top: -9999px !important;
    width: 1px !important; height: 1px !important; opacity: 0 !important;
    pointer-events: none !important; overflow: hidden !important;
}

/* Status Pill + Progress Bar */
.bg-status-row {
    display: flex; align-items: center; justify-content: space-between;
    gap: 8px; flex-wrap: wrap; margin-bottom: 6px;
}
.bg-pill {
    display: inline-flex; align-items: center; gap: 6px;
    padding: 4px 12px; border-radius: 999px; font-size: 13px; font-weight: 600;
    border: 1px solid transparent; line-height: 1.35;
}
.bg-pill-idle { background: rgba(100,116,139,0.22); color: #e2e8f0; border-color: rgba(148,163,184,0.3); }
.bg-pill-busy { background: linear-gradient(90deg, #d97706, #ea580c); color: #fff; border-color: #fdba74; animation: vbrPulse 0.9s infinite alternate; }
.bg-pill-stage1 { background: linear-gradient(90deg, #0284c7, #2563eb); color: #fff; border-color: #93c5fd; }
.bg-pill-done { background: linear-gradient(90deg, #059669, #16a34a); color: #fff; border-color: #86efac; }
.bg-pill-warn { background: linear-gradient(90deg, #b45309, #d97706); color: #fff; border-color: #fcd34d; }
.bg-pill-err { background: linear-gradient(90deg, #dc2626, #991b1b); color: #fff; border-color: #fca5a5; }
@keyframes vbrPulse { from { opacity: 0.88; } to { opacity: 1.0; } }

.bg-prog-wrap { margin: 2px 0 6px 0; }
.bg-prog-head { display: flex; justify-content: space-between; font-size: 12px; color: #cbd5e1; margin-bottom: 3px; font-variant-numeric: tabular-nums; }
.bg-prog-track { width: 100%; height: 8px; border-radius: 999px; background: rgba(148,163,184,0.22); overflow: hidden; }
.bg-prog-fill { height: 100%; border-radius: 999px; transition: width 0.2s ease, background 0.2s ease; }
.bg-prog-fill.is-busy { background: linear-gradient(90deg, #f59e0b, #ea580c); }
.bg-prog-fill.is-stage1 { background: linear-gradient(90deg, #0ea5e9, #2563eb); }
.bg-prog-fill.is-done { background: linear-gradient(90deg, #10b981, #16a34a); }
.bg-prog-fill.is-warn { background: linear-gradient(90deg, #d97706, #f59e0b); }
.bg-prog-fill.is-error { background: linear-gradient(90deg, #ef4444, #b91c1c); }
.bg-prog-detail { margin-top: 3px; font-size: 11px; color: #94a3b8; font-variant-numeric: tabular-nums; }

.bg-pin-btn {
    background: rgba(30,41,59,0.9); color: #e2e8f0;
    border: 1px solid rgba(148,163,184,0.45); border-radius: 999px;
    padding: 4px 10px; font-size: 12px; font-weight: 600; cursor: pointer;
    min-height: 28px !important; white-space: nowrap;
}
.bg-pin-btn.active { background: #2563eb; border-color: #93c5fd; color: #fff; }
@media (min-width: 901px) { #vbr-pin-toggle { display: none !important; } }

/* Desktop: left controls + right sticky BIG preview */
#vbr-main-row { align-items: flex-start !important; gap: 16px !important; }
#vbr-right-col { position: sticky; top: 10px; align-self: flex-start; z-index: 20; }
#vbr-preview-sticky {
    background: var(--background-fill-primary, #111827);
    border: 1px solid var(--border-color-primary, rgba(148,163,184,0.28));
    border-radius: 12px; padding: 8px 10px;
}
#vbr-main-preview { height: min(56vh, 520px) !important; min-height: 260px; border-radius: 10px; }
#vbr-main-preview img { object-fit: contain !important; max-height: min(52vh, 480px) !important; }

/* Mobile: top-pinned preview when pin is ON */
@media (max-width: 900px) {
    #vbr-main-row { flex-direction: column !important; gap: 10px !important; }
    #vbr-right-col { display: contents !important; }
    #vbr-preview-sticky { order: 1 !important; width: 100% !important; padding: 6px 8px !important; box-sizing: border-box !important; }
    #vbr-preview-sticky.vbr-mobile-pinned {
        position: fixed !important; top: 0 !important; left: 0 !important; right: 0 !important;
        z-index: 9990 !important; border-radius: 0 0 12px 12px !important;
        box-shadow: 0 8px 24px rgba(0,0,0,0.52) !important; margin: 0 !important; transform: translateZ(0);
    }
    #vbr-main-preview { height: 26vh !important; height: 26svh !important; min-height: 150px !important; max-height: 220px !important; }
    #vbr-main-preview img { max-height: 24vh !important; max-height: 24svh !important; }
    #vbr-left-col { order: 2 !important; width: 100% !important; }
}

/* Disable click-to-jump on ALL slider tracks: only dragging the circular thumb changes the value. */
input[type="range"] {
    pointer-events: none !important;
    touch-action: pan-y;
}
input[type="range"]::-webkit-slider-thumb {
    pointer-events: auto !important;
    touch-action: none;
    cursor: grab;
}
input[type="range"]::-webkit-slider-thumb:active { cursor: grabbing; }
input[type="range"]::-moz-range-thumb {
    pointer-events: auto !important;
    touch-action: none;
    cursor: grab;
}
input[type="range"]::-moz-range-thumb:active { cursor: grabbing; }

/* HTML5 Pan / Zoom / Point / Brush Canvas */
#vbr-pz-wrap {
    width: 100%; border: 1px solid rgba(148,163,184,0.35); border-radius: 12px;
    background: #141821; overflow: hidden; user-select: none; -webkit-user-select: none;
}
#vbr-pz-toolbar {
    display: flex; flex-wrap: wrap; align-items: center; gap: 6px;
    padding: 8px 10px; background: #1e2433;
    border-bottom: 1px solid rgba(148,163,184,0.22); font-size: 13px; color: #f1f5f9 !important;
}
#vbr-pz-toolbar span { color: #e2e8f0 !important; }
.vbr-pz-btn {
    background: #2d3748; color: #f3f4f6 !important; border: 1px solid rgba(255,255,255,0.16);
    border-radius: 8px; padding: 6px 10px; font-size: 13px; cursor: pointer;
    line-height: 1.2; min-height: 36px !important; transition: background 0.12s;
}
.vbr-pz-btn:hover { background: #3b475c; }
.vbr-pz-btn.active { background: #2563eb; border-color: #60a5fa; color: #fff !important; font-weight: 600; }
.vbr-pz-sep { width: 1px; height: 20px; background: rgba(148,163,184,0.3); margin: 0 2px; }
#vbr-pz-zoom-label { min-width: 44px; text-align: center; font-variant-numeric: tabular-nums; font-weight: 600; color: #f1f5f9 !important; }
.vbr-pz-swatch {
    width: 22px; height: 22px; min-height: 22px !important; border-radius: 50%;
    border: 2px solid rgba(255,255,255,0.35); cursor: pointer; padding: 0;
}
.vbr-pz-swatch.active { border-color: #fff; box-shadow: 0 0 0 2px #3b82f6; transform: scale(1.12); }
#vbr-action-bar {
    display: flex; gap: 8px; padding: 8px 10px; background: #192030;
    border-bottom: 1px solid rgba(148,163,184,0.22);
}
.vbr-act-btn {
    flex: 1; background: #2d3748; color: #f1f5f9 !important; border: 2px solid rgba(255,255,255,0.16);
    border-radius: 10px; padding: 8px 10px; font-size: 14px; font-weight: 600;
    cursor: pointer; min-height: 42px !important; transition: background 0.12s, border-color 0.12s;
}
#vbr-act-add.active { background: #16a34a; border-color: #86efac; color: #ffffff !important; }
#vbr-act-sub.active { background: #dc2626; border-color: #fca5a5; color: #ffffff !important; }
#vbr-brush-bar {
    display: none; align-items: center; gap: 8px; padding: 6px 10px;
    background: #192030; border-bottom: 1px solid rgba(148,163,184,0.18);
    font-size: 13px; color: #f1f5f9 !important;
}
#vbr-brush-bar span { color: #f1f5f9 !important; }
#vbr-brush-bar.visible { display: flex; }
#vbr-brush-size { flex: 1; max-width: 220px; }
#vbr-pz-stage {
    position: relative; width: 100%; height: 390px; background: #0f131a;
    overflow: hidden; touch-action: pan-y;
}
@media (max-width: 900px) { #vbr-pz-stage { height: 340px; } }
#vbr-panzoom-canvas { display: block; width: 100%; height: 100%; touch-action: pan-y; }
#vbr-pz-hint {
    padding: 5px 10px; font-size: 12px; color: #cbd5e1 !important; background: #171c28;
    border-top: 1px solid rgba(148,163,184,0.16);
}
#vbr-pz-empty {
    position: absolute; inset: 0; display: flex; align-items: center; justify-content: center;
    color: #94a3b8; font-size: 14px; pointer-events: none; text-align: center; padding: 16px;
}
"""


CANVAS_HTML = """
<div id="vbr-pz-wrap">
  <div id="vbr-pz-toolbar">
    <button type="button" class="vbr-pz-btn" id="vbr-btn-hand" title="拖曳自由移動畫面">✋ 移動</button>
    <button type="button" class="vbr-pz-btn active" id="vbr-btn-point" title="點擊加回或排除物件">🎯 點選</button>
    <button type="button" class="vbr-pz-btn" id="vbr-btn-brush" title="筆刷直接塗抹加回或排除">🖌️ 筆刷</button>
    <span class="vbr-pz-sep"></span>
    <button type="button" class="vbr-pz-btn" id="vbr-btn-zoomout" title="縮小">－</button>
    <span id="vbr-pz-zoom-label">100%</span>
    <button type="button" class="vbr-pz-btn" id="vbr-btn-zoomin" title="放大">＋</button>
    <button type="button" class="vbr-pz-btn" id="vbr-btn-fit" title="完整顯示整張畫面">⤢ 復位</button>
    <span class="vbr-pz-sep"></span>
    <span style="font-size:12px;color:#cbd5e1;">遮罩：</span>
    <button type="button" class="vbr-pz-swatch active" data-hex="#962D7D" title="淡紫（預設）" style="background:#962D7D;"></button>
    <button type="button" class="vbr-pz-swatch" data-hex="#00DC50" title="螢光綠" style="background:#00DC50;"></button>
    <button type="button" class="vbr-pz-swatch" data-hex="#EC283C" title="亮紅" style="background:#EC283C;"></button>
    <button type="button" class="vbr-pz-swatch" data-hex="#1E82FF" title="亮藍" style="background:#1E82FF;"></button>
    <button type="button" class="vbr-pz-swatch" data-hex="#000000" title="深黑" style="background:#000000;"></button>
    <button type="button" class="vbr-pz-swatch" data-hex="#FFFFFF" title="純白" style="background:#FFFFFF;"></button>
  </div>
  <div id="vbr-action-bar">
    <button type="button" class="vbr-act-btn active" id="vbr-act-add" aria-pressed="true">➕ 加入（保留／救回）</button>
    <button type="button" class="vbr-act-btn" id="vbr-act-sub" aria-pressed="false">➖ 排除（去除背景）</button>
  </div>
  <div id="vbr-brush-bar">
    <span>筆刷粗細</span>
    <input type="range" id="vbr-brush-size" min="4" max="90" value="24" step="2" />
    <span id="vbr-brush-size-label" style="min-width:40px;font-variant-numeric:tabular-nums;">24px</span>
  </div>
  <div id="vbr-pz-stage">
    <canvas id="vbr-panzoom-canvas"></canvas>
    <div id="vbr-pz-empty">請先在上方「① 載入影片」按「⚡ 載入並自動偵測主體」</div>
  </div>
  <div id="vbr-pz-hint">只有「✋ 移動」可拖曳圖片 ｜ 雙指皆落在圖片上才可縮放 ｜ 滑動空白區可正常捲動網頁 ｜ 綠＝保留、紅＝排除</div>
</div>
"""


CANVAS_JS = r"""
() => {
  if (window.__vbrPzBooted) return;
  window.__vbrPzBooted = true;

  const MASK_ALPHA = 0.55;
  const MIN_ZOOM_REL = 0.25;
  const MAX_ZOOM_REL = 8.0;

  const st = {
    canvas: null, ctx: null, stage: null, emptyEl: null, zoomLabel: null,
    rgbImg: null, maskImg: null,
    offCanvas: document.createElement('canvas'),
    offCtx: null,
    strokeCanvas: document.createElement('canvas'),
    strokeCtx: null,
    origW: 0, origH: 0, dispW: 0, dispH: 0, frameIdx: 0, points: [],
    maskHex: '#962D7D',
    tool: 'point', // 'hand' | 'point' | 'brush'
    action: 'add', // 'add' | 'sub'
    brushSize: 24,
    zoom: 1, fitZoom: 1, panX: 0, panY: 0,
    hasFitted: false, spaceDown: false,
    lastPayloadKey: '', seq: 0,
    // Pointers
    pointers: new Map(),
    isDragging: false, isBrushing: false, isTapping: false, isPinching: false,
    dragStartX: 0, dragStartY: 0, panStartX: 0, panStartY: 0, movedDist: 0,
    lastBrushX: 0, lastBrushY: 0,
    hoverImgX: -1, hoverImgY: -1,
    pinchStartDist: 0, pinchStartZoom: 1, pinchStartMidX: 0, pinchStartMidY: 0,
    pinchStartPanX: 0, pinchStartPanY: 0,
    ro: null,
  };

  function getBridgeInput(elemId) {
    const root = document.getElementById(elemId);
    if (!root) return null;
    return root.querySelector('textarea, input') || root;
  }

  function setBridgeValue(elemId, value) {
    const el = getBridgeInput(elemId);
    if (!el) return;
    const proto = el.tagName === 'TEXTAREA' ? window.HTMLTextAreaElement.prototype : window.HTMLInputElement.prototype;
    const setter = Object.getOwnPropertyDescriptor(proto, 'value')?.set;
    if (setter) setter.call(el, value);
    else el.value = value;
    el.dispatchEvent(new Event('input', { bubbles: true }));
    el.dispatchEvent(new Event('change', { bubbles: true }));
  }

  function fireTrigger() {
    const root = document.getElementById('vbr-canvas-trigger');
    const btn = root ? (root.tagName === 'BUTTON' ? root : root.querySelector('button')) : null;
    if (btn) btn.click();
  }

  function getActiveAction() {
    return st.action === 'sub' ? 'sub' : 'add';
  }

  function hexToRgb(hex) {
    const s = String(hex || '#962D7D').replace('#', '');
    const n = parseInt(s.length === 3 ? s.split('').map(c => c + c).join('') : s, 16);
    return [(n >> 16) & 255, (n >> 8) & 255, n & 255];
  }

  function rebuildOverlayBuffer() {
    if (!st.dispW || !st.dispH) return;
    st.offCanvas.width = st.dispW;
    st.offCanvas.height = st.dispH;
    st.offCtx = st.offCanvas.getContext('2d');
    if (!st.maskImg) {
      st.offCtx.clearRect(0, 0, st.dispW, st.dispH);
      return;
    }
    const tmp = document.createElement('canvas');
    tmp.width = st.dispW; tmp.height = st.dispH;
    const tctx = tmp.getContext('2d');
    tctx.drawImage(st.maskImg, 0, 0, st.dispW, st.dispH);
    const md = tctx.getImageData(0, 0, st.dispW, st.dispH).data;
    const out = st.offCtx.createImageData(st.dispW, st.dispH);
    const od = out.data;
    const [r, g, b] = hexToRgb(st.maskHex);
    for (let i = 0; i < md.length; i += 4) {
      const m = md[i] / 255;
      // Show tint over the KEPT foreground subject (matching SAM 2 video convention)
      if (m > 0.08) {
        od[i] = r; od[i + 1] = g; od[i + 2] = b;
        od[i + 3] = Math.round(m * MASK_ALPHA * 255);
      }
    }
    st.offCtx.putImageData(out, 0, 0);
  }

  function fitCanvasView() {
    if (!st.canvas || !st.dispW || !st.dispH) return;
    const cw = st.canvas.clientWidth || 1;
    const ch = st.canvas.clientHeight || 1;
    const z = Math.min(cw / st.dispW, ch / st.dispH) * 0.96;
    st.fitZoom = Math.max(0.05, z);
    st.zoom = st.fitZoom;
    st.panX = (cw - st.dispW * st.zoom) / 2;
    st.panY = (ch - st.dispH * st.zoom) / 2;
    st.hasFitted = true;
    updateZoomLabel();
    render();
  }

  function updateZoomLabel() {
    if (!st.zoomLabel) return;
    const pct = st.fitZoom > 0 ? Math.round((st.zoom / st.fitZoom) * 100) : 100;
    st.zoomLabel.textContent = pct + '%';
  }

  function syncCanvasSize() {
    if (!st.canvas || !st.stage) return;
    const dpr = window.devicePixelRatio || 1;
    const cw = st.stage.clientWidth || 1;
    const ch = st.stage.clientHeight || 1;
    const tw = Math.round(cw * dpr), th = Math.round(ch * dpr);
    if (st.canvas.width !== tw || st.canvas.height !== th) {
      st.canvas.width = tw; st.canvas.height = th;
    }
  }

  function screenToDisp(clientX, clientY) {
    const rect = st.canvas.getBoundingClientRect();
    const sx = clientX - rect.left;
    const sy = clientY - rect.top;
    return [(sx - st.panX) / st.zoom, (sy - st.panY) / st.zoom, sx, sy];
  }

  function render() {
    if (!st.canvas) return;
    syncCanvasSize();
    const dpr = window.devicePixelRatio || 1;
    const ctx = st.canvas.getContext('2d');
    ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
    const cw = st.stage.clientWidth || 1;
    const ch = st.stage.clientHeight || 1;
    ctx.clearRect(0, 0, cw, ch);
    ctx.fillStyle = '#0f131a';
    ctx.fillRect(0, 0, cw, ch);

    if (!st.rgbImg) return;
    ctx.save();
    ctx.translate(st.panX, st.panY);
    ctx.scale(st.zoom, st.zoom);
    ctx.imageSmoothingEnabled = st.zoom < 3;
    ctx.drawImage(st.rgbImg, 0, 0, st.dispW, st.dispH);
    if (st.maskImg) ctx.drawImage(st.offCanvas, 0, 0, st.dispW, st.dispH);
    if (st.isBrushing && st.strokeCanvas.width === st.dispW) {
      ctx.globalAlpha = 0.65;
      ctx.drawImage(st.strokeCanvas, 0, 0, st.dispW, st.dispH);
      ctx.globalAlpha = 1;
    }

    // Draw click prompt markers
    const rMark = Math.max(5, Math.min(st.dispW, st.dispH) / 70);
    for (const pt of st.points || []) {
      const px = pt.x * (st.dispW / Math.max(1, st.origW));
      const py = pt.y * (st.dispH / Math.max(1, st.origH));
      ctx.beginPath(); ctx.arc(px, py, rMark + 2, 0, Math.PI * 2);
      ctx.fillStyle = '#ffffff'; ctx.fill();
      ctx.beginPath(); ctx.arc(px, py, rMark, 0, Math.PI * 2);
      ctx.fillStyle = pt.label === 1 ? '#00e676' : '#ff1744'; ctx.fill();
    }

    // Brush cursor preview
    if (st.tool === 'brush' && st.hoverImgX >= 0 && st.hoverImgY >= 0 && !st.spaceDown) {
      const act = getActiveAction();
      ctx.beginPath();
      ctx.arc(st.hoverImgX, st.hoverImgY, (st.brushSize * (st.dispW / Math.max(1, st.origW))) / 2, 0, Math.PI * 2);
      ctx.lineWidth = Math.max(1, 1.5 / st.zoom);
      ctx.strokeStyle = act === 'add' ? '#22c55e' : '#ef4444';
      ctx.stroke();
    }
    ctx.restore();
  }

  function applyZoomAt(factor, sx, sy) {
    if (!st.rgbImg) return;
    const minZ = st.fitZoom * MIN_ZOOM_REL;
    const maxZ = st.fitZoom * MAX_ZOOM_REL;
    const nz = Math.max(minZ, Math.min(maxZ, st.zoom * factor));
    const ratio = nz / st.zoom;
    st.panX = sx - (sx - st.panX) * ratio;
    st.panY = sy - (sy - st.panY) * ratio;
    st.zoom = nz;
    updateZoomLabel();
    render();
  }

  function resetStrokeCanvas() {
    if (!st.dispW || !st.dispH) return;
    st.strokeCanvas.width = st.dispW;
    st.strokeCanvas.height = st.dispH;
    st.strokeCtx = st.strokeCanvas.getContext('2d');
    st.strokeCtx.clearRect(0, 0, st.dispW, st.dispH);
  }

  function drawStrokeSegment(x0, y0, x1, y1) {
    if (!st.strokeCtx) return;
    const act = getActiveAction();
    const lw = Math.max(2, st.brushSize * (st.dispW / Math.max(1, st.origW)));
    const ctx = st.strokeCtx;
    ctx.strokeStyle = act === 'add' ? '#00ff55' : '#ff2233';
    ctx.fillStyle = ctx.strokeStyle;
    ctx.lineWidth = lw;
    ctx.lineCap = 'round';
    ctx.lineJoin = 'round';
    ctx.beginPath();
    ctx.moveTo(x0, y0);
    ctx.lineTo(x1, y1);
    ctx.stroke();
    ctx.beginPath();
    ctx.arc(x1, y1, lw / 2, 0, Math.PI * 2);
    ctx.fill();
  }

  function commitBrushStroke() {
    if (!st.strokeCtx || !st.dispW || !st.dispH) return;
    // Encode stroke canvas directly to PNG data URL
    const dataUrl = st.strokeCanvas.toDataURL('image/png');
    st.strokeCtx.clearRect(0, 0, st.dispW, st.dispH);
    st.seq += 1;
    setBridgeValue('vbr-canvas-event', JSON.stringify({
      type: 'brush',
      action: getActiveAction(),
      maskPng: dataUrl,
      frameIdx: st.frameIdx,
      seq: st.seq,
      ts: Date.now(),
    }));
    fireTrigger();
  }

  function commitPointClick(dispX, dispY) {
    if (!st.origW || !st.origH) return;
    const ox = Math.max(0, Math.min(st.origW - 1, dispX * (st.origW / st.dispW)));
    const oy = Math.max(0, Math.min(st.origH - 1, dispY * (st.origH / st.dispH)));
    st.seq += 1;
    setBridgeValue('vbr-canvas-event', JSON.stringify({
      type: 'point',
      action: getActiveAction(),
      x: ox,
      y: oy,
      frameIdx: st.frameIdx,
      seq: st.seq,
      ts: Date.now(),
    }));
    fireTrigger();
  }

  function attachCanvas() {
    const canvas = document.getElementById('vbr-panzoom-canvas');
    const stage = document.getElementById('vbr-pz-stage');
    if (!canvas || !stage || canvas.dataset.vbrHooked) return;
    canvas.dataset.vbrHooked = '1';
    st.canvas = canvas; st.stage = stage;
    st.emptyEl = document.getElementById('vbr-pz-empty');
    st.zoomLabel = document.getElementById('vbr-pz-zoom-label');

    if (typeof ResizeObserver !== 'undefined') {
      st.ro = new ResizeObserver(() => { syncCanvasSize(); render(); });
      st.ro.observe(stage);
    }

    const setTool = (t) => {
      st.tool = t;
      ['hand', 'point', 'brush'].forEach(k => {
        const b = document.getElementById('vbr-btn-' + k);
        if (b) b.classList.toggle('active', k === t);
      });
      const bb = document.getElementById('vbr-brush-bar');
      if (bb) bb.classList.toggle('visible', t === 'brush');
      canvas.style.cursor = t === 'hand' ? 'grab' : (t === 'brush' ? 'none' : 'crosshair');
      render();
    };
    document.getElementById('vbr-btn-hand')?.addEventListener('click', () => setTool('hand'));
    document.getElementById('vbr-btn-point')?.addEventListener('click', () => setTool('point'));
    document.getElementById('vbr-btn-brush')?.addEventListener('click', () => setTool('brush'));
    setTool('point');

    const bSize = document.getElementById('vbr-brush-size');
    const bLbl = document.getElementById('vbr-brush-size-label');
    bSize?.addEventListener('input', () => {
      st.brushSize = Number(bSize.value) || 24;
      if (bLbl) bLbl.textContent = st.brushSize + 'px';
      render();
    });

    document.getElementById('vbr-btn-zoomin')?.addEventListener('click', () => {
      applyZoomAt(1.3, (stage.clientWidth || 1) / 2, (stage.clientHeight || 1) / 2);
    });
    document.getElementById('vbr-btn-zoomout')?.addEventListener('click', () => {
      applyZoomAt(1 / 1.3, (stage.clientWidth || 1) / 2, (stage.clientHeight || 1) / 2);
    });
    document.getElementById('vbr-btn-fit')?.addEventListener('click', fitCanvasView);

    document.querySelectorAll('.vbr-pz-swatch').forEach(sw => {
      sw.addEventListener('click', () => {
        document.querySelectorAll('.vbr-pz-swatch').forEach(x => x.classList.remove('active'));
        sw.classList.add('active');
        st.maskHex = sw.dataset.hex || '#962D7D';
        rebuildOverlayBuffer();
        render();
      });
    });

    function isInsideImage(dx, dy) {
      return st.rgbImg && dx >= 0 && dy >= 0 && dx <= st.dispW && dy <= st.dispH;
    }

    canvas.addEventListener('wheel', (e) => {
      const [dx, dy] = screenToDisp(e.clientX, e.clientY);
      if (!isInsideImage(dx, dy)) return;
      e.preventDefault();
      const rect = canvas.getBoundingClientRect();
      applyZoomAt(e.deltaY < 0 ? 1.15 : 1 / 1.15, e.clientX - rect.left, e.clientY - rect.top);
    }, { passive: false });

    // Only block native page scrolling when touching INSIDE the image in hand/brush mode or 2-finger pinch on image
    const handleTouchGuard = (e) => {
      if (!st.rgbImg) return;
      if (e.touches.length === 2) {
        const [d0x, d0y] = screenToDisp(e.touches[0].clientX, e.touches[0].clientY);
        const [d1x, d1y] = screenToDisp(e.touches[1].clientX, e.touches[1].clientY);
        if (isInsideImage(d0x, d0y) && isInsideImage(d1x, d1y)) e.preventDefault();
        return;
      }
      if (e.touches.length === 1 && (st.tool === 'hand' || st.tool === 'brush')) {
        const [dx, dy] = screenToDisp(e.touches[0].clientX, e.touches[0].clientY);
        if (isInsideImage(dx, dy) || st.isDragging || st.isBrushing) e.preventDefault();
      }
    };
    canvas.addEventListener('touchstart', handleTouchGuard, { passive: false });
    canvas.addEventListener('touchmove', handleTouchGuard, { passive: false });

    canvas.addEventListener('pointerdown', (e) => {
      if (!st.rgbImg) return;
      const [dx, dy] = screenToDisp(e.clientX, e.clientY);
      const inside = isInsideImage(dx, dy);
      if (!inside && st.pointers.size === 0) {
        // Touch started on blank margin: do not capture or move image; allow normal webpage scrolling
        return;
      }
      st.pointers.set(e.pointerId, { x: e.clientX, y: e.clientY, inside });
      if (st.pointers.size === 2) {
        const pts = Array.from(st.pointers.values());
        // Require BOTH fingers to land inside the image bounds for pinch zoom/pan
        if (pts[0].inside && pts[1].inside) {
          st.isBrushing = false;
          st.isDragging = false;
          st.isTapping = false;
          st.isPinching = true;
          try { canvas.setPointerCapture(e.pointerId); } catch {}
          const rect = canvas.getBoundingClientRect();
          st.pinchStartDist = Math.hypot(pts[1].x - pts[0].x, pts[1].y - pts[0].y) || 1;
          st.pinchStartZoom = st.zoom;
          st.pinchStartMidX = (pts[0].x + pts[1].x) / 2 - rect.left;
          st.pinchStartMidY = (pts[0].y + pts[1].y) / 2 - rect.top;
          st.pinchStartPanX = st.panX;
          st.pinchStartPanY = st.panY;
        } else {
          st.isPinching = false;
        }
        return;
      }
      if (!inside) return;

      const isPan = st.tool === 'hand' || st.spaceDown || e.button === 1;
      st.dragStartX = e.clientX; st.dragStartY = e.clientY;
      st.panStartX = st.panX; st.panStartY = st.panY;
      st.movedDist = 0;
      if (isPan) {
        st.isDragging = true;
        try { canvas.setPointerCapture(e.pointerId); } catch {}
        canvas.style.cursor = 'grabbing';
      } else if (st.tool === 'brush') {
        st.isBrushing = true;
        try { canvas.setPointerCapture(e.pointerId); } catch {}
        resetStrokeCanvas();
        st.lastBrushX = dx; st.lastBrushY = dy;
        drawStrokeSegment(dx, dy, dx, dy);
        render();
      } else {
        // Point mode: never pan the image, only detect clean tap on pointerup
        st.isTapping = true;
      }
    });

    canvas.addEventListener('pointermove', (e) => {
      if (st.pointers.has(e.pointerId)) {
        const prev = st.pointers.get(e.pointerId);
        st.pointers.set(e.pointerId, { x: e.clientX, y: e.clientY, inside: prev.inside });
      }
      if (st.isPinching && st.pointers.size === 2 && st.rgbImg) {
        const pts = Array.from(st.pointers.values());
        const rect = canvas.getBoundingClientRect();
        const dist = Math.hypot(pts[1].x - pts[0].x, pts[1].y - pts[0].y) || 1;
        const midX = (pts[0].x + pts[1].x) / 2 - rect.left;
        const midY = (pts[0].y + pts[1].y) / 2 - rect.top;
        const minZ = st.fitZoom * MIN_ZOOM_REL;
        const maxZ = st.fitZoom * MAX_ZOOM_REL;
        const nz = Math.max(minZ, Math.min(maxZ, st.pinchStartZoom * (dist / st.pinchStartDist)));
        const ratio = nz / st.pinchStartZoom;
        st.panX = midX - (st.pinchStartMidX - st.pinchStartPanX) * ratio;
        st.panY = midY - (st.pinchStartMidY - st.pinchStartPanY) * ratio;
        st.zoom = nz;
        updateZoomLabel();
        render();
        return;
      }
      const [dx, dy] = screenToDisp(e.clientX, e.clientY);
      st.hoverImgX = dx; st.hoverImgY = dy;
      if (st.isBrushing) {
        const cx = Math.max(0, Math.min(st.dispW, dx));
        const cy = Math.max(0, Math.min(st.dispH, dy));
        drawStrokeSegment(st.lastBrushX, st.lastBrushY, cx, cy);
        st.lastBrushX = cx; st.lastBrushY = cy;
        render();
        return;
      }
      if (st.isDragging) {
        const ddx = e.clientX - st.dragStartX;
        const ddy = e.clientY - st.dragStartY;
        st.panX = st.panStartX + ddx;
        st.panY = st.panStartY + ddy;
      } else if (st.isTapping) {
        st.movedDist = Math.max(st.movedDist, Math.hypot(e.clientX - st.dragStartX, e.clientY - st.dragStartY));
      }
      render();
    });

    const endPointer = (e) => {
      st.pointers.delete(e.pointerId);
      if (st.isPinching) {
        if (st.pointers.size < 2) st.isPinching = false;
        return;
      }
      if (st.isBrushing) {
        st.isBrushing = false;
        commitBrushStroke();
        render();
        return;
      }
      if (st.isDragging) {
        st.isDragging = false;
        canvas.style.cursor = st.tool === 'hand' ? 'grab' : (st.tool === 'brush' ? 'none' : 'crosshair');
        return;
      }
      if (st.isTapping) {
        st.isTapping = false;
        if (st.tool === 'point' && !st.spaceDown && st.movedDist <= 8 && st.rgbImg) {
          const [dx, dy] = screenToDisp(e.clientX, e.clientY);
          if (isInsideImage(dx, dy)) {
            commitPointClick(dx, dy);
          }
        }
      }
    };
    canvas.addEventListener('pointerup', endPointer);
    canvas.addEventListener('pointercancel', endPointer);
    canvas.addEventListener('pointerleave', () => { st.hoverImgX = -1; st.hoverImgY = -1; render(); });

    window.addEventListener('keydown', (e) => {
      if (e.code === 'Space' && document.activeElement?.tagName !== 'INPUT' && document.activeElement?.tagName !== 'TEXTAREA') {
        st.spaceDown = true;
      }
    });
    window.addEventListener('keyup', (e) => { if (e.code === 'Space') st.spaceDown = false; });
  }

  function pollPayload() {
    attachCanvas();
    const el = getBridgeInput('vbr-canvas-data');
    if (!el) return;
    const raw = el.value || '';
    if (!raw || raw === st.lastPayloadKey) return;
    st.lastPayloadKey = raw;
    let data;
    try { data = JSON.parse(raw); } catch { return; }
    if (!data || !data.rgb) {
      st.rgbImg = null; st.maskImg = null;
      if (st.emptyEl) st.emptyEl.style.display = 'flex';
      render();
      return;
    }
    const dimChanged = data.dispW !== st.dispW || data.dispH !== st.dispH || !st.hasFitted;
    st.origW = data.origW; st.origH = data.origH;
    st.dispW = data.dispW; st.dispH = data.dispH;
    st.frameIdx = data.frameIdx || 0;
    st.points = data.points || [];

    const rgb = new Image();
    rgb.onload = () => {
      st.rgbImg = rgb;
      if (st.emptyEl) st.emptyEl.style.display = 'none';
      const finish = () => {
        rebuildOverlayBuffer();
        if (dimChanged) fitCanvasView(); else render();
      };
      if (data.mask) {
        const m = new Image();
        m.onload = () => { st.maskImg = m; finish(); };
        m.onerror = () => { st.maskImg = null; finish(); };
        m.src = data.mask;
      } else {
        st.maskImg = null;
        finish();
      }
    };
    rgb.src = data.rgb;
  }

  // Mobile Top-Fixed Preview (zero scroll toggling, zero URL-bar flicker)
  let pinEnabled = true;
  let pinBoxRo = null;
  let lastWinWidth = window.innerWidth;

  function applyMobilePinLayout() {
    const box = document.getElementById('vbr-preview-sticky');
    const padTarget = document.querySelector('.gradio-container') || document.body;
    if (!box || !padTarget) return;
    const isMobile = window.innerWidth <= 900;
    if (isMobile && pinEnabled) {
      box.classList.add('vbr-mobile-pinned');
      const h = Math.ceil(box.getBoundingClientRect().height);
      if (h > 40) padTarget.style.paddingTop = (h + 8) + 'px';
      if (!pinBoxRo && typeof ResizeObserver !== 'undefined') {
        pinBoxRo = new ResizeObserver(() => {
          if (window.innerWidth <= 900 && pinEnabled && box.classList.contains('vbr-mobile-pinned')) {
            const nh = Math.ceil(box.getBoundingClientRect().height);
            if (nh > 40) padTarget.style.paddingTop = (nh + 8) + 'px';
          }
        });
        pinBoxRo.observe(box);
      }
    } else {
      box.classList.remove('vbr-mobile-pinned');
      if (padTarget.style.paddingTop) padTarget.style.paddingTop = '';
    }
  }

  function attachPinButton() {
    const btn = document.getElementById('vbr-pin-toggle');
    if (!btn || btn.dataset.vbrPinHooked) return;
    btn.dataset.vbrPinHooked = '1';
    const sync = () => {
      btn.classList.toggle('active', pinEnabled);
      btn.textContent = pinEnabled ? '📌 已固定預覽' : '📍 固定預覽';
    };
    sync();
    btn.addEventListener('click', () => { pinEnabled = !pinEnabled; sync(); applyMobilePinLayout(); });
  }

  function attachActionButtons() {
    const addBtn = document.getElementById('vbr-act-add');
    const subBtn = document.getElementById('vbr-act-sub');
    if (!addBtn || !subBtn || addBtn.dataset.vbrActHooked) return;
    addBtn.dataset.vbrActHooked = '1';
    subBtn.dataset.vbrActHooked = '1';
    const sync = () => {
      const isAdd = st.action !== 'sub';
      addBtn.classList.toggle('active', isAdd);
      addBtn.setAttribute('aria-pressed', isAdd ? 'true' : 'false');
      subBtn.classList.toggle('active', !isAdd);
      subBtn.setAttribute('aria-pressed', !isAdd ? 'true' : 'false');
      render();
    };
    addBtn.addEventListener('click', (e) => { e.preventDefault(); e.stopPropagation(); st.action = 'add'; sync(); });
    subBtn.addEventListener('click', (e) => { e.preventDefault(); e.stopPropagation(); st.action = 'sub'; sync(); });
    sync();
  }

  window.addEventListener('resize', () => {
    if (window.innerWidth !== lastWinWidth) {
      lastWinWidth = window.innerWidth;
      applyMobilePinLayout();
    }
  }, { passive: true });

  setInterval(() => {
    pollPayload();
    attachActionButtons();
    attachPinButton();
    applyMobilePinLayout();
  }, 160);
}
"""
