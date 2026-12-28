"""Smart subject detection:
  - Default: universal BiRefNet General (via rembg) — detects person + held items, pets,
    products, buildings, food, or any salient foreground without picking categories.
  - Optional 'person_only': runs Grounding DINO for 'person.' first; if no person is found,
    automatically falls back to BiRefNet General.
  - Both engines release their VRAM right after detection so SAM 2.1 has the full GPU.
"""
from __future__ import annotations

import re
from typing import Any

import numpy as np

from .utils import free_gpu_memory, get_onnx_providers

BIREFNET_MODEL = "birefnet-general"
DETECTOR_ID = "IDEA-Research/grounding-dino-base"

# Common Chinese words -> English prompts (Grounding DINO only understands English).
ZH2EN = {
    "人物": "person", "人像": "person", "人": "person", "男生": "man", "女生": "woman", "男人": "man",
    "女人": "woman", "小孩": "child", "嬰兒": "baby", "臉": "face", "寵物": "dog. cat", "狗": "dog",
    "小狗": "dog", "貓": "cat", "小貓": "cat", "鳥": "bird", "魚": "fish", "兔子": "rabbit", "馬": "horse",
    "倉鼠": "hamster", "車": "car", "汽車": "car", "機車": "motorcycle", "摩托車": "motorcycle",
    "腳踏車": "bicycle", "自行車": "bicycle", "杯子": "cup", "瓶子": "bottle", "包包": "bag", "包": "bag",
    "手機": "phone", "球": "ball", "花": "flower", "食物": "food", "蛋糕": "cake", "椅子": "chair",
    "衣服": "clothes", "帽子": "hat", "鞋子": "shoe", "玩具": "toy", "筆電": "laptop", "電腦": "computer",
    "書": "book", "雨傘": "umbrella", "吉他": "guitar", "滑板": "skateboard", "飲料": "drink",
    "建築": "building", "房子": "house",
}


def normalize_prompt(text: str) -> tuple[str, list[str]]:
    """Return (grounding-dino prompt like 'dog. cat.', list of untranslated CJK words)."""
    parts = [p.strip() for p in re.split(r"[,，、;；.。/\n]+", text or "") if p.strip()]
    out, unknown = [], []
    for p in parts:
        if re.search(r"[\u4e00-\u9fff]", p):
            if p in ZH2EN:
                out.extend(s.strip() for s in ZH2EN[p].split("."))
            else:
                unknown.append(p)
        else:
            out.append(p.lower())
    out = [o for o in dict.fromkeys(out) if o]
    return (". ".join(out) + ".") if out else "", unknown


def _inspect_onnx_provider(sess: Any) -> str:
    try:
        inner = getattr(sess, "inner_session", None)
        if inner is not None and hasattr(inner, "get_providers"):
            provs = inner.get_providers()
            if provs:
                return str(provs[0])
    except Exception:
        pass
    return "unknown"


class BiRefNetDetector:
    """Universal salient foreground detector using rembg's birefnet-general."""

    def __init__(self, model_name: str = BIREFNET_MODEL):
        self.model_name = model_name
        self.session = None
        self.provider_warn: str = ""
        self.actual_provider: str = ""

    def _ensure_session(self):
        if self.session is not None:
            return self.session
        from rembg import new_session

        providers = get_onnx_providers()
        try:
            sess = new_session(self.model_name, providers=providers)
            actual = _inspect_onnx_provider(sess)
            self.actual_provider = actual
            if "CUDAExecutionProvider" in providers and "CUDA" not in actual and actual != "unknown":
                self.provider_warn = "ONNX 初始化退回 CPU（速度較慢）"
            else:
                self.provider_warn = ""
        except Exception as exc:
            if "CUDAExecutionProvider" in providers:
                self.provider_warn = f"ONNX CUDA 失敗已退回 CPU：{str(exc).splitlines()[0][:60]}"
                sess = new_session(self.model_name, providers=["CPUExecutionProvider"])
                self.actual_provider = "CPUExecutionProvider"
            else:
                raise
        self.session = sess
        return sess

    def detect_mask(self, image_rgb: np.ndarray) -> np.ndarray:
        """Return uint8 foreground probability map (0..255) matching image_rgb HxW."""
        from PIL import Image
        from rembg import remove

        sess = self._ensure_session()
        pil = Image.fromarray(image_rgb)
        out = remove(pil, session=sess, only_mask=True)
        arr = np.asarray(out.convert("L"), dtype=np.uint8)
        if arr.shape[:2] != image_rgb.shape[:2]:
            import cv2
            arr = cv2.resize(arr, (image_rgb.shape[1], image_rgb.shape[0]), interpolation=cv2.INTER_LINEAR)
        return arr

    def release(self):
        if self.session is not None:
            self.session = None
            free_gpu_memory()


class TextDetector:
    def __init__(self, model_id: str = DETECTOR_ID, device: str | None = None):
        import torch
        from transformers import AutoModelForZeroShotObjectDetection, AutoProcessor

        self.torch = torch
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.processor = AutoProcessor.from_pretrained(model_id)
        self.model = AutoModelForZeroShotObjectDetection.from_pretrained(model_id).to(self.device).eval()

    def detect(self, image_rgb: np.ndarray, prompt: str, box_threshold: float = 0.3,
               text_threshold: float = 0.25, max_dets: int = 10) -> list[dict]:
        from PIL import Image

        torch = self.torch
        h, w = image_rgb.shape[:2]
        inputs = self.processor(images=Image.fromarray(image_rgb), text=prompt, return_tensors="pt").to(self.device)
        with torch.inference_mode():
            outputs = self.model(**inputs)
        kwargs = dict(input_ids=inputs["input_ids"], text_threshold=text_threshold, target_sizes=[(h, w)])
        try:
            res = self.processor.post_process_grounded_object_detection(outputs, threshold=box_threshold, **kwargs)[0]
        except TypeError:  # older transformers
            res = self.processor.post_process_grounded_object_detection(outputs, box_threshold=box_threshold, **kwargs)[0]

        boxes = res["boxes"].float().cpu()
        scores = res["scores"].float().cpu()
        labels = res.get("text_labels", res.get("labels"))
        if len(boxes) == 0:
            return []
        try:  # suppress duplicate boxes of the same thing
            from torchvision.ops import nms
            keep = nms(boxes, scores, 0.6).tolist()
        except Exception:
            keep = list(range(len(boxes)))
        dets = []
        for i in keep[:max_dets]:
            x0, y0, x1, y1 = boxes[i].tolist()
            lab = labels[i] if labels is not None else "object"
            dets.append({
                "box": [max(0.0, x0), max(0.0, y0), min(w - 1.0, x1), min(h - 1.0, y1)],
                "score": float(scores[i]),
                "label": str(lab) or "object",
            })
        dets.sort(key=lambda d: -d["score"])
        return dets

    def to_cpu(self):
        if self.device != "cpu" and self.model is not None:
            try:
                self.model.to("cpu")
                free_gpu_memory()
            except Exception:
                pass

    def release(self):
        self.model = None
        self.processor = None
        free_gpu_memory()


def auto_detect_subject(
    image_rgb: np.ndarray,
    person_only: bool = False,
    custom_prompt: str = "",
    box_threshold: float = 0.32,
    birefnet: BiRefNetDetector | None = None,
    text_detector: TextDetector | None = None,
    release_after: bool = True,
) -> dict:
    """Unified smart auto-detection returning either:
      - {'mode': 'mask', 'mask': uint8 HxW, 'note': str, 'warn': str}
      - {'mode': 'boxes', 'boxes': list[list[float]], 'dets': list[dict], 'note': str, 'warn': str}
    """
    warn = ""
    custom_prompt = (custom_prompt or "").strip()

    # 1. Explicit custom text prompt (advanced mode)
    if custom_prompt:
        prompt, unknown = normalize_prompt(custom_prompt)
        if unknown:
            warn = f"看不懂的中文詞：{'、'.join(unknown)}，建議改用英文（如 red cup）"
        if not prompt:
            raise ValueError("無法解析輸入的主體描述，請改用英文（例如 person、dog、red cup）")
        td = text_detector or TextDetector()
        try:
            dets = td.detect(image_rgb, prompt, box_threshold=box_threshold)
        finally:
            if release_after:
                td.release()
        if dets:
            return {
                "mode": "boxes",
                "boxes": [d["box"] for d in dets],
                "dets": dets,
                "note": f"已依文字「{custom_prompt}」偵測到 {len(dets)} 個目標（全部合併保留）",
                "warn": warn,
            }
        # Fall back to BiRefNet if text prompt found nothing
        warn = (warn + "；" if warn else "") + f"找不到「{custom_prompt}」，已改用 BiRefNet 偵測主體"

    # 2. Person-only priority mode (falls back to BiRefNet when no person is in the frame)
    if person_only and not custom_prompt:
        td = text_detector or TextDetector()
        try:
            dets = td.detect(image_rgb, "person.", box_threshold=box_threshold)
        finally:
            if release_after:
                td.release()
        if dets:
            return {
                "mode": "boxes",
                "boxes": [d["box"] for d in dets],
                "dets": dets,
                "note": f"已優先偵測到 {len(dets)} 位人物（若有拿東西被切掉，直接點一下加回）",
                "warn": warn,
            }
        warn = "畫面中未偵測到人物，已自動切換 BiRefNet 偵測主體"

    # 3. Default universal salient foreground via BiRefNet General
    bn = birefnet or BiRefNetDetector()
    try:
        mask = bn.detect_mask(image_rgb)
        if bn.provider_warn:
            warn = (warn + "；" if warn else "") + bn.provider_warn
    finally:
        if release_after:
            bn.release()

    coverage = float((mask >= 128).mean()) * 100.0
    if coverage < 0.2:
        warn = (warn + "；" if warn else "") + "自動偵測到的前景非常小，請用下方畫布直接點選主體"
    return {
        "mode": "mask",
        "mask": mask,
        "note": f"BiRefNet 萬用偵測完成（涵蓋畫面 {coverage:.1f}%）",
        "warn": warn,
    }
