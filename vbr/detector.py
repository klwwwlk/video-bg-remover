"""Open-vocabulary object detection (any subject: people, pets, objects ...) with
Grounding DINO, used to give SAM 2 an initial box prompt."""
from __future__ import annotations

import re

import numpy as np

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
}


def normalize_prompt(text: str) -> tuple[str, list[str]]:
    """Return (grounding-dino prompt like 'a dog. a cat.', list of untranslated CJK words)."""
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
