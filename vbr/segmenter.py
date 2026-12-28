"""SAM 2.1 video segmentation / tracking wrapper (v2.1 — B+A bidirectional tracking).

Key features:
  - Uses FP16 autocast on Turing/T4 (CC 7.x) and BF16 on Ampere+ (CC >= 8.0).
  - Defaults to base_plus for fast & accurate tracking on free Colab T4.
  - B+A multi-object unified tracking:
      * Newly clicked items ('➕ 加入') can be added as independent SAM 2 objects
        (obj=2, 3, ...) anchored at the frame they were clicked on, and unioned seamlessly.
      * Manual mask/brush corrections on an object supersede stale auto-detected
        conditioning frames for that object, then propagate BOTH forward & backward.
"""
from __future__ import annotations

import contextlib

import numpy as np
import torch

from .utils import free_gpu_memory

SAM2_MODELS = {
    "base_plus（平衡・推薦）": "facebook/sam2.1-hiera-base-plus",
    "large（最精準・較慢）": "facebook/sam2.1-hiera-large",
    "small（較快）": "facebook/sam2.1-hiera-small",
    "tiny（最快）": "facebook/sam2.1-hiera-tiny",
}
DEFAULT_MODEL = "base_plus（平衡・推薦）"

_PREDICTORS: dict = {}


def get_device() -> str:
    return "cuda" if torch.cuda.is_available() else "cpu"


def _load_predictor(model_id: str):
    if model_id not in _PREDICTORS:
        _PREDICTORS.clear()
        free_gpu_memory()
        if torch.cuda.is_available() and torch.cuda.get_device_capability()[0] >= 8:
            torch.backends.cuda.matmul.allow_tf32 = True
            torch.backends.cudnn.allow_tf32 = True
        from sam2.sam2_video_predictor import SAM2VideoPredictor

        _PREDICTORS[model_id] = SAM2VideoPredictor.from_pretrained(model_id, device=get_device())
    return _PREDICTORS[model_id]


def clear_predictor_cache():
    _PREDICTORS.clear()
    free_gpu_memory()


Masks = dict  # obj_id -> uint8 HxW probability (0..255)


class VideoSegmenter:
    def __init__(self, model_key: str = DEFAULT_MODEL):
        self.model_id = SAM2_MODELS.get(model_key, model_key)
        self.predictor = _load_predictor(self.model_id)
        self.device = get_device()
        self.state = None
        self.prompts: dict[tuple[int, int], dict] = {}             # (frame, obj) -> {box, points, labels}
        self.mask_prompts: dict[tuple[int, int], np.ndarray] = {}  # (frame, obj) -> bool mask
        self.auto_keys: set[tuple[int, int]] = set()               # conditioning keys created by auto-detect
        self.last_anchor_frame: int | None = None

    # ------------------------------------------------------------------ utils
    def _ctx(self):
        if self.device == "cuda":
            major = torch.cuda.get_device_capability()[0]
            if major >= 8:
                return torch.autocast("cuda", dtype=torch.bfloat16)
            if major >= 7:
                # Colab T4 is CC 7.5 (Turing): FP16 cuts latency ~2x and halves VRAM vs FP32.
                return torch.autocast("cuda", dtype=torch.float16)
            return contextlib.nullcontext()
        # Upstream SAM 2 hardcodes maskmem_features.to(torch.bfloat16), so match it via autocast on CPU.
        return torch.autocast("cpu", dtype=torch.bfloat16)

    @staticmethod
    def _to_masks(obj_ids, logits) -> Masks:
        probs = torch.sigmoid(logits.float()).squeeze(1)
        probs = (probs * 255).round().to(torch.uint8).cpu().numpy()
        return {int(o): probs[i] for i, o in enumerate(obj_ids)}

    @property
    def obj_ids(self) -> list[int]:
        return sorted({o for _, o in self.prompts} | {o for _, o in self.mask_prompts})

    def next_obj_id(self) -> int:
        ids = [o for o in self.obj_ids if o < 100]
        return (max(ids) + 1) if ids else 1

    def has_prompts(self) -> bool:
        return bool(self.prompts or self.mask_prompts)

    def snapshot(self) -> dict:
        """Shallow-safe copy of prompt tables for Undo."""
        return {
            "prompts": {k: {"box": v["box"], "points": list(v["points"]), "labels": list(v["labels"])}
                        for k, v in self.prompts.items()},
            "mask_prompts": {k: v.copy() for k, v in self.mask_prompts.items()},
            "auto_keys": set(self.auto_keys),
            "last_anchor_frame": self.last_anchor_frame,
        }

    def restore(self, snap: dict):
        """Restore prompt tables from a snapshot and replay predictor state."""
        self.prompts = {k: {"box": v["box"], "points": list(v["points"]), "labels": list(v["labels"])}
                        for k, v in snap["prompts"].items()}
        self.mask_prompts = {k: v.copy() for k, v in snap["mask_prompts"].items()}
        self.auto_keys = set(snap.get("auto_keys", set()))
        self.last_anchor_frame = snap.get("last_anchor_frame")
        with torch.inference_mode(), self._ctx():
            self._replay()

    # ------------------------------------------------------------------ video
    def load_video(self, frames_dir: str, n_frames: int):
        if self.state is not None:
            del self.state
            self.state = None
            free_gpu_memory()
        with torch.inference_mode(), self._ctx():
            self.state = self.predictor.init_state(
                video_path=frames_dir,
                offload_video_to_cpu=True,
                offload_state_to_cpu=n_frames > 250,
            )
        self.prompts.clear()
        self.mask_prompts.clear()
        self.auto_keys.clear()
        self.last_anchor_frame = None

    def unload(self):
        self.state = None
        self.prompts.clear()
        self.mask_prompts.clear()
        self.auto_keys.clear()
        self.last_anchor_frame = None
        self.predictor = None
        clear_predictor_cache()

    # ---------------------------------------------------------------- prompts
    def _apply_points(self, frame: int, obj: int, p: dict) -> Masks:
        pts = np.array(p["points"], dtype=np.float32) if p.get("points") else None
        lbl = np.array(p["labels"], dtype=np.int32) if p.get("points") else None
        box = np.array(p["box"], dtype=np.float32) if p.get("box") is not None else None
        _, ids, logits = self.predictor.add_new_points_or_box(
            self.state, frame_idx=frame, obj_id=obj, points=pts, labels=lbl, box=box, clear_old_points=True)
        return self._to_masks(ids, logits)

    def _apply_mask(self, frame: int, obj: int, mask: np.ndarray) -> Masks:
        _, ids, logits = self.predictor.add_new_mask(self.state, frame_idx=frame, obj_id=obj, mask=mask)
        return self._to_masks(ids, logits)

    def _replay(self):
        self.predictor.reset_state(self.state)
        for (f, o), p in list(self.prompts.items()):
            self._apply_points(f, o, p)
        for (f, o), m in list(self.mask_prompts.items()):
            self._apply_mask(f, o, m)

    def _run(self, fn, *args) -> Masks:
        with torch.inference_mode(), self._ctx():
            try:
                return fn(*args)
            except (RuntimeError, AssertionError):
                # e.g. "Cannot add new object id after tracking starts" on older sam2
                self._replay()
                return fn(*args)

    def drop_auto_for_obj(self, obj: int, keep_frame: int | None = None):
        """Remove stale auto-detected conditioning frames for `obj` when manually corrected."""
        changed = False
        for k in list(self.auto_keys):
            if k[1] == obj and (keep_frame is None or k[0] != keep_frame):
                self.auto_keys.discard(k)
                self.prompts.pop(k, None)
                self.mask_prompts.pop(k, None)
                changed = True
        if changed:
            with torch.inference_mode(), self._ctx():
                self._replay()

    def set_prompt(self, frame: int, obj: int, box=None, points=None, labels=None, is_auto: bool = False) -> Masks:
        """Set (replace) the box/point prompt of `obj` on `frame`."""
        p = {"box": box, "points": list(points or []), "labels": list(labels or [])}
        key = (frame, obj)
        self.mask_prompts.pop(key, None)
        if p["box"] is None and not p["points"]:
            self.prompts.pop(key, None)
            self.auto_keys.discard(key)
            return self.rebuild_frame(frame)
        self.prompts[key] = p
        if is_auto:
            self.auto_keys.add(key)
        else:
            self.auto_keys.discard(key)
            self.last_anchor_frame = int(frame)
        return self._run(self._apply_points, frame, obj, p)

    def set_mask(self, frame: int, obj: int, mask: np.ndarray, is_auto: bool = False) -> Masks:
        """Use a binary mask as the exact answer for `obj` on `frame`."""
        key = (frame, obj)
        self.prompts.pop(key, None)
        self.mask_prompts[key] = mask.astype(bool)
        if is_auto:
            self.auto_keys.add(key)
        else:
            self.auto_keys.discard(key)
            self.last_anchor_frame = int(frame)
        return self._run(self._apply_mask, frame, obj, self.mask_prompts[key])

    def set_boxes_union(self, frame: int, boxes: list[list[float]], obj: int = 1, is_auto: bool = True) -> np.ndarray:
        """Segment each box independently and union them into a single clean mask for `obj`."""
        if not boxes:
            raise ValueError("沒有偵測到任何目標框")
        union: np.ndarray | None = None
        for idx, box in enumerate(boxes, start=100):
            res = self._run(self._apply_points, frame, idx, {"box": box, "points": [], "labels": []})
            m = res.get(idx)
            if m is not None:
                mb = m >= 128
                union = mb if union is None else (union | mb)
        # Clear temporary box objects and commit a single unified mask as `obj`
        self.predictor.reset_state(self.state)
        self.prompts.clear()
        self.mask_prompts.clear()
        self.auto_keys.clear()
        if union is None or not union.any():
            raise ValueError("無法從偵測框產生遮罩")
        res = self.set_mask(frame, obj, union, is_auto=is_auto)
        return res[obj]

    def segment_single_point(self, frame: int, x: float, y: float) -> np.ndarray:
        """Segment the object under (x, y) using SAM 2.1 without altering existing tracked objects."""
        tmp_obj = 999
        try:
            res = self._run(self._apply_points, frame, tmp_obj, {"box": None, "points": [[float(x), float(y)]], "labels": [1]})
            m = res.get(tmp_obj)
            if m is None:
                return np.zeros((self.state["video_height"], self.state["video_width"]), dtype=bool)
            return m >= 128
        finally:
            with torch.inference_mode(), self._ctx():
                try:
                    self.predictor.remove_object(self.state, obj_id=tmp_obj, strict=False, need_output=False)
                except Exception:
                    self._replay()

    def remove_object(self, obj: int):
        for k in [k for k in self.prompts if k[1] == obj]:
            self.prompts.pop(k)
            self.auto_keys.discard(k)
        for k in [k for k in self.mask_prompts if k[1] == obj]:
            self.mask_prompts.pop(k)
            self.auto_keys.discard(k)
        with torch.inference_mode(), self._ctx():
            self._replay()

    def rebuild_frame(self, frame: int) -> Masks:
        with torch.inference_mode(), self._ctx():
            self._replay()
        return {}

    def reset(self):
        self.prompts.clear()
        self.mask_prompts.clear()
        self.auto_keys.clear()
        self.last_anchor_frame = None
        if self.state is not None:
            self.predictor.reset_state(self.state)

    # ------------------------------------------------------------ propagation
    def propagate(self, progress_cb=None, anchor_frame: int | None = None) -> dict[int, Masks]:
        """Bidirectional tracking for ALL objects across the whole clip [0..N-1].

        Handles mixed anchor frames cleanly (B+A):
          - Forward pass from min(all conditioning frames) -> N-1 tracks every object forward
            from its own conditioning frame(s).
          - Reverse pass from max(all conditioning frames) -> 0 tracks any object anchored on
            later frames (e.g. an item added at frame 10!) smoothly back to frame 0,
            without overwriting frames already validly tracked forward for earlier objects.
        """
        if not self.has_prompts():
            raise ValueError("請先選擇要保留的主體")

        all_keys = list(self.prompts) + list(self.mask_prompts)
        min_per_obj: dict[int, int] = {}
        max_per_obj: dict[int, int] = {}
        for f, o in all_keys:
            min_per_obj[o] = min(min_per_obj[o], f) if o in min_per_obj else f
            max_per_obj[o] = max(max_per_obj[o], f) if o in max_per_obj else f

        min_all = min(min_per_obj.values())
        max_all = max(max_per_obj.values())
        n = self.state["num_frames"]
        out: dict[int, Masks] = {}
        done = 0
        total_steps = max(1, (n - min_all) + (max_all if max_all > 0 else 0))

        with torch.inference_mode(), self._ctx():
            # Always start from a clean replay so stale non-cond memories never leak across re-tracks
            self._replay()

            for f, ids, logits in self.predictor.propagate_in_video(self.state, start_frame_idx=min_all):
                m_dict = self._to_masks(ids, logits)
                bucket = out.setdefault(f, {})
                for o, m in m_dict.items():
                    # Only accept forward prediction for an object at/after its own earliest anchor frame
                    if o in min_per_obj and f >= min_per_obj[o]:
                        bucket[o] = m
                done += 1
                if progress_cb:
                    progress_cb(min(done, total_steps), total_steps)

            if max_all > 0:
                for f, ids, logits in self.predictor.propagate_in_video(
                        self.state, start_frame_idx=max_all, reverse=True):
                    m_dict = self._to_masks(ids, logits)
                    bucket = out.setdefault(f, {})
                    for o, m in m_dict.items():
                        # Fill frames BEFORE this object's earliest conditioning frame
                        # (or refresh backward from explicit anchor_frame for objects anchored there).
                        if o in min_per_obj and (f < min_per_obj[o] or (anchor_frame is not None and f <= anchor_frame and max_per_obj[o] == anchor_frame)):
                            bucket[o] = m
                    done += 1
                    if progress_cb:
                        progress_cb(min(done, total_steps), total_steps)

        return out
