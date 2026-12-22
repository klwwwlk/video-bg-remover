"""SAM 2 video segmentation / tracking wrapper.

Keeps a record of every prompt (box, points, brush masks) so that the predictor
state can always be rebuilt (replayed) if SAM 2 refuses an operation, e.g. adding
a new object after tracking with an older sam2 version.
"""
from __future__ import annotations

import contextlib

import numpy as np
import torch

SAM2_MODELS = {
    "large（最精準）": "facebook/sam2.1-hiera-large",
    "base_plus（平衡）": "facebook/sam2.1-hiera-base-plus",
    "small（較快）": "facebook/sam2.1-hiera-small",
    "tiny（最快）": "facebook/sam2.1-hiera-tiny",
}
DEFAULT_MODEL = "large（最精準）"

_PREDICTORS: dict = {}


def get_device() -> str:
    return "cuda" if torch.cuda.is_available() else "cpu"


def _load_predictor(model_id: str):
    if model_id not in _PREDICTORS:
        _PREDICTORS.clear()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
            if torch.cuda.get_device_capability()[0] >= 8:
                torch.backends.cuda.matmul.allow_tf32 = True
                torch.backends.cudnn.allow_tf32 = True
        from sam2.sam2_video_predictor import SAM2VideoPredictor

        _PREDICTORS[model_id] = SAM2VideoPredictor.from_pretrained(model_id, device=get_device())
    return _PREDICTORS[model_id]


Masks = dict  # obj_id -> uint8 HxW probability (0..255)


class VideoSegmenter:
    def __init__(self, model_key: str = DEFAULT_MODEL):
        self.model_id = SAM2_MODELS.get(model_key, model_key)
        self.predictor = _load_predictor(self.model_id)
        self.device = get_device()
        self.state = None
        self.prompts: dict[tuple[int, int], dict] = {}       # (frame, obj) -> {box, points, labels}
        self.mask_prompts: dict[tuple[int, int], np.ndarray] = {}  # (frame, obj) -> bool mask

    # ------------------------------------------------------------------ utils
    def _ctx(self):
        if self.device == "cuda" and torch.cuda.get_device_capability()[0] >= 8:
            return torch.autocast("cuda", dtype=torch.bfloat16)
        return contextlib.nullcontext()

    @staticmethod
    def _to_masks(obj_ids, logits) -> Masks:
        probs = torch.sigmoid(logits.float()).squeeze(1)
        probs = (probs * 255).round().to(torch.uint8).cpu().numpy()
        return {int(o): probs[i] for i, o in enumerate(obj_ids)}

    @property
    def obj_ids(self) -> list[int]:
        return sorted({o for _, o in self.prompts} | {o for _, o in self.mask_prompts})

    def has_prompts(self) -> bool:
        return bool(self.prompts or self.mask_prompts)

    # ------------------------------------------------------------------ video
    def load_video(self, frames_dir: str, n_frames: int):
        if self.state is not None:
            del self.state
            self.state = None
            if self.device == "cuda":
                torch.cuda.empty_cache()
        with torch.inference_mode(), self._ctx():
            self.state = self.predictor.init_state(
                video_path=frames_dir,
                offload_video_to_cpu=True,
                offload_state_to_cpu=n_frames > 400,
            )
        self.prompts.clear()
        self.mask_prompts.clear()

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

    def set_prompt(self, frame: int, obj: int, box=None, points=None, labels=None) -> Masks:
        """Set (replace) the box/point prompt of `obj` on `frame`."""
        p = {"box": box, "points": list(points or []), "labels": list(labels or [])}
        key = (frame, obj)
        self.mask_prompts.pop(key, None)
        if p["box"] is None and not p["points"]:
            self.prompts.pop(key, None)
            return self.rebuild_frame(frame)
        self.prompts[key] = p
        return self._run(self._apply_points, frame, obj, p)

    def set_mask(self, frame: int, obj: int, mask: np.ndarray) -> Masks:
        """Use a (brush-edited) binary mask as the exact answer for `obj` on `frame`."""
        key = (frame, obj)
        self.prompts.pop(key, None)
        self.mask_prompts[key] = mask.astype(bool)
        return self._run(self._apply_mask, frame, obj, self.mask_prompts[key])

    def remove_object(self, obj: int):
        for k in [k for k in self.prompts if k[1] == obj]:
            self.prompts.pop(k)
        for k in [k for k in self.mask_prompts if k[1] == obj]:
            self.mask_prompts.pop(k)
        with torch.inference_mode(), self._ctx():
            self._replay()

    def rebuild_frame(self, frame: int) -> Masks:
        with torch.inference_mode(), self._ctx():
            self._replay()
        return {}

    def reset(self):
        self.prompts.clear()
        self.mask_prompts.clear()
        if self.state is not None:
            self.predictor.reset_state(self.state)

    # ------------------------------------------------------------ propagation
    def propagate(self, progress_cb=None) -> dict[int, Masks]:
        """Track all objects through the whole clip (forward + backward)."""
        if not self.has_prompts():
            raise ValueError("請先選擇要保留的主體")
        start = min(f for f, _ in list(self.prompts) + list(self.mask_prompts))
        n = self.state["num_frames"]
        out: dict[int, Masks] = {}
        done = 0
        with torch.inference_mode(), self._ctx():
            for f, ids, logits in self.predictor.propagate_in_video(self.state, start_frame_idx=start):
                out[f] = self._to_masks(ids, logits)
                done += 1
                if progress_cb:
                    progress_cb(min(done, n), n)
            if start > 0:
                for f, ids, logits in self.predictor.propagate_in_video(
                        self.state, start_frame_idx=start, reverse=True):
                    out[f] = self._to_masks(ids, logits)
                    done += 1
                    if progress_cb:
                        progress_cb(min(done, n), n)
        return out
