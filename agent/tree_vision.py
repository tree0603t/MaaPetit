"""YOLOv8n tree detector (`resource/model/tree/tree_det.onnx`, 640x384, class 0 = tree).

Trained by `.github/workflows/train-tree-detector.yml`; preprocessing mirrors
`FishDetectorAI` (114-grey letterbox, RGB / 255). Missing model -> `ready == False`, and
callers fall back to bump-and-chop.
"""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
import threading

import cv2
import numpy as np

from coastal_ai import _infer_net, _load_onnx_net, _net_backend_name
from daily.runtime import RESOURCE
from ort_ctypes import OrtCtypesSession

TREE_MODEL_PATH = RESOURCE / "model" / "tree" / "tree_det.onnx"
_INPUT_W, _INPUT_H = 640, 384
# HUD strips that never contain trees worth walking to (top quest/menu bar, bottom hotbar).
_MIN_Y, _MAX_Y = 40, 690


@dataclass(frozen=True)
class TreeHit:
    x: int
    y: int
    w: int
    h: int
    confidence: float

    @property
    def cx(self) -> float:
        return self.x + self.w / 2.0

    @property
    def bottom(self) -> int:
        return self.y + self.h


class TreeDetectorAI:
    def __init__(self, model_path: Path = TREE_MODEL_PATH, *, prefer_ort: bool = True) -> None:
        self.model_path = Path(model_path)
        self._lock = threading.Lock()
        self._net = _load_onnx_net(self.model_path, prefer_ort=prefer_ort)

    @property
    def ready(self) -> bool:
        return self._net is not None

    @property
    def backend(self) -> str:
        return _net_backend_name(self._net)

    def close(self) -> None:
        with self._lock:
            net, self._net = self._net, None
        if isinstance(net, OrtCtypesSession):
            net.close()

    def detect(self, bgr: np.ndarray, *, conf: float = 0.40, iou_nms: float = 0.45) -> list[TreeHit]:
        if self._net is None or bgr is None or bgr.size == 0:
            return []
        h, w = bgr.shape[:2]
        scale = min(_INPUT_W / w, _INPUT_H / h)
        nw, nh = int(round(w * scale)), int(round(h * scale))
        pad_x, pad_y = (_INPUT_W - nw) // 2, (_INPUT_H - nh) // 2
        canvas = np.full((_INPUT_H, _INPUT_W, 3), 114, dtype=np.uint8)
        canvas[pad_y : pad_y + nh, pad_x : pad_x + nw] = cv2.resize(bgr, (nw, nh), interpolation=cv2.INTER_LINEAR)
        blob = cv2.dnn.blobFromImage(canvas, 1.0 / 255.0, (_INPUT_W, _INPUT_H), swapRB=True, crop=False)
        with self._lock:
            net = self._net
            if net is None:
                return []
            out = _infer_net(net, blob)
        out = np.asarray(out)
        if out.ndim == 3:
            out = out[0]
        if out.shape[0] < out.shape[1]:
            out = out.T
        if out.shape[1] < 5:
            return []
        scores = out[:, 4:].max(axis=1)
        keep = scores >= conf
        if not np.any(keep):
            return []
        boxes_xywh, scores = out[keep, :4], scores[keep]
        boxes = []
        for cx, cy, bw, bh in boxes_xywh:
            cx, cy = (cx - pad_x) / scale, (cy - pad_y) / scale
            bw, bh = bw / scale, bh / scale
            boxes.append([float(cx - bw / 2), float(cy - bh / 2), float(bw), float(bh)])
        idxs = cv2.dnn.NMSBoxes(boxes, scores.tolist(), conf, iou_nms)
        hits: list[TreeHit] = []
        for i in np.asarray(idxs).reshape(-1):
            x, y, bw, bh = boxes[int(i)]
            x0, y0 = max(0.0, x), max(0.0, y)
            x1, y1 = min(float(w), x + bw), min(float(h), y + bh)
            if x1 - x0 < 8 or y1 - y0 < 8 or y1 < _MIN_Y or y0 > _MAX_Y:
                continue
            hits.append(TreeHit(int(x0), int(y0), int(x1 - x0), int(y1 - y0), round(float(scores[int(i)]), 4)))
        return hits


def pick_nearest_tree(hits: list[TreeHit], frame_w: int = 1280, frame_h: int = 720) -> TreeHit | None:
    """Closest-looking tree: tallest box (nearer = bigger), mildly preferring the screen centre."""
    if not hits:
        return None

    def score(t: TreeHit) -> float:
        size = t.h / frame_h
        off_centre = abs(t.cx - frame_w / 2) / (frame_w / 2)
        return size - 0.25 * off_centre + 0.1 * t.confidence

    return max(hits, key=score)
