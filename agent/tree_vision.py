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
CHOP_IMAGE_DIR = RESOURCE / "image" / "chop"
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


def pick_nearest_tree(
    hits: list[TreeHit],
    frame_w: int = 1280,
    frame_h: int = 720,
    *,
    frame: np.ndarray | None = None,
) -> TreeHit | None:
    """Closest-looking tree: tallest box (nearer = bigger), mildly preferring the screen centre.

    With `frame`, trees whose trunk already shows the yellow chop mark are skipped.
    """
    if frame is not None:
        hits = [t for t in hits if not has_chop_mark(frame, t)]
    if not hits:
        return None

    def score(t: TreeHit) -> float:
        size = t.h / frame_h
        off_centre = abs(t.cx - frame_w / 2) / (frame_w / 2)
        return size - 0.25 * off_centre + 0.1 * t.confidence

    return max(hits, key=score)


# ---------------------------------------------------------------------------
# Chop mark: a chopped tree keeps a pale yellow-green horizontal gash on its dark trunk
# until the daily refresh. Calibrated on captured 1280x720 frames (night lighting):
# gash HSV ~ (40-62, 30-85, 55-170), dark trunk (V < 75) directly above and below.
# ---------------------------------------------------------------------------
# HUD regions that never contain a trunk worth judging (quest panel, top icons, item feed,
# bottom-left keycaps, bottom-right tool / food widgets).
_HUD_RECTS = ((0, 0, 360, 235), (820, 0, 460, 95), (0, 360, 300, 190), (0, 640, 240, 80), (1000, 520, 280, 200))


def chop_mark_blobs(frame: np.ndarray, hit: TreeHit) -> list[tuple[int, int, int, int]]:
    H, W = frame.shape[:2]
    y0, y1 = max(0, int(hit.y + 0.30 * hit.h)), min(H, int(hit.y + 0.88 * hit.h))
    x0, x1 = max(0, hit.x), min(W, hit.x + hit.w)
    if y1 - y0 < 20 or x1 - x0 < 20:
        return []
    hsv = cv2.cvtColor(frame[y0:y1, x0:x1], cv2.COLOR_BGR2HSV)
    hh, ss, vv = cv2.split(hsv)
    mask = ((hh >= 40) & (hh <= 62) & (ss >= 30) & (ss <= 85) & (vv >= 55) & (vv <= 170)).astype(np.uint8)
    for hx, hy, hw, hhh in _HUD_RECTS:
        ax0, ay0 = max(0, hx - x0), max(0, hy - y0)
        ax1, ay1 = min(x1 - x0, hx + hw - x0), min(y1 - y0, hy + hhh - y0)
        if ax1 > ax0 and ay1 > ay0:
            mask[ay0:ay1, ax0:ax1] = 0
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, np.ones((3, 7), np.uint8))
    n, _, stats, _ = cv2.connectedComponentsWithStats(mask)
    out = []
    for i in range(1, n):
        bx, by, bw, bh, area = (int(v) for v in stats[i])
        if area < 150 or area > 4000 or bw < 1.8 * bh or bw < 28 or area / float(bw * bh) < 0.40:
            continue
        above = vv[max(0, by - 10) : by, bx : bx + bw]
        below = vv[by + bh : min(vv.shape[0], by + bh + 10), bx : bx + bw]
        if above.size == 0 or below.size == 0:
            continue
        if float(np.median(above)) > 75 or float(np.median(below)) > 75:
            continue
        out.append((x0 + bx, y0 + by, bw, bh))
    return out


def has_chop_mark(frame: np.ndarray, hit: TreeHit) -> bool:
    return bool(chop_mark_blobs(frame, hit))


# ---------------------------------------------------------------------------
# Wood feed: chopping auto-collects drops and lists them on the left ("碎木", "树胶", ...).
# A swing that yields no new entry means the tree was already chopped today.
# ---------------------------------------------------------------------------
WOOD_FEED_ROI = (0, 300, 380, 240)
WOOD_FEED_WORDS = ("碎木", "树胶", "木材", "原木", "木头", "树枝", "硬木")


def wood_feed_hit(runtime, frame: np.ndarray | None = None) -> str | None:
    hit = runtime.find_text(WOOD_FEED_WORDS, roi=WOOD_FEED_ROI, frame=frame)
    return getattr(hit, "text", None) if hit is not None else None


# ---------------------------------------------------------------------------
# Equipped axe: the white axe glyph above the left-mouse keycap (bottom right). It sits at
# x~1104 when idle and shifts right (~x 1150-1220) while the stamina widget is shown.
# ---------------------------------------------------------------------------
_AXE_SEARCH = (1080, 560, 1280, 712)


def _white_glyph_mask(bgr: np.ndarray) -> np.ndarray:
    hsv = cv2.cvtColor(bgr, cv2.COLOR_BGR2HSV)
    return ((hsv[:, :, 2] >= 215) & (hsv[:, :, 1] <= 60)).astype(np.uint8) * 255


class AxeHud:
    def __init__(self) -> None:
        self._mask = _read_gray(CHOP_IMAGE_DIR / "axe_action_mask.png")
        self._wheel_icon = _read_color(CHOP_IMAGE_DIR / "wheel_axe_icon.png")

    @property
    def ready(self) -> bool:
        return self._mask is not None

    @property
    def wheel_ready(self) -> bool:
        return self._wheel_icon is not None

    def axe_score(self, frame: np.ndarray) -> float:
        if self._mask is None or frame is None:
            return 0.0
        x0, y0, x1, y1 = _AXE_SEARCH
        glyph = _white_glyph_mask(frame[y0:y1, x0:x1])
        if int(np.count_nonzero(glyph)) < 150:
            return 0.0
        return float(cv2.matchTemplate(glyph, self._mask, cv2.TM_CCOEFF_NORMED).max())

    def is_axe_equipped(self, frame: np.ndarray) -> bool:
        return self.axe_score(frame) >= 0.80

    def find_wheel_axe(self, frame: np.ndarray, roi=(330, 80, 620, 560)) -> tuple[int, int] | None:
        """Locate the axe ("镐斧") slot in the open Tab wheel.

        Grayscale matching so the slot is found both idle (cream disc) and hovered (yellow
        disc). Calibrated on the user's recording: open-wheel frames score 0.70-1.00,
        closed-wheel frames <= 0.47.
        """
        if self._wheel_icon is None or frame is None:
            return None
        rx, ry, rw, rh = roi
        crop = cv2.cvtColor(frame[ry : ry + rh, rx : rx + rw], cv2.COLOR_BGR2GRAY)
        icon = cv2.cvtColor(self._wheel_icon, cv2.COLOR_BGR2GRAY)
        best, best_xy = 0.0, None
        for scale in (0.85, 0.92, 1.0, 1.08, 1.16):
            tpl = cv2.resize(icon, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
            if tpl.shape[0] >= crop.shape[0] or tpl.shape[1] >= crop.shape[1]:
                continue
            _, val, _, loc = cv2.minMaxLoc(cv2.matchTemplate(crop, tpl, cv2.TM_CCOEFF_NORMED))
            if val > best:
                best, best_xy = float(val), (rx + loc[0] + tpl.shape[1] // 2, ry + loc[1] + tpl.shape[0] // 2)
        return best_xy if best >= 0.60 else None


def _read_gray(path: Path):
    if not path.is_file():
        return None
    img = cv2.imdecode(np.fromfile(str(path), dtype=np.uint8), cv2.IMREAD_GRAYSCALE)
    return img if img is not None and img.size else None


def _read_color(path: Path):
    if not path.is_file():
        return None
    img = cv2.imdecode(np.fromfile(str(path), dtype=np.uint8), cv2.IMREAD_COLOR)
    return img if img is not None and img.size else None


# ---------------------------------------------------------------------------
# Inventory full: stop instead of swinging into a bag that cannot take more wood.
# ---------------------------------------------------------------------------
BAG_FULL_WORDS = ("背包已满", "背包空间不足", "空间不足", "背包满了", "已达上限", "无法获得更多")
BAG_FULL_ROI = (200, 60, 880, 560)


def bag_full_hit(runtime, frame: np.ndarray | None = None) -> str | None:
    hit = runtime.find_text(BAG_FULL_WORDS, roi=BAG_FULL_ROI, frame=frame)
    return getattr(hit, "text", None) if hit is not None else None
