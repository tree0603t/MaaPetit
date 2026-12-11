"""Reusable Planet Panorama stitching, live M-map registration, and waypoint navigation.

Shared navigation engine for farm/gathering tasks (Auto-Harvest, Auto-Water, Auto-Chop)
driven by `config/planet_panorama.png` and `config/planet_map.json`.
"""
from __future__ import annotations

from dataclasses import dataclass
import heapq
import json
import math
from pathlib import Path
from typing import Any

import cv2
import numpy as np

from jump_vision import has_jump_prompt
from navigation import beacon_nav as _bn
from navigation.controller import relative_camera
from navigation.map_return import (
    YAW_PX_PER_DEG,
    _close_map_safely,
    _frame_motion_mad,
    _shortest_signed_angle_deg,
    estimate_map_player_heading_deg,
    locate_player_on_map_4way,
)


NORM_W = 1280
NORM_H = 720
CROP_X0 = 80
CROP_X1 = 1260
CROP_Y0 = 16
CROP_Y1 = 550

# Tighter vignette-free stitch canvas (excludes top bar, bottom tabs, zoom slider, and dark edge vignette).
STITCH_X0 = 160
STITCH_X1 = 1120
STITCH_Y0 = 78
STITCH_Y1 = 480

COARSE_SCALES = [0.75 + 0.05 * i for i in range(11)]  # 0.75 .. 1.25
REG_SCALES = [0.80 + 0.05 * i for i in range(9)]      # 0.80 .. 1.20
DEFAULT_IMAGE_FILE = "planet_panorama.png"
MAP_FILE_NAME = "planet_map.json"


@dataclass(frozen=True)
class TileTransform:
    """Maps cropped canvas coords `(x, y)` to destination `(x * scale + tx, y * scale + ty)`."""

    scale: float
    tx: float
    ty: float


@dataclass(frozen=True)
class PlanetZone:
    id: str
    name: str
    kind: str  # "harvest" | "water" | "chop"
    x: float
    y: float
    w: float
    h: float
    enabled: bool = True

    @property
    def center(self) -> tuple[float, float]:
        return (self.x + self.w * 0.5, self.y + self.h * 0.5)

    @property
    def entry_bottom_left(self) -> tuple[float, float]:
        return (
            self.x + min(14.0, self.w * 0.25),
            self.y + max(0.0, self.h - min(14.0, self.h * 0.25)),
        )


@dataclass(frozen=True)
class PlanetWaypoint:
    id: str
    name: str
    x: float
    y: float

    @property
    def xy(self) -> tuple[float, float]:
        return (self.x, self.y)


@dataclass(frozen=True)
class PlanetMapData:
    image_file: str
    image_size: tuple[int, int]
    zones: tuple[PlanetZone, ...]
    waypoints: tuple[PlanetWaypoint, ...]
    pano_bgr: np.ndarray


def crop_map_canvas(frame: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Normalize an M-map screenshot to 1280x720 and return `(crop_bgr, valid_mask)`."""
    if frame is None or frame.ndim != 3:
        raise ValueError("无效的地图图像帧")
    norm = (
        frame
        if (frame.shape[0] == NORM_H and frame.shape[1] == NORM_W)
        else cv2.resize(frame, (NORM_W, NORM_H), interpolation=cv2.INTER_AREA)
    )
    ch, cw = CROP_Y1 - CROP_Y0, CROP_X1 - CROP_X0
    mask = np.ones((ch, cw), dtype=bool)
    mask[: 74 - CROP_Y0, : max(0, 235 - CROP_X0)] = False
    mask[: 74 - CROP_Y0, max(0, 975 - CROP_X0) :] = False
    mask[max(0, 490 - CROP_Y0) :, : max(0, 495 - CROP_X0)] = False
    return np.ascontiguousarray(norm[CROP_Y0:CROP_Y1, CROP_X0:CROP_X1]), mask


def crop_map_stitch_canvas(frame: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Normalize an M-map screenshot to 1280x720 and crop the vignette-free center canvas."""
    if frame is None or frame.ndim != 3:
        raise ValueError("无效的地图图像帧")
    norm = (
        frame
        if (frame.shape[0] == NORM_H and frame.shape[1] == NORM_W)
        else cv2.resize(frame, (NORM_W, NORM_H), interpolation=cv2.INTER_AREA)
    )
    crop = np.ascontiguousarray(norm[STITCH_Y0:STITCH_Y1, STITCH_X0:STITCH_X1])
    ch, cw = crop.shape[:2]
    return crop, np.ones((ch, cw), dtype=bool)


def _grad_mag(gray: np.ndarray) -> np.ndarray:
    gx = cv2.Sobel(gray, cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(gray, cv2.CV_32F, 0, 1, ksize=3)
    return cv2.magnitude(gx, gy)


def _extract_subpatches(
    tile_bgr: np.ndarray,
    tile_mask: np.ndarray,
    *,
    region: str | None = None,
    pw: int = 150,
    ph: int = 100,
) -> list[tuple[int, int, np.ndarray, np.ndarray]]:
    """Extract textured 5x3 grid sub-patches, optionally constrained to an overlap side."""
    h, w = tile_bgr.shape[:2]
    pw = min(pw, max(32, w - 16))
    ph = min(ph, max(32, h - 12))
    gray = cv2.cvtColor(tile_bgr, cv2.COLOR_BGR2GRAY)

    x0, x1 = 12, max(12, w - pw - 12)
    y0, y1 = 6, max(6, h - ph - 6)
    if region == "left":
        x0, x1 = 8, max(8, int(w * 0.62) - pw)
    elif region == "right":
        x0, x1 = max(8, int(w * 0.38)), max(8, w - pw - 8)
    elif region == "top":
        y0, y1 = 6, max(6, int(h * 0.65) - ph)
    elif region == "bottom":
        y0, y1 = max(6, int(h * 0.35)), max(6, h - ph - 6)

    x1 = max(x0, min(w - pw, x1))
    y1 = max(y0, min(h - ph, y1))
    xs = [int(round(x0 + i * (x1 - x0) / 4.0)) for i in range(5)]
    ys = [int(round(y0 + j * (y1 - y0) / 2.0)) for j in range(3)]

    grad = _grad_mag(gray)
    candidates: list[tuple[float, int, int, np.ndarray, np.ndarray]] = []
    seen: set[tuple[int, int]] = set()
    for py in ys:
        for px in xs:
            if (px, py) in seen or px + pw > w or py + ph > h:
                continue
            seen.add((px, py))
            pmask = tile_mask[py : py + ph, px : px + pw]
            if float(pmask.mean()) < 0.72:
                continue
            patch_bgr = tile_bgr[py : py + ph, px : px + pw]
            p_std = float(gray[py : py + ph, px : px + pw][pmask].std())
            energy = float(grad[py : py + ph, px : px + pw][pmask].mean())
            if energy >= 5.0 and p_std >= 12.0:
                candidates.append((energy, px, py, patch_bgr, pmask))
    candidates.sort(key=lambda item: item[0], reverse=True)
    return [(px, py, patch_bgr, pmask) for _, px, py, patch_bgr, pmask in candidates]


def _patch_bgr_mae(
    base_bgr: np.ndarray, lx: int, ly: int, tpl_bgr: np.ndarray, mask_bool: np.ndarray
) -> float:
    sh, sw = tpl_bgr.shape[:2]
    roi = base_bgr[ly : ly + sh, lx : lx + sw]
    if roi.shape[:2] != (sh, sw):
        return 255.0
    diff = np.abs(roi.astype(np.float32) - tpl_bgr.astype(np.float32))
    return float(diff[mask_bool].mean())


def _match_tile_pair(
    base_bgr: np.ndarray,
    mov_bgr: np.ndarray,
    mov_mask: np.ndarray,
    *,
    scales: list[float] | None = None,
) -> tuple[float, float, float, float] | None:
    """Find `(score, scale, tx, ty)` mapping `mov_bgr` into `base_bgr` via BGR consensus."""
    patches = _extract_subpatches(mov_bgr, mov_mask)
    if not patches:
        return None

    bh, bw = base_bgr.shape[:2]
    base_half = cv2.resize(base_bgr, (max(1, bw // 2), max(1, bh // 2)), interpolation=cv2.INTER_AREA)
    hh, hw = base_half.shape[:2]
    scale_list = scales or COARSE_SCALES
    hits: list[tuple[float, float, float, float, float, float, int, int]] = []

    for scale in scale_list:
        for px, py, patch_bgr, pmask in patches:
            sw = max(16, int(round(patch_bgr.shape[1] * scale * 0.5)))
            sh = max(16, int(round(patch_bgr.shape[0] * scale * 0.5)))
            if sw >= hw - 2 or sh >= hh - 2:
                continue
            resized = cv2.resize(patch_bgr, (sw, sh), interpolation=cv2.INTER_AREA)
            rmask_b = cv2.resize(pmask.astype(np.uint8), (sw, sh), interpolation=cv2.INTER_NEAREST) > 0
            rmask = rmask_b.astype(np.uint8) * 255
            res = cv2.matchTemplate(base_half, resized, cv2.TM_CCOEFF_NORMED, mask=rmask)
            res = np.where(np.isfinite(res) & (res <= 1.01), res, 0.0)
            _, max_val, _, max_loc = cv2.minMaxLoc(res)
            if max_val < 0.60:
                continue
            lx, ly = int(max_loc[0]), int(max_loc[1])
            mae = _patch_bgr_mae(base_half, lx, ly, resized, rmask_b)
            if mae > 56.0:
                continue
            tx = lx * 2.0 - px * scale
            ty = ly * 2.0 - py * scale
            comb = float(max_val) * (1.0 - mae / 140.0)
            hits.append((comb, float(max_val), mae, scale, tx, ty, px, py))

    if not hits:
        return None

    best_cluster: list[tuple[float, float, float, float, float, float, int, int]] = []
    best_rank = (0, 0.0)
    for h in hits:
        cl = [
            x
            for x in hits
            if abs(x[3] - h[3]) <= 0.06 and abs(x[4] - h[4]) <= 32.0 and abs(x[5] - h[5]) <= 32.0
        ]
        per_patch: dict[tuple[int, int], tuple[float, float, float, float, float, float, int, int]] = {}
        for x in cl:
            key = (x[6], x[7])
            if key not in per_patch or x[0] > per_patch[key][0]:
                per_patch[key] = x
        dedup = list(per_patch.values())
        rank = (len(dedup), sum(x[0] for x in dedup))
        if rank > best_rank:
            best_rank = rank
            best_cluster = dedup

    if len(best_cluster) < 2 and not (
        len(best_cluster) == 1 and best_cluster[0][1] >= 0.78 and best_cluster[0][2] <= 52.0
    ):
        return None
    if max(x[1] for x in best_cluster) < 0.65:
        return None

    wsum = sum(x[0] for x in best_cluster)
    est_s = sum(x[3] * x[0] for x in best_cluster) / wsum
    est_tx = sum(x[4] * x[0] for x in best_cluster) / wsum
    est_ty = sum(x[5] * x[0] for x in best_cluster) / wsum

    fine_scales = [
        round(est_s + 0.01 * d, 3)
        for d in range(-4, 5)
        if 0.68 <= est_s + 0.01 * d <= 1.35
    ]
    fine_hits: list[tuple[float, float, float, float]] = []
    cluster_keys = {(x[6], x[7]) for x in best_cluster}
    for scale in fine_scales:
        for px, py, patch_bgr, pmask in patches:
            if (px, py) not in cluster_keys:
                continue
            sw = max(24, int(round(patch_bgr.shape[1] * scale)))
            sh = max(24, int(round(patch_bgr.shape[0] * scale)))
            if sw >= bw - 4 or sh >= bh - 4:
                continue
            resized = cv2.resize(
                patch_bgr,
                (sw, sh),
                interpolation=cv2.INTER_AREA if scale < 1.0 else cv2.INTER_LINEAR,
            )
            rmask_b = cv2.resize(pmask.astype(np.uint8), (sw, sh), interpolation=cv2.INTER_NEAREST) > 0
            rmask = rmask_b.astype(np.uint8) * 255
            res = cv2.matchTemplate(base_bgr, resized, cv2.TM_CCOEFF_NORMED, mask=rmask)
            res = np.where(np.isfinite(res) & (res <= 1.01), res, 0.0)
            _, max_val, _, max_loc = cv2.minMaxLoc(res)
            if max_val < 0.60:
                continue
            lx, ly = int(max_loc[0]), int(max_loc[1])
            mae = _patch_bgr_mae(base_bgr, lx, ly, resized, rmask_b)
            if mae > 56.0:
                continue
            tx = float(lx) - px * scale
            ty = float(ly) - py * scale
            if abs(tx - est_tx) <= 35.0 and abs(ty - est_ty) <= 35.0:
                comb = float(max_val) * (1.0 - mae / 140.0)
                fine_hits.append((comb, scale, tx, ty))

    if not fine_hits:
        return (float(len(best_cluster)) + (wsum / len(best_cluster)), est_s, est_tx, est_ty)

    top_comb = max(x[0] for x in fine_hits)
    top_hits = [x for x in fine_hits if x[0] >= top_comb - 0.05]
    fw = sum(x[0] for x in top_hits)
    fin_s = sum(x[1] * x[0] for x in top_hits) / fw
    fin_tx = sum(x[2] * x[0] for x in top_hits) / fw
    fin_ty = sum(x[3] * x[0] for x in top_hits) / fw
    return (float(len(best_cluster)) + float(top_comb), fin_s, fin_tx, fin_ty)


def _compose_transforms(outer: TileTransform, inner: TileTransform) -> TileTransform:
    return TileTransform(
        scale=outer.scale * inner.scale,
        tx=outer.scale * inner.tx + outer.tx,
        ty=outer.scale * inner.ty + outer.ty,
    )


def _invert_transform(tf: TileTransform) -> TileTransform:
    inv_s = 1.0 / tf.scale
    return TileTransform(scale=inv_s, tx=-tf.tx * inv_s, ty=-tf.ty * inv_s)


def _blend_tiles(
    crops: list[np.ndarray],
    masks: list[np.ndarray],
    transforms: list[TileTransform],
) -> tuple[np.ndarray, np.ndarray, list[TileTransform]]:
    """Feather-blend cropped map tiles using their resolved transforms."""
    n = len(crops)
    if n == 1:
        return crops[0].copy(), masks[0].copy(), [TileTransform(1.0, 0.0, 0.0)]

    scales = sorted(tf.scale for tf in transforms)
    median_scale = scales[len(scales) // 2]
    norm_tfs = [
        TileTransform(
            scale=tf.scale / median_scale,
            tx=tf.tx / median_scale,
            ty=tf.ty / median_scale,
        )
        for tf in transforms
    ]

    xs: list[float] = []
    ys: list[float] = []
    for crop, tf in zip(crops, norm_tfs):
        ch, cw = crop.shape[:2]
        xs.extend([tf.tx, tf.tx + cw * tf.scale])
        ys.extend([tf.ty, tf.ty + ch * tf.scale])

    pad = 24
    min_x = min(xs) - pad
    min_y = min(ys) - pad
    pano_w = int(np.ceil(max(xs) - min_x + pad))
    pano_h = int(np.ceil(max(ys) - min_y + pad))
    final_tfs = [
        TileTransform(scale=tf.scale, tx=tf.tx - min_x, ty=tf.ty - min_y)
        for tf in norm_tfs
    ]

    weight_cache: dict[tuple[int, int], np.ndarray] = {}
    accum = np.zeros((pano_h, pano_w, 3), dtype=np.float32)
    weight_sum = np.zeros((pano_h, pano_w), dtype=np.float32)

    for crop, tmask, tf in zip(crops, masks, final_tfs):
        ch, cw = crop.shape[:2]
        base_weight = weight_cache.get((ch, cw))
        if base_weight is None:
            yy, xx = np.mgrid[0:ch, 0:cw]
            dx = np.minimum(xx + 1, cw - xx).astype(np.float32) / (cw * 0.5)
            dy = np.minimum(yy + 1, ch - yy).astype(np.float32) / (ch * 0.5)
            base_weight = np.clip(np.minimum(dx, dy), 0.01, 1.0) ** 4
            weight_cache[(ch, cw)] = base_weight

        dw = max(1, int(round(cw * tf.scale)))
        dh = max(1, int(round(ch * tf.scale)))
        interp = cv2.INTER_AREA if tf.scale < 1.0 else cv2.INTER_LINEAR
        warped_img = cv2.resize(crop, (dw, dh), interpolation=interp).astype(np.float32)
        warped_w = cv2.resize(
            base_weight * tmask.astype(np.float32), (dw, dh), interpolation=cv2.INTER_LINEAR
        )

        ox, oy = int(round(tf.tx)), int(round(tf.ty))
        x0, y0 = max(0, ox), max(0, oy)
        x1, y1 = min(pano_w, ox + dw), min(pano_h, oy + dh)
        if x1 <= x0 or y1 <= y0:
            continue

        sx0, sy0 = x0 - ox, y0 - oy
        sx1, sy1 = sx0 + (x1 - x0), sy0 + (y1 - y0)
        w_slice = warped_w[sy0:sy1, sx0:sx1]
        accum[y0:y1, x0:x1] += warped_img[sy0:sy1, sx0:sx1] * w_slice[:, :, None]
        weight_sum[y0:y1, x0:x1] += w_slice

    valid_mask = weight_sum > 1e-4
    pano = np.zeros((pano_h, pano_w, 3), dtype=np.uint8)
    pano[valid_mask] = np.clip(accum[valid_mask] / weight_sum[valid_mask, None], 0, 255).astype(np.uint8)
    return pano, valid_mask, final_tfs


def _match_hp_strip(
    base_hp: np.ndarray,
    mov_hp: np.ndarray,
    expected_dir: str | None = None,
) -> tuple[float, float, float]:
    """Match a large high-pass overlap strip `(score, tx, ty)` mapping `mov` into `base`."""
    bh, bw = base_hp.shape[:2]
    if expected_dir == "east":
        px0, py0, pw, ph = 12, 14, int(bw * 0.42), bh - 28
        tx_min, tx_max, ty_min, ty_max = 5, int(bw * 0.62), -20, 20
    elif expected_dir == "west":
        pw, ph = int(bw * 0.42), bh - 28
        px0, py0 = bw - pw - 12, 14
        tx_min, tx_max, ty_min, ty_max = -int(bw * 0.62), -5, -20, 20
    elif expected_dir == "south":
        px0, py0, pw, ph = 20, 10, bw - 40, int(bh * 0.48)
        tx_min, tx_max, ty_min, ty_max = -25, 25, 5, int(bh * 0.72)
    elif expected_dir == "north":
        pw, ph = bw - 40, int(bh * 0.48)
        px0, py0 = 20, bh - ph - 10
        tx_min, tx_max, ty_min, ty_max = -25, 25, -int(bh * 0.72), -5
    else:
        px0, py0, pw, ph = int(bw * 0.2), int(bh * 0.2), int(bw * 0.6), int(bh * 0.6)
        tx_min, tx_max, ty_min, ty_max = -bw, bw, -bh, bh

    tpl = mov_hp[py0 : py0 + ph, px0 : px0 + pw]
    rx0 = max(0, px0 + tx_min)
    ry0 = max(0, py0 + ty_min)
    rx1 = min(bw, px0 + tx_max + pw)
    ry1 = min(bh, py0 + ty_max + ph)
    if rx1 - rx0 < pw or ry1 - ry0 < ph:
        rx0, ry0, rx1, ry1 = 0, 0, bw, bh
    roi = base_hp[ry0:ry1, rx0:rx1]
    res = cv2.matchTemplate(roi, tpl, cv2.TM_CCOEFF_NORMED)
    res = np.where(np.isfinite(res) & (res <= 1.01), res, 0.0)
    _, max_val, _, max_loc = cv2.minMaxLoc(res)
    lx = rx0 + int(max_loc[0])
    ly = ry0 + int(max_loc[1])
    return float(max_val), float(lx - px0) * 2.0, float(ly - py0) * 2.0


def _solve_positions_irls(
    n: int,
    edges: list[tuple[int, int, float, float, float]],
    *,
    iterations: int = 5,
) -> tuple[np.ndarray, np.ndarray]:
    """Globally align tile coordinates using Cauchy-IRLS weighted least squares."""
    pos_x = np.zeros(n, dtype=np.float64)
    pos_y = np.zeros(n, dtype=np.float64)
    if n <= 1 or not edges:
        return pos_x, pos_y

    weights = np.array([max(0.01, float(e[2]) ** 2) for e in edges], dtype=np.float64)
    for _ in range(iterations):
        mat_a = np.zeros((n, n), dtype=np.float64)
        vec_bx = np.zeros(n, dtype=np.float64)
        vec_by = np.zeros(n, dtype=np.float64)
        for (u, v, _, dx, dy), w in zip(edges, weights):
            mat_a[u, u] += w
            mat_a[v, v] += w
            mat_a[u, v] -= w
            mat_a[v, u] -= w
            vec_bx[u] -= w * dx
            vec_bx[v] += w * dx
            vec_by[u] -= w * dy
            vec_by[v] += w * dy
        mat_a[0, 0] += 1e6
        # Mild diagonal regularization in case any node becomes weakly connected after outlier down-weighting.
        mat_a += np.eye(n, dtype=np.float64) * 1e-6
        pos_x = np.linalg.solve(mat_a, vec_bx)
        pos_y = np.linalg.solve(mat_a, vec_by)
        res_err = np.array(
            [
                math.hypot((pos_x[v] - pos_x[u]) - dx, (pos_y[v] - pos_y[u]) - dy)
                for u, v, _, dx, dy in edges
            ],
            dtype=np.float64,
        )
        weights = np.array(
            [max(1e-4, (float(e[2]) ** 2) / (1.0 + (err / 12.0) ** 2)) for e, err in zip(edges, res_err)],
            dtype=np.float64,
        )
    return pos_x, pos_y


def stitch_same_scale_frames(
    frames: list[np.ndarray],
    directions: list[str | None] | None = None,
) -> tuple[np.ndarray, np.ndarray, list[TileTransform]]:
    """Fast high-pass BGR overlap-strip + 2D grid Cauchy-IRLS global stitcher."""
    if not frames:
        raise ValueError("没有可拼接的地图截图")
    loaded = [crop_map_stitch_canvas(f) for f in frames]
    crops = [item[0] for item in loaded]
    masks = [item[1] for item in loaded]
    n = len(crops)
    if n == 1:
        return crops[0].copy(), masks[0].copy(), [TileTransform(1.0, 0.0, 0.0)]

    halves = [
        cv2.resize(c, (max(1, c.shape[1] // 2), max(1, c.shape[0] // 2)), interpolation=cv2.INTER_AREA).astype(
            np.float32
        )
        for c in crops
    ]
    hp = [h - cv2.GaussianBlur(h, (0, 0), 9.0) for h in halves]

    edges: list[tuple[int, int, float, float, float]] = []
    if directions is not None and len(directions) == n:
        rows: list[list[int]] = [[0]]
        for k in range(1, n):
            d = directions[k]
            if d in {"south", "north"}:
                rows.append([k])
            else:
                rows[-1].append(k)
            val, tx, ty = _match_hp_strip(hp[k - 1], hp[k], d)
            edges.append((k - 1, k, val, tx, ty))

        for r in range(len(rows) - 1):
            r0, r1 = rows[r], rows[r + 1]
            vdir = directions[r1[0]] if directions[r1[0]] in {"south", "north"} else "south"
            for idx0, u in enumerate(r0):
                idx1 = len(r1) - 1 - round(idx0 * (len(r1) - 1) / max(1, len(r0) - 1))
                v = r1[max(0, min(len(r1) - 1, idx1))]
                if v == u + 1:
                    continue
                val, tx, ty = _match_hp_strip(hp[u], hp[v], vdir)
                edges.append((u, v, val, tx, ty))
    else:
        for i in range(n):
            for j in range(i + 1, n):
                val, tx, ty = _match_hp_strip(hp[i], hp[j], None)
                if val >= 0.25:
                    edges.append((i, j, val, tx, ty))
        if not edges:
            raise RuntimeError("同尺度地图截图重叠不足，无法自动拼接。")

    pos_x, pos_y = _solve_positions_irls(n, edges)
    tfs = [TileTransform(1.0, float(pos_x[i]), float(pos_y[i])) for i in range(n)]
    return _blend_tiles(crops, masks, tfs)


def stitch_map_frames(
    frames: list[np.ndarray],
) -> tuple[np.ndarray, np.ndarray, list[TileTransform]]:
    """Crop HUD from raw M-map frames and stitch them into a feather-blended panorama."""
    if not frames:
        raise ValueError("没有可拼接的地图截图")
    loaded = [crop_map_canvas(f) for f in frames]
    crops = [item[0] for item in loaded]
    masks = [item[1] for item in loaded]

    n = len(crops)
    if n == 1:
        return crops[0].copy(), masks[0].copy(), [TileTransform(1.0, 0.0, 0.0)]

    edges: dict[tuple[int, int], tuple[float, TileTransform]] = {}
    for i in range(n):
        for j in range(i + 1, n):
            hit_ij = _match_tile_pair(crops[i], crops[j], masks[j])
            hit_ji = _match_tile_pair(crops[j], crops[i], masks[i])
            if hit_ij is not None and (hit_ji is None or hit_ij[0] >= hit_ji[0]):
                sc, s, tx, ty = hit_ij
                tf_ji = TileTransform(scale=s, tx=tx, ty=ty)
                edges[(i, j)] = (sc, tf_ji)
                edges[(j, i)] = (sc, _invert_transform(tf_ji))
            elif hit_ji is not None:
                sc, s, tx, ty = hit_ji
                tf_ij = TileTransform(scale=s, tx=tx, ty=ty)
                edges[(j, i)] = (sc, tf_ij)
                edges[(i, j)] = (sc, _invert_transform(tf_ij))

    transforms: dict[int, TileTransform] = {0: TileTransform(1.0, 0.0, 0.0)}
    while len(transforms) < n:
        best_next: tuple[float, int, TileTransform] | None = None
        for u in list(transforms.keys()):
            for v in range(n):
                if v in transforms or (u, v) not in edges:
                    continue
                sc, rel = edges[(u, v)]
                cand_tf = _compose_transforms(transforms[u], rel)
                if best_next is None or sc > best_next[0]:
                    best_next = (sc, v, cand_tf)
        if best_next is None:
            raise RuntimeError("部分地图截图重叠不足，无法自动拼接。")
        _, v_idx, v_tf = best_next
        transforms[v_idx] = v_tf

    tf_list = [transforms[i] for i in range(n)]
    return _blend_tiles(crops, masks, tf_list)


def preannotate_farmlands(pano: np.ndarray, valid_mask: np.ndarray) -> list[dict[str, Any]]:
    """Conservatively pre-box tilled farmlands (`harvest`) and tree groves (`chop`) on an island panorama."""
    hsv = cv2.cvtColor(pano, cv2.COLOR_BGR2HSV)
    gray = cv2.cvtColor(pano, cv2.COLOR_BGR2GRAY)
    edges = cv2.Canny(gray, 55, 140)
    edges_fine = cv2.Canny(gray, 45, 110)
    h, s, v = hsv[:, :, 0], hsv[:, :, 1], hsv[:, :, 2]
    ph, pw = pano.shape[:2]

    # Isolate the main green island interior (excludes outer ocean, sandy beach, and border black).
    land = valid_mask & (h >= 26) & (h <= 50) & (s >= 140) & (v >= 90)
    land_u8 = cv2.morphologyEx(land.astype(np.uint8), cv2.MORPH_CLOSE, np.ones((45, 45), np.uint8))
    land_u8 = cv2.morphologyEx(land_u8, cv2.MORPH_OPEN, np.ones((25, 25), np.uint8))
    n_l, lbl_l, st_l, _ = cv2.connectedComponentsWithStats(land_u8)
    if n_l > 1:
        main_id = 1 + int(np.argmax(st_l[1:, cv2.CC_STAT_AREA]))
        island = lbl_l == main_id
    else:
        island = valid_mask.copy()
    island_inner = cv2.erode(island.astype(np.uint8), np.ones((5, 5), np.uint8)) > 0

    zones: list[dict[str, Any]] = []
    harvest_boxes: list[tuple[int, int, int, int]] = []

    # 1. Tilled farmlands (`harvest`)
    soil = island_inner & (h >= 12) & (h <= 23) & (s >= 195) & (v >= 145) & (v <= 218)
    soil_u8 = cv2.morphologyEx(soil.astype(np.uint8), cv2.MORPH_OPEN, np.ones((5, 5), np.uint8))
    grouped_soil = cv2.morphologyEx(
        soil_u8, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_RECT, (19, 19))
    )
    num_f, labels_f, stats_f, _ = cv2.connectedComponentsWithStats(grouped_soil)

    for idx in range(1, num_f):
        x, y, w, h_box, area = [int(val) for val in stats_f[idx]]
        if area < 1300 or min(w, h_box) < 28:
            continue
        if max(w, h_box) / max(1, min(w, h_box)) > 3.2:
            continue
        comp = labels_f[y : y + h_box, x : x + w] == idx
        if float(comp.sum()) / float(w * h_box) < 0.55:
            continue
        med_v = float(np.median(v[y : y + h_box, x : x + w][comp]))
        dark_ratio = float((v[y : y + h_box, x : x + w] < 115).mean())
        edge_ratio = float((edges[y : y + h_box, x : x + w][comp] > 0).mean())
        box_edge_ratio = float((edges_fine[y : y + h_box, x : x + w] > 0).mean())
        if med_v < 152.0 or dark_ratio > 0.14 or edge_ratio > 0.18 or box_edge_ratio > 0.19:
            continue

        px0, py0 = max(0, x - 10), max(0, y - 10)
        px1, py1 = min(pw, x + w + 10), min(ph, y + h_box + 10)
        ring_v = v[py0:py1, px0:px1]
        ring_s = s[py0:py1, px0:px1]
        ring_valid = valid_mask[py0:py1, px0:px1]
        if float(((ring_s < 150) & (ring_v > 195) & ring_valid).mean()) > 0.35:
            continue

        harvest_boxes.append((x, y, w, h_box))
        zones.append(
            {
                "id": f"harvest_{len(harvest_boxes)}",
                "name": f"预标耕地 {len(harvest_boxes)}",
                "kind": "harvest",
                "x": x,
                "y": y,
                "w": w,
                "h": h_box,
                "enabled": True,
            }
        )

    # 2. Tree groves (`chop`): flat sunlit grass has S >= 246, whereas tree canopies sit lower in S
    #    and always cast dark adjacent drop shadows.
    olive_tree = island_inner & (h >= 25) & (h <= 36) & (s >= 165) & (s <= 238) & (v >= 115) & (v <= 245)
    pine_tree = island_inner & (h >= 42) & (h <= 64) & (s >= 130) & (s <= 235) & (v >= 80) & (v <= 190)
    peach_tree = island_inner & (h >= 8) & (h <= 19) & (s >= 75) & (s <= 190) & (v >= 150) & (v <= 246)
    plaza = island_inner & (s <= 155) & (v >= 195)
    plaza_mask = (
        cv2.dilate(
            cv2.morphologyEx(plaza.astype(np.uint8), cv2.MORPH_OPEN, np.ones((7, 7), np.uint8)),
            np.ones((9, 9), np.uint8),
        )
        > 0
    )
    water = (h >= 52) & (h <= 98) & (s >= 90) & (v >= 60)
    shadow = (v < 125) & island
    shadow_near = (
        cv2.dilate(shadow.astype(np.uint8), cv2.getStructuringElement(cv2.MORPH_RECT, (15, 19))) > 0
    )

    tree_raw = (olive_tree | pine_tree | peach_tree) & shadow_near & (~plaza_mask)
    for hx, hy, hw, hh in harvest_boxes:
        tree_raw[max(0, hy - 4) : min(ph, hy + hh + 4), max(0, hx - 4) : min(pw, hx + hw + 4)] = False

    tree_u8 = cv2.morphologyEx(tree_raw.astype(np.uint8), cv2.MORPH_OPEN, np.ones((5, 5), np.uint8))
    grouped_tree = cv2.morphologyEx(
        tree_u8, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_RECT, (15, 15))
    )
    num_t, _, stats_t, _ = cv2.connectedComponentsWithStats(grouped_tree)
    chop_count = 0

    for idx in range(1, num_t):
        x, y, w, h_box, area = [int(val) for val in stats_t[idx]]
        if area < 900 or min(w, h_box) < 22:
            continue
        roi_gray = gray[y : y + h_box, x : x + w]
        if float(roi_gray.std()) < 18.0:
            continue
        canopy_px = int(
            (
                olive_tree[y : y + h_box, x : x + w]
                | pine_tree[y : y + h_box, x : x + w]
                | peach_tree[y : y + h_box, x : x + w]
            ).sum()
        )
        if canopy_px / float(max(1, w * h_box)) < 0.25:
            continue
        # Real tree canopies are strongly textured (crowns + shadows); grassy cliff terraces and ponds are not.
        if float(cv2.Laplacian(roi_gray, cv2.CV_32F).var()) < 95.0:
            continue
        if float(water[y : y + h_box, x : x + w].mean()) > 0.08:
            continue

        chop_count += 1
        zones.append(
            {
                "id": f"chop_{chop_count}",
                "name": f"预标林区 {chop_count}",
                "kind": "chop",
                "x": x,
                "y": y,
                "w": w,
                "h": h_box,
                "enabled": True,
            }
        )

    return zones


def save_planet_map_package(
    config_dir: Path,
    pano: np.ndarray,
    zones: list[dict[str, Any]],
    waypoints: list[dict[str, Any]] | None = None,
    *,
    preserve_existing: bool = True,
) -> dict[str, Any]:
    """Write `planet_panorama.png` and `planet_map.json` into `config_dir`."""
    config_dir.mkdir(parents=True, exist_ok=True)
    pano_path = config_dir / DEFAULT_IMAGE_FILE
    ok, buf = cv2.imencode(".png", pano)
    if not ok:
        raise RuntimeError("编码星球全景图失败")
    pano_path.write_bytes(buf.tobytes())

    ph, pw = pano.shape[:2]
    json_path = config_dir / MAP_FILE_NAME
    final_zones = list(zones)
    final_waypoints = list(waypoints or [])

    if preserve_existing and json_path.is_file():
        try:
            existing = json.loads(json_path.read_text(encoding="utf-8"))
            if isinstance(existing, dict):
                ex_zones = existing.get("zones")
                ex_wps = existing.get("waypoints")
                if isinstance(ex_zones, list) and (ex_zones or (isinstance(ex_wps, list) and ex_wps)):
                    final_zones = ex_zones
                    final_waypoints = ex_wps if isinstance(ex_wps, list) else []
        except Exception:
            pass

    doc = {
        "version": 1,
        "image_file": DEFAULT_IMAGE_FILE,
        "image_size": [pw, ph],
        "zones": final_zones,
        "waypoints": final_waypoints,
    }
    json_path.write_text(json.dumps(doc, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return {"panorama": str(pano_path), "planet_map": str(json_path), "zones": len(final_zones)}


def load_planet_map(config_dir: Path) -> PlanetMapData | None:
    """Load `planet_map.json` and its panorama BGR image from `config_dir`."""
    json_path = config_dir / MAP_FILE_NAME
    if not json_path.is_file():
        return None
    try:
        raw = json.loads(json_path.read_text(encoding="utf-8"))
    except Exception:
        return None
    if not isinstance(raw, dict):
        return None

    image_file = str(raw.get("image_file") or DEFAULT_IMAGE_FILE)
    img_path = config_dir / image_file
    if not img_path.is_file():
        img_path = config_dir / DEFAULT_IMAGE_FILE
    if not img_path.is_file():
        return None

    pano = cv2.imdecode(np.fromfile(str(img_path), dtype=np.uint8), cv2.IMREAD_COLOR)
    if pano is None or pano.ndim != 3:
        return None

    zones: list[PlanetZone] = []
    for idx, z in enumerate(raw.get("zones") or []):
        if not isinstance(z, dict):
            continue
        kind = str(z.get("kind") or "harvest")
        if kind not in {"harvest", "water", "chop"}:
            kind = "harvest"
        zones.append(
            PlanetZone(
                id=str(z.get("id") or f"zone_{idx + 1}"),
                name=str(z.get("name") or f"区域 {idx + 1}"),
                kind=kind,
                x=float(z.get("x", 0.0)),
                y=float(z.get("y", 0.0)),
                w=max(8.0, float(z.get("w", 32.0))),
                h=max(8.0, float(z.get("h", 32.0))),
                enabled=bool(z.get("enabled", True)),
            )
        )

    waypoints: list[PlanetWaypoint] = []
    for idx, wp in enumerate(raw.get("waypoints") or []):
        if not isinstance(wp, dict):
            continue
        waypoints.append(
            PlanetWaypoint(
                id=str(wp.get("id") or f"wp_{idx + 1}"),
                name=str(wp.get("name") or f"路点 {idx + 1}"),
                x=float(wp.get("x", 0.0)),
                y=float(wp.get("y", 0.0)),
            )
        )

    ph, pw = pano.shape[:2]
    return PlanetMapData(
        image_file=img_path.name,
        image_size=(pw, ph),
        zones=tuple(zones),
        waypoints=tuple(waypoints),
        pano_bgr=np.ascontiguousarray(pano),
    )


def _registration_patches(
    tile_bgr: np.ndarray,
    tile_mask: np.ndarray,
    *,
    pw: int = 150,
    ph: int = 100,
    max_patches: int = 12,
) -> list[tuple[int, int, np.ndarray]]:
    """Pick textured patches lying fully inside the valid mask (so matching needs no mask)."""
    h, w = tile_bgr.shape[:2]
    if w <= pw + 24 or h <= ph + 12:
        return []
    gray = cv2.cvtColor(tile_bgr, cv2.COLOR_BGR2GRAY)
    grad = _grad_mag(gray)
    scored: list[tuple[float, int, int, np.ndarray]] = []
    for py in np.linspace(6, h - ph - 6, 4).astype(int):
        for px in np.linspace(12, w - pw - 12, 6).astype(int):
            if not tile_mask[py : py + ph, px : px + pw].all():
                continue
            energy = float(grad[py : py + ph, px : px + pw].mean())
            if energy >= 5.0 and float(gray[py : py + ph, px : px + pw].std()) >= 12.0:
                scored.append((energy, int(px), int(py), tile_bgr[py : py + ph, px : px + pw]))
    scored.sort(key=lambda item: -item[0])
    return [(px, py, patch) for _, px, py, patch in scored[:max_patches]]


def _match_live_frame(
    base_bgr: np.ndarray,
    mov_bgr: np.ndarray,
    mov_mask: np.ndarray,
    *,
    scales: list[float],
    coarse_div: int = 4,
) -> tuple[float, float, float, float] | None:
    """Fast `(score, scale, tx, ty)` registration of a live M-map crop onto the panorama.

    Unmasked TM_CCOEFF_NORMED (FFT-accelerated) on a 1/4 panorama for the coarse consensus,
    then full-resolution refinement restricted to small windows around each predicted patch.
    Roughly 40x faster than `_match_tile_pair`, which stays in use for offline stitching.
    """
    patches = _registration_patches(mov_bgr, mov_mask)
    if len(patches) < 2:
        return None
    small = cv2.resize(
        base_bgr,
        (max(1, base_bgr.shape[1] // coarse_div), max(1, base_bgr.shape[0] // coarse_div)),
        interpolation=cv2.INTER_AREA,
    )

    hits: list[tuple[float, float, float, float, int, int]] = []
    for scale in scales:
        for px, py, patch in patches:
            sw = int(round(patch.shape[1] * scale / coarse_div))
            sh = int(round(patch.shape[0] * scale / coarse_div))
            if sw < 12 or sh < 12 or sw >= small.shape[1] - 2 or sh >= small.shape[0] - 2:
                continue
            tpl = cv2.resize(patch, (sw, sh), interpolation=cv2.INTER_AREA)
            _, max_val, _, max_loc = cv2.minMaxLoc(cv2.matchTemplate(small, tpl, cv2.TM_CCOEFF_NORMED))
            if max_val < 0.55:
                continue
            hits.append(
                (
                    float(max_val),
                    scale,
                    max_loc[0] * coarse_div - px * scale,
                    max_loc[1] * coarse_div - py * scale,
                    px,
                    py,
                )
            )
    if not hits:
        return None

    best: list[tuple[float, float, float, float, int, int]] = []
    best_rank = (0, 0.0)
    for ref in hits:
        per_patch: dict[tuple[int, int], tuple[float, float, float, float, int, int]] = {}
        for x in hits:
            if abs(x[1] - ref[1]) <= 0.06 and abs(x[2] - ref[2]) <= 24.0 and abs(x[3] - ref[3]) <= 24.0:
                key = (x[4], x[5])
                if key not in per_patch or x[0] > per_patch[key][0]:
                    per_patch[key] = x
        cluster = list(per_patch.values())
        rank = (len(cluster), sum(x[0] for x in cluster))
        if rank > best_rank:
            best_rank, best = rank, cluster
    # At least 3 independent patches must agree; a single strong hit is not trusted for navigation.
    if len(best) < 3:
        return None

    wsum = sum(x[0] for x in best)
    est_s = sum(x[1] * x[0] for x in best) / wsum
    est_tx = sum(x[2] * x[0] for x in best) / wsum
    est_ty = sum(x[3] * x[0] for x in best) / wsum

    margin = 2 * coarse_div + 8
    keys = {(x[4], x[5]) for x in best}
    fine: list[tuple[float, float, float, float]] = []
    for scale in [round(est_s + 0.01 * d, 3) for d in range(-3, 4)]:
        for px, py, patch in patches:
            if (px, py) not in keys:
                continue
            sw = int(round(patch.shape[1] * scale))
            sh = int(round(patch.shape[0] * scale))
            tpl = cv2.resize(patch, (sw, sh), interpolation=cv2.INTER_AREA if scale < 1.0 else cv2.INTER_LINEAR)
            cx, cy = int(est_tx + px * scale), int(est_ty + py * scale)
            x0, y0 = max(0, cx - margin), max(0, cy - margin)
            x1 = min(base_bgr.shape[1], cx + sw + margin)
            y1 = min(base_bgr.shape[0], cy + sh + margin)
            roi = base_bgr[y0:y1, x0:x1]
            if roi.shape[0] < sh or roi.shape[1] < sw:
                continue
            _, max_val, _, max_loc = cv2.minMaxLoc(cv2.matchTemplate(roi, tpl, cv2.TM_CCOEFF_NORMED))
            if max_val < 0.60:
                continue
            fine.append((float(max_val), scale, x0 + max_loc[0] - px * scale, y0 + max_loc[1] - py * scale))

    if not fine:
        return (len(best) + best_rank[1] / len(best), est_s, est_tx, est_ty)
    top = max(x[0] for x in fine)
    sel = [x for x in fine if x[0] >= top - 0.05]
    fw = sum(x[0] for x in sel)
    return (
        len(best) + top,
        sum(x[1] * x[0] for x in sel) / fw,
        sum(x[2] * x[0] for x in sel) / fw,
        sum(x[3] * x[0] for x in sel) / fw,
    )


def register_map_frame_to_panorama(map_frame: np.ndarray, pano_bgr: np.ndarray) -> TileTransform | None:
    """Register a live 1280x720 M-map frame onto `pano_bgr` (fast path, ~1-3 s)."""
    crop_bgr, crop_mask = crop_map_canvas(map_frame)
    hit = _match_live_frame(pano_bgr, crop_bgr, crop_mask, scales=REG_SCALES)
    if hit is None:
        return None
    _, scale, tx, ty = hit
    return TileTransform(scale=scale, tx=tx, ty=ty)


def locate_player_on_panorama(
    runtime: Any,
    pano_bgr: np.ndarray,
    *,
    player_name: str | None = None,
    close_on_finish: bool = True,
) -> dict[str, Any]:
    """Open M-map, detect player XY & heading, and project onto panorama coordinates."""
    loc = locate_player_on_map_4way(
        runtime,
        player_name=player_name,
        max_swipes=12,
        close_on_finish=False,
    )
    updated_name = loc.get("player_name") or player_name
    map_open = bool(loc.get("map_open", False))
    try:
        if not loc.get("found") or loc.get("xy") is None or loc.get("frame") is None:
            return {
                "found": False,
                "xy": None,
                "heading_deg": None,
                "player_name": updated_name,
                "reason": str(loc.get("reason") or "not_found"),
            }
        lx, ly = float(loc["xy"][0]), float(loc["xy"][1])
        map_frame = loc["frame"]
        heading = estimate_map_player_heading_deg(map_frame, (lx, ly))
        tf = register_map_frame_to_panorama(map_frame, pano_bgr)
        if tf is None:
            return {
                "found": False,
                "xy": None,
                "heading_deg": heading,
                "player_name": updated_name,
                "reason": "panorama_register_failed",
            }
        px = (lx - CROP_X0) * tf.scale + tf.tx
        py = (ly - CROP_Y0) * tf.scale + tf.ty
        return {
            "found": True,
            "xy": (px, py),
            "heading_deg": heading,
            "player_name": updated_name,
            "reason": "ok",
        }
    finally:
        if close_on_finish and map_open:
            _close_map_safely(runtime)


def select_waypoint_route(
    start_xy: tuple[float, float],
    target_xy: tuple[float, float],
    waypoints: list[PlanetWaypoint] | tuple[PlanetWaypoint, ...],
) -> list[tuple[float, float]]:
    """Build a short ordered point list using user waypoints when they help bypass obstacles."""
    direct = math.hypot(target_xy[0] - start_xy[0], target_xy[1] - start_xy[1])
    if not waypoints or direct <= 180.0:
        return [target_xy]

    # Nodes: 0 = start, 1..m = waypoints, m+1 = target
    pts: list[tuple[float, float]] = [start_xy] + [wp.xy for wp in waypoints] + [target_xy]
    m = len(waypoints)
    goal_idx = m + 1
    adj: list[list[tuple[int, float]]] = [[] for _ in range(len(pts))]

    # Direct hop allowed only when reasonably short or between start/goal and waypoints
    for i in range(len(pts)):
        for j in range(i + 1, len(pts)):
            d = math.hypot(pts[j][0] - pts[i][0], pts[j][1] - pts[i][1])
            # Consecutive waypoints form an authored path (bridge/stairs) with discounted cost
            is_chain = 1 <= i <= m and 1 <= j <= m and abs(j - i) == 1
            is_direct_skip = i == 0 and j == goal_idx
            weight = d * 0.62 if is_chain else (d * 1.35 if is_direct_skip else d * 1.0)
            if i == 0 or j == goal_idx or is_chain or d <= 260.0:
                adj[i].append((j, weight))
                adj[j].append((i, weight))

    dist_arr = [float("inf")] * len(pts)
    prev_arr: list[int | None] = [None] * len(pts)
    dist_arr[0] = 0.0
    pq: list[tuple[float, int]] = [(0.0, 0)]

    while pq:
        d, u = heapq.heappop(pq)
        if d > dist_arr[u]:
            continue
        if u == goal_idx:
            break
        for v, w in adj[u]:
            cand = d + w
            if cand < dist_arr[v]:
                dist_arr[v] = cand
                prev_arr[v] = u
                heapq.heappush(pq, (cand, v))

    if prev_arr[goal_idx] is None:
        return [target_xy]

    chain: list[int] = []
    cur: int | None = goal_idx
    while cur is not None and cur != 0:
        chain.append(cur)
        cur = prev_arr[cur]
    chain.reverse()
    return [pts[idx] for idx in chain]


# Learned yaw sensitivity (camera px per heading degree), shared by all navigation calls in this
# agent process. Starts at the upstream default and is refined from observed map-arrow turns.
_learned_px_per_deg: float = float(YAW_PX_PER_DEG)


def turn_camera_deg(runtime: Any, delta_deg: float, *, px_per_deg: float | None = None) -> int:
    """Turn the camera by `delta_deg` (positive = right) in <=240 px chunks, like map_return does.

    A single large relative move is clamped or dropped by the game, which left the character
    walking straight ahead. Returns the commanded pixel total.
    """
    ppd = float(px_per_deg) if px_per_deg else _learned_px_per_deg
    total = int(round(float(delta_deg) * ppd))
    remaining = total
    while remaining != 0 and not getattr(runtime, "stopped", False):
        chunk = max(-240, min(240, remaining))
        relative_camera(runtime.controller, chunk, 0)
        remaining -= chunk
        runtime.sleep(0.06)
    runtime.sleep(0.12)
    return total


def _learn_yaw(commanded_px: int, heading_before: float | None, heading_after: float | None, runtime: Any) -> None:
    """Refine `_learned_px_per_deg` from how far the map arrow actually rotated after a turn+walk."""
    global _learned_px_per_deg
    if heading_before is None or heading_after is None or abs(commanded_px) < 25 * 4:
        return
    observed = _shortest_signed_angle_deg(float(heading_after), float(heading_before))
    if abs(observed) < 10.0 or (observed > 0) != (commanded_px > 0):
        return
    measured = abs(commanded_px) / abs(observed)
    if not 2.0 <= measured <= 40.0:
        return
    old = _learned_px_per_deg
    _learned_px_per_deg = max(2.0, min(40.0, 0.5 * old + 0.5 * measured))
    if abs(_learned_px_per_deg - old) >= 0.5 and hasattr(runtime, "log"):
        runtime.log(f"转向灵敏度自动校准：{old:.1f} → {_learned_px_per_deg:.1f} 像素/度。")


def navigate_to_panorama_point(
    runtime: Any,
    adapter: Any,
    pano_bgr: np.ndarray,
    target_xy: tuple[float, float],
    *,
    player_name: str | None = None,
    arrive_radius_px: float = 28.0,
    px_per_sec: float = 48.0,
    max_rechecks: int | None = None,
    max_leg_sec: float = 4.0,
) -> tuple[bool, str | None]:
    """Closed-loop walk toward `target_xy` on the panorama using M-map re-localization.

    `max_rechecks=None` sizes the leg budget from the first measured distance, so far-away
    targets are reachable instead of silently giving up after a fixed number of short legs.
    """
    cur_name = player_name
    leg_budget = max_rechecks if max_rechecks is not None else 5
    budget_sized = max_rechecks is not None
    locate_failures = 0
    best_dist = float("inf")
    no_progress_legs = 0
    attempt = 0
    last_turn_px = 0
    last_heading: float | None = None
    prev_xy: tuple[float, float] | None = None  # where the last forward leg started
    while attempt < leg_budget:
        if getattr(runtime, "stopped", False):
            return (False, cur_name)
        loc = locate_player_on_panorama(runtime, pano_bgr, player_name=cur_name, close_on_finish=True)
        cur_name = loc.get("player_name") or cur_name
        if not loc.get("found") or loc.get("xy") is None:
            locate_failures += 1
            if locate_failures >= 2:
                return (False, cur_name)
            continue
        locate_failures = 0

        px, py = loc["xy"]
        dist = math.hypot(target_xy[0] - px, target_xy[1] - py)
        if not budget_sized:
            leg_px = max(15.0, px_per_sec) * max_leg_sec
            leg_budget = max(5, min(30, int(math.ceil(dist / leg_px)) + 4))
            budget_sized = True
        if dist <= arrive_radius_px:
            return (True, cur_name)
        # Abort when three consecutive legs fail to get meaningfully closer (blocked by terrain).
        if dist < best_dist - 12.0:
            best_dist = dist
            no_progress_legs = 0
        else:
            no_progress_legs += 1
            if no_progress_legs >= 3:
                if hasattr(runtime, "log"):
                    runtime.log(f"连续 3 段路程没有靠近目标（剩余约 {dist:.0f}px），可能被地形阻挡。")
                return (False, cur_name)
        if hasattr(runtime, "log"):
            runtime.log(f"寻路第 {attempt + 1}/{leg_budget} 段：距离目标约 {dist:.0f}px。")
        attempt += 1

        bearing_deg = math.degrees(math.atan2(target_xy[0] - px, -(target_xy[1] - py))) % 360.0
        heading = loc.get("heading_deg")
        estimated = False
        if heading is None and prev_xy is not None and math.hypot(px - prev_xy[0], py - prev_xy[1]) >= 10.0:
            # No arrow on the map: the last leg walked straight ahead, so its displacement is
            # the camera's facing direction.
            heading = math.degrees(math.atan2(px - prev_xy[0], -(py - prev_xy[1]))) % 360.0
            estimated = True
            if hasattr(runtime, "log"):
                runtime.log(f"地图上没找到朝向箭头，按上一段的实际移动方向推算朝向（约 {heading:.0f}°）。")
        if not estimated:
            _learn_yaw(last_turn_px, last_heading, heading, runtime)
        last_turn_px = 0
        last_heading = None if estimated else heading
        walk_probe = heading is None
        if heading is not None:
            delta_deg = _shortest_signed_angle_deg(bearing_deg, float(heading))
            if abs(delta_deg) >= 6.0:
                last_turn_px = turn_camera_deg(runtime, delta_deg)
        elif hasattr(runtime, "log"):
            runtime.log("地图上未识别到角色朝向箭头，先按当前视角直走一小段，用移动方向推算朝向。")
        prev_xy = (px, py)

        walk_sec = min(max_leg_sec, max(0.35, dist / max(15.0, px_per_sec)))
        if walk_probe:
            walk_sec = min(walk_sec, 1.5)
        elapsed = 0.0
        tick = 0.25
        prev_frame = runtime.capture()
        stall_ticks = 0
        adapter.key_down("forward")
        try:
            while elapsed < walk_sec and not getattr(runtime, "stopped", False):
                step = min(tick, walk_sec - elapsed)
                adapter.wait(step)
                elapsed += step
                frame = runtime.capture()
                if frame is not None and has_jump_prompt(frame):
                    runtime.press_key("jump", post_delay=0.18)
                if prev_frame is not None and frame is not None:
                    mad = _frame_motion_mad(prev_frame, frame)
                    if mad < 1.5:
                        stall_ticks += 1
                    else:
                        stall_ticks = 0
                    if stall_ticks >= 4:
                        runtime.press_key("jump", post_delay=0.16)
                        side_key = "right" if attempt % 2 == 0 else "left"
                        adapter.key_up("forward")
                        adapter.hold(side_key, 0.45)
                        adapter.key_down("forward")
                        stall_ticks = 0
                prev_frame = frame
        finally:
            adapter.key_up("forward")

    # Final arrival check
    loc = locate_player_on_panorama(runtime, pano_bgr, player_name=cur_name, close_on_finish=True)
    cur_name = loc.get("player_name") or cur_name
    if loc.get("found") and loc.get("xy") is not None:
        px, py = loc["xy"]
        if math.hypot(target_xy[0] - px, target_xy[1] - py) <= arrive_radius_px * 1.4:
            return (True, cur_name)
    return (False, cur_name)
