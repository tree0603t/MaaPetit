"""Find individual trees on the stitched planet panorama (M-map view).

Players place trees freely, so nothing here assumes spacing, rows or layout. Only rules
that hold on every planet:
1. Each tree look has a fixed map sprite (~20x20 px: lime cube, pink blossom cube, dark
   green dome); template matching keeps only clear, confident matches:
   - green / pink: TM_CCOEFF_NORMED >= 0.62
   - dark domes:   >= 0.55, hue within 8 of the template and value std >= 24 (flat
                   pond-green ground shares the colour but not the shading)
2. Points whose 61x61 neighbourhood is > 60 % water are rejected (sea / pond edges).
3. Per-user corrections in config/planet_trees_override.json ({"add": [[x, y], ...],
   "remove": [[x, y], ...]}) are applied last and survive re-detection.

The list is a map of *where* trees are, not a complete census: trees blurred by stitching
are missed on purpose (guessing them caused false hits on paths and cliffs). The chop
routine sweeps every tree it can see on screen around each listed one, so an unlisted
tree next to a listed one still gets chopped.
Results are cached in config/planet_trees.json and rebuilt when the panorama changes.
"""
from __future__ import annotations

from dataclasses import dataclass
import json
import math
from pathlib import Path

import cv2
import numpy as np

from daily.runtime import RESOURCE

TEMPLATE_DIR = RESOURCE / "image" / "planet"
TREES_FILE = "planet_trees.json"
_KINDS = ("green", "pink", "dark")
_THRESHOLDS = {"green": 0.62, "pink": 0.62, "dark": 0.55}
_MIN_SEPARATION = 10.0
OVERRIDE_FILE = "planet_trees_override.json"


@dataclass(frozen=True)
class MapTree:
    id: str
    x: float
    y: float
    kind: str

    @property
    def xy(self) -> tuple[float, float]:
        return (self.x, self.y)


def _read(path: Path):
    if not path.is_file():
        return None
    return cv2.imdecode(np.fromfile(str(path), dtype=np.uint8), cv2.IMREAD_COLOR)


def _peaks(res: np.ndarray, thr: float, min_dist: int = 9) -> list[tuple[int, int, float]]:
    out = []
    r = res.copy()
    while True:
        _, val, _, loc = cv2.minMaxLoc(r)
        if val < thr:
            break
        out.append((loc[0], loc[1], float(val)))
        x, y = loc
        r[max(0, y - min_dist) : y + min_dist + 1, max(0, x - min_dist) : x + min_dist + 1] = -1
    return out


def detect_map_trees(pano_bgr: np.ndarray) -> list[MapTree]:
    templates = {k: _read(TEMPLATE_DIR / f"map_tree_{k}.png") for k in _KINDS}
    templates = {k: t for k, t in templates.items() if t is not None}
    if not templates or pano_bgr is None:
        return []
    hsv = cv2.cvtColor(pano_bgr, cv2.COLOR_BGR2HSV)
    h, s, v = (hsv[..., i].astype(np.int16) for i in range(3))
    water = (((h >= 38) & (h <= 115) & (s < 175)) | (v < 60)).astype(np.float32)
    water_frac = cv2.blur(water, (61, 61))

    cands: list[tuple[float, float, float, str]] = []
    for kind, tpl in templates.items():
        th, tw = tpl.shape[:2]
        tpl_hue = float(cv2.cvtColor(tpl, cv2.COLOR_BGR2HSV)[..., 0].mean())
        res = cv2.matchTemplate(pano_bgr, tpl, cv2.TM_CCOEFF_NORMED)
        for x, y, score in _peaks(res, _THRESHOLDS[kind]):
            cx, cy = x + tw / 2.0, y + th / 2.0
            if water_frac[int(cy), int(cx)] >= 0.60:
                continue
            if kind == "dark":
                patch = hsv[y : y + th, x : x + tw]
                if abs(float(patch[..., 0].mean()) - tpl_hue) > 8 or float(patch[..., 2].std()) < 24:
                    continue
            cands.append((cx, cy, score, kind))

    cands.sort(key=lambda c: -c[2])
    kept: list[tuple[float, float, float, str]] = []
    for c in cands:
        if all(math.hypot(c[0] - k[0], c[1] - k[1]) > _MIN_SEPARATION for k in kept):
            kept.append(c)
    kept.sort(key=lambda c: (round(c[1] / 10), c[0]))
    return [MapTree(id=f"t{int(round(x))}_{int(round(y))}", x=round(x, 1), y=round(y, 1), kind=k) for x, y, _, k in kept]


def _apply_override(trees: list[MapTree], config_dir: Path) -> list[MapTree]:
    try:
        raw = json.loads((Path(config_dir) / OVERRIDE_FILE).read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return trees
    removes = [tuple(map(float, p[:2])) for p in raw.get("remove", []) if len(p) >= 2]
    out = [t for t in trees if all(math.hypot(t.x - rx, t.y - ry) > 12 for rx, ry in removes)]
    for p in raw.get("add", []):
        if len(p) >= 2 and all(math.hypot(t.x - p[0], t.y - p[1]) > 10 for t in out):
            x, y = float(p[0]), float(p[1])
            out.append(MapTree(id=f"t{int(round(x))}_{int(round(y))}", x=round(x, 1), y=round(y, 1), kind="manual"))
    return out


def load_or_detect_trees(config_dir: Path, pano_bgr: np.ndarray, image_file: str) -> list[MapTree]:
    """Cached tree list for the current panorama; re-detected when the panorama file changes."""
    cache = Path(config_dir) / TREES_FILE
    img_path = Path(config_dir) / image_file
    stamp = int(img_path.stat().st_mtime) if img_path.is_file() else 0
    try:
        raw = json.loads(cache.read_text(encoding="utf-8"))
        if (
            raw.get("version") == 4
            and raw.get("image_file") == image_file
            and int(raw.get("image_mtime", -1)) == stamp
        ):
            return _apply_override([MapTree(**t) for t in raw.get("trees", [])], config_dir)
    except (OSError, ValueError, TypeError):
        pass
    trees = detect_map_trees(pano_bgr)
    try:
        cache.write_text(
            json.dumps(
                {
                    "version": 4,
                    "image_file": image_file,
                    "image_mtime": stamp,
                    "trees": [t.__dict__ for t in trees],
                },
                ensure_ascii=False,
                indent=1,
            ),
            encoding="utf-8",
        )
    except OSError:
        pass
    return _apply_override(trees, config_dir)


def cluster_trees(trees: list[MapTree], link_px: float = 32.0) -> list[list[MapTree]]:
    """Group trees standing next to each other (rows / blocks) into clusters."""
    remaining = list(trees)
    clusters: list[list[MapTree]] = []
    while remaining:
        seed = remaining.pop()
        group = [seed]
        frontier = [seed]
        while frontier:
            cur = frontier.pop()
            near = [t for t in remaining if math.hypot(t.x - cur.x, t.y - cur.y) <= link_px]
            for t in near:
                remaining.remove(t)
            group.extend(near)
            frontier.extend(near)
        clusters.append(group)
    return clusters


def order_nearest(points: list[MapTree], start_xy: tuple[float, float]) -> list[MapTree]:
    remaining = list(points)
    ordered: list[MapTree] = []
    cur = start_xy
    while remaining:
        nxt = min(remaining, key=lambda t: math.hypot(t.x - cur[0], t.y - cur[1]))
        remaining.remove(nxt)
        ordered.append(nxt)
        cur = nxt.xy
    return ordered
