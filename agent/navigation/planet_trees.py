"""Find individual trees on the stitched planet panorama (M-map view).

General rules (game-wide, not tuned to one island):
1. Strict pass: every tree look in the game has a fixed map sprite (lime cube, pink
   blossom cube, dark green dome); template matching finds the clear ones precisely.
2. Completion pass: stitching blurs/ghosts some rows, so a blurred, looser match is
   accepted only on the planting grid - 14-25 px from an already accepted tree, in a
   straight row/column/diagonal - and only with canopy-like colour and texture (rejects
   yellow paths, flat saturated ground, sand edges, cliff corners).
3. Water neighbourhood > 60 % (floating sea islands) is rejected.
4. Per-user corrections in config/planet_trees_override.json ({"add": [[x, y], ...],
   "remove": [[x, y], ...]}) are applied last and survive re-detection.

On the map every tree is a ~20x20 px block: lime-green cubes, pink blossom cubes and dark
green domes. Calibrated on the user's 1969x1610 panorama (137 trees found, floating sea
islands and pond edges rejected):
- green / pink: TM_CCOEFF_NORMED >= 0.62
- dark domes:   >= 0.55, hue within 8 of the template and value std >= 24 (flat pond-green
                ground shares the colour but not the shading)
- reject points whose 61x61 neighbourhood is > 60 % water (floating islands in the sea)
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
    kept = kept + _complete_rows(pano_bgr, hsv, water_frac, templates, kept)
    kept.sort(key=lambda c: (round(c[1] / 10), c[0]))
    return [MapTree(id=f"t{int(round(x))}_{int(round(y))}", x=round(x, 1), y=round(y, 1), kind=k) for x, y, _, k in kept]


def _on_grid(a, b) -> bool:
    dx, dy = abs(a[0] - b[0]), abs(a[1] - b[1])
    return (14 <= dx <= 25 and dy <= 5) or (14 <= dy <= 25 and dx <= 5) or (14 <= dx <= 25 and 14 <= dy <= 25)


def _complete_rows(pano_bgr, hsv, water_frac, templates, accepted) -> list[tuple[float, float, float, str]]:
    """Add blurred/ghosted trees that sit on the planting grid next to accepted ones."""
    blurred = cv2.GaussianBlur(pano_bgr, (0, 0), 1.6)
    gray = cv2.cvtColor(pano_bgr, cv2.COLOR_BGR2GRAY).astype(np.float32)
    lap = np.abs(cv2.Laplacian(gray, cv2.CV_32F))  # ksize=1, the scale the thresholds were calibrated on
    loose: list[tuple[float, float, float, str]] = []
    for kind, tpl in templates.items():
        th, tw = tpl.shape[:2]
        tpl_hsv = cv2.cvtColor(tpl, cv2.COLOR_BGR2HSV)
        tpl_hue = float(tpl_hsv[..., 0].mean())
        res = cv2.matchTemplate(blurred, cv2.GaussianBlur(tpl, (0, 0), 1.6), cv2.TM_CCOEFF_NORMED)
        for x, y, score in _peaks(res, 0.45):
            cx, cy = x + tw / 2.0, y + th / 2.0
            if water_frac[int(cy), int(cx)] >= 0.60:
                continue
            patch = hsv[y : y + th, x : x + tw]
            dh = float(patch[..., 0].mean()) - tpl_hue
            sat = float(np.median(patch[..., 1]))
            texture = float(lap[y : y + th, x : x + tw].mean())
            if abs(dh) > 9 or sat < 150 or float(patch[..., 2].std()) < 14:
                continue
            if kind != "dark" and ((dh <= -5.5 and texture < 9.0) or (sat >= 245 and texture < 11.0)):
                continue  # yellow path edge / flat saturated ground
            loose.append((cx, cy, score, kind))
    loose.sort(key=lambda c: -c[2])
    pool = list(accepted)
    added: list[tuple[float, float, float, str]] = []
    grew = True
    while grew:
        grew = False
        for c in loose:
            if any(math.hypot(c[0] - a[0], c[1] - a[1]) < 14 for a in pool):
                continue
            if _continues_row(c, pool) or _starts_row_from(c, pool, loose):
                pool.append(c)
                added.append(c)
                grew = True
    return added


def _starts_row_from(c, pool, loose) -> bool:
    """c sits on the grid next to an accepted tree and another candidate continues the line:
    a faded row whose first tree only the strict pass could see."""
    for a in pool:
        if not _on_grid(c, a):
            continue
        dx, dy = c[0] - a[0], c[1] - a[1]
        if _near(loose, c[0] + dx, c[1] + dy):
            return True
    return False


def _near(pool, x: float, y: float, tol: float = 4.0) -> bool:
    return any(abs(p[0] - x) <= tol and abs(p[1] - y) <= tol for p in pool)


def _continues_row(c, pool) -> bool:
    """c extends an evenly spaced straight row (a, a+d) or fills the gap between two trees."""
    for a in pool:
        if not _on_grid(c, a):
            continue
        dx, dy = c[0] - a[0], c[1] - a[1]
        if _near(pool, a[0] - dx, a[1] - dy):  # ... b, a, c evenly spaced
            return True
        if _near(pool, c[0] + dx, c[1] + dy):  # a, c, b: c fills a one-tree gap
            return True
    return False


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
            raw.get("version") == 3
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
                    "version": 3,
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
