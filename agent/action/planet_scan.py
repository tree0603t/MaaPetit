"""Auto-scan & stitch M-map panorama task for 《星布谷地》(Petit Planet)."""
from __future__ import annotations

import cv2
import numpy as np

from maa.custom_action import CustomAction

from client_config import parse_custom_param
from daily.runtime import ROOT, Runtime
from navigation import beacon_nav as _bn
from navigation.map_return import (
    VIEWPORT_MOVE_MAD_MIN,
    _close_map_safely,
    _viewport_mad,
    is_star_sea_island,
)
from navigation.planet_map import (
    DEFAULT_IMAGE_FILE,
    preannotate_farmlands,
    save_planet_map_package,
    stitch_same_scale_frames,
)
from registration import agent_action
from task_control import TaskStopped


DEFAULT_SCAN_PATTERN = "full_auto"
_CORNER_MAX_SWIPES = 7
_MAX_SCAN_ROWS = 8
_MAX_SCAN_COLS = 8
_SETTLE_MAD_MAX = 0.8

# Large swipes to reach top-left (NW) boundary quickly.
_CORNER_SWIPES: dict[str, tuple[int, int, int, int]] = {
    "north": (640, 185, 640, 475),
    "west": (270, 310, 930, 310),
}

# Shorter pan swipes (~360px horizontal, ~170px vertical) keep ~65% overlap after vignette cropping.
_PAN_SWIPES: dict[str, tuple[int, int, int, int]] = {
    "north": (640, 235, 640, 405),
    "south": (640, 405, 640, 235),
    "west": (460, 310, 820, 310),
    "east": (820, 310, 460, 310),
}

_PATTERNS: dict[str, tuple[str, ...]] = {
    "current": (),
    "cross_5": ("north", "south", "south", "north", "west", "east", "east", "west"),
    "grid_9": (
        "north",
        "west",
        "east",
        "east",
        "south",
        "south",
        "west",
        "west",
        "north",
        "east",
    ),
}

_CAPTURE_AFTER_STEP: dict[str, set[int]] = {
    "current": set(),
    "cross_5": {0, 2, 4, 6},
    "grid_9": {0, 1, 3, 4, 5, 6, 7, 8},
}


def _parse_bool(value: object, default: bool) -> bool:
    if isinstance(value, bool):
        return value
    if isinstance(value, (int, float)):
        return bool(value)
    if isinstance(value, str):
        norm = value.strip().lower()
        if norm in {"1", "true", "yes", "on"}:
            return True
        if norm in {"0", "false", "no", "off"}:
            return False
    return default


def _capture_settled(runtime: Runtime, *, max_checks: int = 4) -> np.ndarray | None:
    """Wait until map panning inertia settles so adjacent frames match without motion blur."""
    prev = runtime.capture()
    if prev is None:
        return None
    sleep_fn = getattr(runtime, "sleep", None)
    for _ in range(max_checks):
        if getattr(runtime, "stopped", False):
            return prev
        if callable(sleep_fn):
            sleep_fn(0.18)
        curr = runtime.capture()
        if curr is None:
            return prev
        if _viewport_mad(prev, curr) < _SETTLE_MAD_MAX:
            return curr
        prev = curr
    return prev


def _swipe_and_capture(runtime: Runtime, coords: tuple[int, int, int, int]) -> np.ndarray | None:
    x1, y1, x2, y2 = coords
    runtime.swipe(x1, y1, x2, y2, duration_ms=420, end_hold_ms=150, post_delay=0.35)
    return _capture_settled(runtime)


def _save_debug_tiles(frames: list[np.ndarray]) -> None:
    tiles_dir = ROOT / "debug" / "planet_scan_tiles"
    try:
        tiles_dir.mkdir(parents=True, exist_ok=True)
        for old in tiles_dir.glob("tile_*.png"):
            old.unlink(missing_ok=True)
        for idx, fr in enumerate(frames):
            ok, buf = cv2.imencode(".png", fr)
            if ok:
                (tiles_dir / f"tile_{idx:02d}.png").write_bytes(buf.tobytes())
    except Exception:
        pass


def _scan_full_auto(runtime: Runtime, initial_frame: np.ndarray) -> tuple[list[np.ndarray], list[str | None]]:
    """Seek the NW boundary until swipes stall, then snake-scan E/W rows until the S edge."""
    curr = initial_frame

    # Phase 1: move north until stopped by upper map boundary, then west until left boundary.
    for direction in ("north", "west"):
        for _ in range(_CORNER_MAX_SWIPES):
            if runtime.stopped:
                return [], []
            nxt = _swipe_and_capture(runtime, _CORNER_SWIPES[direction])
            if nxt is None:
                break
            if _viewport_mad(curr, nxt) < VIEWPORT_MOVE_MAD_MIN:
                break
            curr = nxt

    runtime.log("已定位到大地图西北角，开始逐行慢速蛇形扫描全图...")
    frames: list[np.ndarray] = [curr]
    directions: list[str | None] = [None]

    # Phase 2: snake-scan row by row (east, south, west, south, ...) until southern edge stops moving.
    for row in range(_MAX_SCAN_ROWS):
        if runtime.stopped:
            break
        row_dir = "east" if (row % 2 == 0) else "west"
        for _ in range(_MAX_SCAN_COLS):
            if runtime.stopped:
                break
            nxt = _swipe_and_capture(runtime, _PAN_SWIPES[row_dir])
            if nxt is None or _viewport_mad(frames[-1], nxt) < VIEWPORT_MOVE_MAD_MIN:
                break
            frames.append(nxt)
            directions.append(row_dir)

        runtime.log(f"第 {row + 1} 行扫描完成（累计采集 {len(frames)} 张）...")
        if runtime.stopped or row >= _MAX_SCAN_ROWS - 1:
            break

        south_fr = _swipe_and_capture(runtime, _PAN_SWIPES["south"])
        if south_fr is None or _viewport_mad(frames[-1], south_fr) < VIEWPORT_MOVE_MAD_MIN:
            break
        frames.append(south_fr)
        directions.append("south")

    return frames, directions


def _scan_fixed_pattern(
    runtime: Runtime, initial_frame: np.ndarray, pattern: str
) -> tuple[list[np.ndarray], list[str | None]]:
    """Capture fixed `current` / `cross_5` / `grid_9` M-map tiles."""
    frames: list[np.ndarray] = [initial_frame]
    directions: list[str | None] = [None]
    steps = _PATTERNS[pattern]
    capture_steps = _CAPTURE_AFTER_STEP[pattern]
    runtime.log(f"开始扫描星球大地图（模式：{pattern}，共 {len(capture_steps) + 1} 个采样点）...")

    for idx, direction in enumerate(steps):
        if runtime.stopped:
            return [], []
        fr = _swipe_and_capture(runtime, _PAN_SWIPES[direction])
        if idx in capture_steps and fr is not None and _viewport_mad(frames[-1], fr) >= VIEWPORT_MOVE_MAD_MIN:
            frames.append(fr)
            directions.append(direction)

    return frames, directions


def run_planet_scan(
    runtime: Runtime,
    *,
    scan_pattern: str = DEFAULT_SCAN_PATTERN,
    preserve_existing: bool = True,
) -> bool:
    """Open M-map, pan to capture overlapping tiles, stitch panorama, and save to `config/`."""
    pattern = scan_pattern if (scan_pattern == "full_auto" or scan_pattern in _PATTERNS) else DEFAULT_SCAN_PATTERN
    pre = runtime.capture()
    if is_star_sea_island(pre, runtime=runtime):
        runtime.log("检测到当前位于星海航行岛，请在主星球开启扫描。")
        return False

    already_open = pre is not None and _bn._is_map_open(runtime, pre)
    if not already_open and not _bn.open_map(runtime):
        runtime.log("未能打开 M 大地图，扫描星球全图已停止。")
        return False

    frames: list[np.ndarray] = []
    directions: list[str | None] = []
    try:
        center_frame = _capture_settled(runtime, max_checks=2)
        if center_frame is None:
            runtime.log("未能捕获初始大地图画面。")
            return False

        if pattern == "full_auto":
            runtime.log("开始全局边界探索扫描：先寻找地图西北角，再慢速蛇形覆盖全岛...")
            frames, directions = _scan_full_auto(runtime, center_frame)
        else:
            frames, directions = _scan_fixed_pattern(runtime, center_frame, pattern)
    except TaskStopped:
        runtime.log("扫描星球全图已手动停止。")
        return False
    finally:
        _close_map_safely(runtime)

    if runtime.stopped or not frames:
        return False

    _save_debug_tiles(frames)
    runtime.log(f"已采集 {len(frames)} 张稳态大地图截图，正在去暗角同尺度拼接并预标耕地...")
    pano, valid_mask, placed_tfs = stitch_same_scale_frames(
        frames, directions if pattern == "full_auto" else None
    )
    draft_zones = preannotate_farmlands(pano, valid_mask)
    saved = save_planet_map_package(
        ROOT / "config",
        pano,
        draft_zones,
        preserve_existing=preserve_existing,
    )
    pano_abs = (ROOT / "config" / DEFAULT_IMAGE_FILE).resolve()
    runtime.log(
        f"星球全景图已生成（{pano.shape[1]}×{pano.shape[0]}，成功拼合 {len(placed_tfs)}/{len(frames)} 张，"
        f"当前标注 {saved['zones']} 个区域）。全景图保存位置：{pano_abs}"
        f"（可在「星球路线」点击「导入全景图」直接选择此文件）。"
    )
    return True


@agent_action("maapetit.scan_planet_map")
class ScanPlanetMapAction(CustomAction):
    """Capture M-map tiles, stitch panorama, and initialize `config/planet_map.json`."""

    def run(self, context, argv):
        params = parse_custom_param(getattr(argv, "custom_action_param", None), "扫描星球全图参数")
        scan_pattern = str(params.get("scan_pattern", DEFAULT_SCAN_PATTERN) or DEFAULT_SCAN_PATTERN).strip().lower()
        preserve_existing = _parse_bool(params.get("preserve_existing"), True)
        runtime = Runtime(context)
        return run_planet_scan(
            runtime,
            scan_pattern=scan_pattern,
            preserve_existing=preserve_existing,
        )
