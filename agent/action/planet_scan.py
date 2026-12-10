"""Auto-scan & stitch M-map panorama task for 《星布谷地》(Petit Planet)."""
from __future__ import annotations

import numpy as np

from maa.custom_action import CustomAction

from client_config import parse_custom_param
from daily.runtime import ROOT, Runtime
from navigation import beacon_nav as _bn
from navigation.map_return import _close_map_safely, _viewport_mad, is_star_sea_island
from navigation.planet_map import (
    preannotate_farmlands,
    save_planet_map_package,
    stitch_map_frames,
)
from registration import agent_action
from task_control import TaskStopped


# Moderate pan swipes (~420px horizontal, ~230px vertical) keep ~50% overlap between adjacent tiles.
_PAN_SWIPES: dict[str, tuple[int, int, int, int]] = {
    "north": (640, 210, 640, 440),
    "south": (640, 440, 640, 210),
    "west": (360, 310, 780, 310),
    "east": (780, 310, 360, 310),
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

# Only capture on the distinct tile visits (indices into swipe step or explicit capture markers).
_CAPTURE_AFTER_STEP: dict[str, set[int]] = {
    "current": set(),
    "cross_5": {0, 2, 4, 6},  # N, S, W, E after center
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


def run_planet_scan(
    runtime: Runtime,
    *,
    scan_pattern: str = "cross_5",
    preserve_existing: bool = True,
) -> bool:
    """Open M-map, pan to capture overlapping tiles, stitch panorama, and save to `config/`."""
    pattern = scan_pattern if scan_pattern in _PATTERNS else "cross_5"
    pre = runtime.capture()
    if is_star_sea_island(pre, runtime=runtime):
        runtime.log("检测到当前位于星海航行岛，请在主星球开启扫描。")
        return False

    already_open = pre is not None and _bn._is_map_open(runtime, pre)
    if not already_open and not _bn.open_map(runtime):
        runtime.log("未能打开 M 大地图，扫描星球全图已停止。")
        return False

    frames: list[np.ndarray] = []
    try:
        center_frame = runtime.capture()
        if center_frame is None:
            runtime.log("未能捕获初始大地图画面。")
            return False
        frames.append(center_frame)

        steps = _PATTERNS[pattern]
        capture_steps = _CAPTURE_AFTER_STEP[pattern]
        runtime.log(f"开始扫描星球大地图（模式：{pattern}，共 {len(capture_steps) + 1} 个采样点）...")

        for idx, direction in enumerate(steps):
            if runtime.stopped:
                return False
            x1, y1, x2, y2 = _PAN_SWIPES[direction]
            runtime.swipe(x1, y1, x2, y2, duration_ms=360, end_hold_ms=100, post_delay=0.35)
            if idx in capture_steps:
                fr = runtime.capture()
                if fr is not None and _viewport_mad(frames[-1], fr) >= 1.5:
                    frames.append(fr)
    except TaskStopped:
        runtime.log("扫描星球全图已手动停止。")
        return False
    finally:
        _close_map_safely(runtime)

    if runtime.stopped:
        return False

    runtime.log(f"已采集 {len(frames)} 张大地图截图，正在无缝拼接全景并预标耕地...")
    pano, valid_mask, _ = stitch_map_frames(frames)
    draft_zones = preannotate_farmlands(pano, valid_mask)
    saved = save_planet_map_package(
        ROOT / "config",
        pano,
        draft_zones,
        preserve_existing=preserve_existing,
    )
    runtime.log(
        f"星球全景图已生成（{pano.shape[1]}×{pano.shape[0]}），"
        f"保存至 config/planet_panorama.png（当前标注 {saved['zones']} 个区域）。"
        f"请点开顶部/工作台的「星球路线」核对并补充花田/林场/木桥路点。"
    )
    return True


@agent_action("maapetit.scan_planet_map")
class ScanPlanetMapAction(CustomAction):
    """Capture M-map tiles, stitch panorama, and initialize `config/planet_map.json`."""

    def run(self, context, argv):
        params = parse_custom_param(getattr(argv, "custom_action_param", None), "扫描星球全图参数")
        scan_pattern = str(params.get("scan_pattern", "cross_5") or "cross_5").strip().lower()
        preserve_existing = _parse_bool(params.get("preserve_existing"), True)
        runtime = Runtime(context)
        return run_planet_scan(
            runtime,
            scan_pattern=scan_pattern,
            preserve_existing=preserve_existing,
        )
