"""Auto-harvest task for 《星布谷地》(Petit Planet), supporting both:
1. `planet_map` mode: navigates across all enabled `harvest` zones in `config/planet_map.json`
   using live M-map registration and optional user waypoints, sweeping each zone locally.
2. `grid` mode: sweeps a single fixed-camera `rows x cols` rectangular plot from the current spot.
"""
from __future__ import annotations

from dataclasses import dataclass
import math

from maa.custom_action import CustomAction

from client_config import parse_custom_param
from daily.exploration import PICKUP_LABEL_HARVEST, PICKUP_LABEL_PICK, PickupDetector
from daily.runtime import ROOT, Runtime
from navigation.controller import relative_camera
from navigation.map_return import YAW_PX_PER_DEG, _shortest_signed_angle_deg
from navigation.planet_map import (
    PlanetZone,
    load_planet_map,
    locate_player_on_panorama,
    navigate_to_panorama_point,
    select_waypoint_route,
)
from registration import agent_action
from task_control import TaskStopped


DEFAULT_MODE = "planet_map"
DEFAULT_ROWS = 4
DEFAULT_COLS = 4
DEFAULT_STEP_MS = 380
DEFAULT_ROW_STEP_MS = 380
DEFAULT_DIRECTION = "right"
DEFAULT_HARVEST_COOLDOWN_MS = 350
DEFAULT_MAX_PRESSES_PER_CELL = 5
DEFAULT_PX_PER_CELL = 28.0
SETTLE_DELAY_SEC = 0.12


def _parse_int(value: object, default: int, lo: int, hi: int) -> int:
    if value is None or isinstance(value, bool):
        return default
    if isinstance(value, str):
        stripped = value.strip()
        if not stripped:
            return default
        try:
            parsed = int(float(stripped))
        except ValueError:
            return default
    elif isinstance(value, (int, float)):
        parsed = int(value)
    else:
        return default
    return max(lo, min(hi, parsed))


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


@dataclass(frozen=True)
class AutoHarvestResult:
    succeeded: bool
    cells_visited: int
    harvests: int
    stop_reason: str
    zones_visited: int = 0


def _build_detector(also_pickup: bool) -> PickupDetector:
    exact_labels: tuple[str, ...] = (
        (PICKUP_LABEL_HARVEST, "收获", PICKUP_LABEL_PICK)
        if also_pickup
        else (PICKUP_LABEL_HARVEST, "收获")
    )
    return PickupDetector(exact_labels=exact_labels)


def _sweep_rectangle(
    runtime: Runtime,
    adapter,
    detector: PickupDetector,
    *,
    rows: int,
    cols: int,
    step_sec: float,
    row_step_sec: float,
    shift_key: str,
    slow_walk: bool,
    harvest_cooldown_sec: float,
    max_presses_per_cell: int,
    total_harvests_so_far: int = 0,
) -> tuple[int, int, str]:
    """Run a fixed-camera snake sweep across `rows` strips of `cols` cells."""
    cells_visited = 0
    harvests = 0
    stop_reason = "completed"

    def _harvest_here() -> None:
        nonlocal harvests
        for _ in range(max_presses_per_cell):
            if runtime.stopped:
                return
            frame = runtime.capture()
            hit = detector.detect(frame, runtime=runtime)
            if hit is None:
                break
            if runtime.stopped:
                return
            if runtime.press_key("interact", post_delay=harvest_cooldown_sec):
                harvests += 1
                total = total_harvests_so_far + harvests
                if total == 1 or total % 10 == 0:
                    runtime.log(f"自动收获已触发 {total} 次（{hit.label} / {hit.kind}）。")
            else:
                break

    def _step_move(move_key: str, duration_sec: float) -> None:
        if slow_walk:
            slow_binding = adapter.bindings.get("slow_walk")
            adapter._down(slow_binding)
            try:
                adapter.hold(move_key, duration_sec)
            finally:
                adapter._up(slow_binding)
        else:
            adapter.hold(move_key, duration_sec)
        runtime.sleep(SETTLE_DELAY_SEC)

    for row_idx in range(rows):
        if runtime.stopped:
            stop_reason = "manual_stop"
            break
        sweep_key = "forward" if (row_idx % 2 == 0) else "backward"

        _harvest_here()
        cells_visited += 1

        for _col_idx in range(1, cols):
            if runtime.stopped:
                stop_reason = "manual_stop"
                break
            _step_move(sweep_key, step_sec)
            if runtime.stopped:
                stop_reason = "manual_stop"
                break
            _harvest_here()
            cells_visited += 1

        if runtime.stopped:
            stop_reason = "manual_stop"
            break

        if row_idx < rows - 1:
            _step_move(shift_key, row_step_sec)

    if runtime.stopped and stop_reason == "completed":
        stop_reason = "manual_stop"
    return cells_visited, harvests, stop_reason


def run_auto_harvest_loop(
    runtime: Runtime,
    *,
    rows: int = DEFAULT_ROWS,
    cols: int = DEFAULT_COLS,
    step_ms: int = DEFAULT_STEP_MS,
    row_step_ms: int = DEFAULT_ROW_STEP_MS,
    direction: str = DEFAULT_DIRECTION,
    also_pickup: bool = True,
    slow_walk: bool = False,
    harvest_cooldown_ms: int = DEFAULT_HARVEST_COOLDOWN_MS,
    max_presses_per_cell: int = DEFAULT_MAX_PRESSES_PER_CELL,
) -> AutoHarvestResult:
    """Sweep a `rows x cols` rectangular plot in a snake pattern and harvest prompts."""
    detector = _build_detector(also_pickup)
    if not detector.ready:
        runtime.log("未找到交互提示模板资源（interact_f.png / pickup_text.png），自动收获无法启动。")
        return AutoHarvestResult(
            succeeded=False,
            cells_visited=0,
            harvests=0,
            stop_reason="missing_templates",
        )

    shift_direction = "left" if str(direction).strip().lower() == "left" else "right"
    shift_key = "left" if shift_direction == "left" else "right"
    adapter = runtime._foreground_input()
    cells_visited = 0
    harvests = 0
    stop_reason = "completed"

    runtime.log(
        f"自动收获（固定网格模式）已启动：{rows} 列 × {cols} 格，"
        f"行进={step_ms}ms / 换行={row_step_ms}ms，"
        f"方向={'向左换行' if shift_direction == 'left' else '向右换行'}。"
    )

    try:
        cells_visited, harvests, stop_reason = _sweep_rectangle(
            runtime,
            adapter,
            detector,
            rows=rows,
            cols=cols,
            step_sec=step_ms / 1000.0,
            row_step_sec=row_step_ms / 1000.0,
            shift_key=shift_key,
            slow_walk=slow_walk,
            harvest_cooldown_sec=harvest_cooldown_ms / 1000.0,
            max_presses_per_cell=max_presses_per_cell,
        )
    except TaskStopped:
        stop_reason = "manual_stop"
    finally:
        adapter.release()

    if stop_reason == "manual_stop":
        runtime.log(f"自动收获已停止（共巡检 {cells_visited} 格，触发采摘/拾取 {harvests} 次）。")
    else:
        runtime.log(f"自动收获完成：共巡检 {cells_visited} 格，触发采摘/拾取 {harvests} 次。")

    return AutoHarvestResult(
        succeeded=True,
        cells_visited=cells_visited,
        harvests=harvests,
        stop_reason=stop_reason,
    )


def _orient_north(runtime: Runtime, pano_bgr, player_name: str | None) -> str | None:
    """Align camera heading toward map north (0 deg) before starting a local grid sweep."""
    loc = locate_player_on_panorama(runtime, pano_bgr, player_name=player_name, close_on_finish=True)
    updated_name = loc.get("player_name") or player_name
    heading = loc.get("heading_deg")
    if heading is not None:
        delta = _shortest_signed_angle_deg(0.0, float(heading))
        if abs(delta) >= 6.0:
            relative_camera(runtime.controller, int(round(delta * YAW_PX_PER_DEG)), 0)
            runtime.sleep(0.14)
    return updated_name


def run_planet_map_harvest(
    runtime: Runtime,
    *,
    step_ms: int = DEFAULT_STEP_MS,
    row_step_ms: int = DEFAULT_ROW_STEP_MS,
    also_pickup: bool = True,
    slow_walk: bool = False,
    harvest_cooldown_ms: int = DEFAULT_HARVEST_COOLDOWN_MS,
    max_presses_per_cell: int = DEFAULT_MAX_PRESSES_PER_CELL,
    px_per_cell: float = DEFAULT_PX_PER_CELL,
) -> AutoHarvestResult:
    """Navigate across all enabled `harvest` zones in `config/planet_map.json` and harvest each."""
    detector = _build_detector(also_pickup)
    if not detector.ready:
        runtime.log("未找到交互提示模板资源（interact_f.png / pickup_text.png），自动收获无法启动。")
        return AutoHarvestResult(
            succeeded=False,
            cells_visited=0,
            harvests=0,
            stop_reason="missing_templates",
        )

    map_data = load_planet_map(ROOT / "config")
    if map_data is None:
        runtime.log("未找到 config/planet_map.json 或全景图，请先运行「扫描星球全图」或在「星球路线」工作台导入并保存。")
        return AutoHarvestResult(
            succeeded=False,
            cells_visited=0,
            harvests=0,
            stop_reason="missing_planet_map",
        )

    harvest_zones = [z for z in map_data.zones if z.enabled and z.kind == "harvest"]
    if not harvest_zones:
        runtime.log("planet_map.json 中没有已启用的「收获区」，请在「星球路线」工作台框选后保存。")
        return AutoHarvestResult(
            succeeded=False,
            cells_visited=0,
            harvests=0,
            stop_reason="no_harvest_zones",
        )

    adapter = runtime._foreground_input()
    cells_visited = 0
    harvests = 0
    zones_visited = 0
    stop_reason = "completed"
    player_name: str | None = None

    try:
        loc0 = locate_player_on_panorama(runtime, map_data.pano_bgr, close_on_finish=True)
        player_name = loc0.get("player_name")
        if not loc0.get("found") or loc0.get("xy") is None:
            runtime.log("无法将当前大地图定位配准到全景图，请确认视角未极端缩放或重新扫描全图。")
            return AutoHarvestResult(
                succeeded=False,
                cells_visited=0,
                harvests=0,
                stop_reason=str(loc0.get("reason") or "locate_failed"),
            )

        cur_xy: tuple[float, float] = loc0["xy"]
        remaining = list(harvest_zones)
        ordered: list[PlanetZone] = []
        while remaining:
            nxt = min(remaining, key=lambda z: math.hypot(z.center[0] - cur_xy[0], z.center[1] - cur_xy[1]))
            remaining.remove(nxt)
            ordered.append(nxt)
            cur_xy = nxt.center

        cur_xy = loc0["xy"]
        runtime.log(f"自动收获（地图标注模式）已启动：共 {len(ordered)} 块收获区。")

        for idx, zone in enumerate(ordered):
            if runtime.stopped:
                stop_reason = "manual_stop"
                break

            entry_pt = zone.entry_bottom_left
            route = select_waypoint_route(cur_xy, entry_pt, map_data.waypoints)
            runtime.log(f"[{idx + 1}/{len(ordered)}] 正在前往「{zone.name}」（路径 {len(route)} 段）...")

            arrived = True
            for pt in route:
                if runtime.stopped:
                    stop_reason = "manual_stop"
                    arrived = False
                    break
                ok, player_name = navigate_to_panorama_point(
                    runtime,
                    adapter,
                    map_data.pano_bgr,
                    pt,
                    player_name=player_name,
                )
                if not ok:
                    arrived = False
                    break

            if runtime.stopped:
                stop_reason = "manual_stop"
                break
            if not arrived:
                runtime.log(f"未能到达「{zone.name}」，跳过该区域继续下一块。")
                continue

            player_name = _orient_north(runtime, map_data.pano_bgr, player_name)
            zone_rows = max(1, min(12, int(round(zone.w / max(10.0, px_per_cell)))))
            zone_cols = max(1, min(12, int(round(zone.h / max(10.0, px_per_cell)))))
            runtime.log(f"进入「{zone.name}」开始局部细扫（估算 {zone_rows}×{zone_cols} 格）...")

            zc, zh, z_reason = _sweep_rectangle(
                runtime,
                adapter,
                detector,
                rows=zone_rows,
                cols=zone_cols,
                step_sec=step_ms / 1000.0,
                row_step_sec=row_step_ms / 1000.0,
                shift_key="right",
                slow_walk=slow_walk,
                harvest_cooldown_sec=harvest_cooldown_ms / 1000.0,
                max_presses_per_cell=max_presses_per_cell,
                total_harvests_so_far=harvests,
            )
            cells_visited += zc
            harvests += zh
            zones_visited += 1
            cur_xy = zone.center
            if z_reason == "manual_stop":
                stop_reason = "manual_stop"
                break
    except TaskStopped:
        stop_reason = "manual_stop"
    finally:
        adapter.release()

    if stop_reason == "manual_stop":
        runtime.log(
            f"自动收获已停止（已巡检 {zones_visited} 块地 / {cells_visited} 格，触发采摘/拾取 {harvests} 次）。"
        )
    else:
        runtime.log(
            f"自动收获完成：共巡检 {zones_visited} 块地 / {cells_visited} 格，触发采摘/拾取 {harvests} 次。"
        )

    return AutoHarvestResult(
        succeeded=True,
        cells_visited=cells_visited,
        harvests=harvests,
        stop_reason=stop_reason,
        zones_visited=zones_visited,
    )


@agent_action("maapetit.auto_harvest")
class AutoHarvestAction(CustomAction):
    """Auto-harvest task supporting both planet-map routing and fixed grid sweep."""

    def run(self, context, argv):
        params = parse_custom_param(getattr(argv, "custom_action_param", None), "自动收获参数")
        mode = str(params.get("mode", DEFAULT_MODE) or DEFAULT_MODE).strip().lower()
        step_ms = _parse_int(params.get("step_ms"), DEFAULT_STEP_MS, 100, 2000)
        row_step_ms = _parse_int(params.get("row_step_ms"), DEFAULT_ROW_STEP_MS, 100, 2000)
        also_pickup = _parse_bool(params.get("also_pickup"), True)
        slow_walk = _parse_bool(params.get("slow_walk"), False)
        harvest_cooldown_ms = _parse_int(
            params.get("harvest_cooldown_ms"), DEFAULT_HARVEST_COOLDOWN_MS, 100, 1500
        )
        max_presses_per_cell = _parse_int(
            params.get("max_presses_per_cell"), DEFAULT_MAX_PRESSES_PER_CELL, 1, 12
        )

        runtime = Runtime(context)
        if mode == "grid":
            rows = _parse_int(params.get("rows"), DEFAULT_ROWS, 1, 30)
            cols = _parse_int(params.get("cols"), DEFAULT_COLS, 1, 30)
            direction = str(params.get("direction", DEFAULT_DIRECTION) or DEFAULT_DIRECTION).strip().lower()
            if direction not in {"left", "right"}:
                direction = DEFAULT_DIRECTION
            result = run_auto_harvest_loop(
                runtime,
                rows=rows,
                cols=cols,
                step_ms=step_ms,
                row_step_ms=row_step_ms,
                direction=direction,
                also_pickup=also_pickup,
                slow_walk=slow_walk,
                harvest_cooldown_ms=harvest_cooldown_ms,
                max_presses_per_cell=max_presses_per_cell,
            )
        else:
            px_per_cell = float(_parse_int(params.get("px_per_cell"), int(DEFAULT_PX_PER_CELL), 12, 80))
            result = run_planet_map_harvest(
                runtime,
                step_ms=step_ms,
                row_step_ms=row_step_ms,
                also_pickup=also_pickup,
                slow_walk=slow_walk,
                harvest_cooldown_ms=harvest_cooldown_ms,
                max_presses_per_cell=max_presses_per_cell,
                px_per_cell=px_per_cell,
            )

        from telemetry import record_task_metrics

        record_task_metrics(
            mode=mode,
            zones_visited=result.zones_visited,
            cells_visited=result.cells_visited,
            harvests=result.harvests,
            stop_reason=result.stop_reason,
        )
        return result.succeeded
