"""Auto-water task for 《星布谷地》(Petit Planet), supporting both:
1. `planet_map` mode: navigates across all enabled `water` zones in `config/planet_map.json`
   using live M-map registration and optional user waypoints, sweeping each zone locally.
2. `grid` mode: sweeps a single fixed-camera `rows x cols` rectangular flower/crop plot in place.
"""
from __future__ import annotations

from dataclasses import dataclass

from maa.custom_action import CustomAction

from action.farming_common import (
    ensure_stamina,
    order_zones_nearest,
    orient_north,
    parse_bool,
    parse_int,
    sweep_rectangle,
)
from client_config import parse_custom_param
from daily.runtime import ROOT, Runtime
from food_vision import FoodVision
from navigation.planet_map import (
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
DEFAULT_WATER_COOLDOWN_MS = 650
DEFAULT_PRESSES_PER_CELL = 1
DEFAULT_PX_PER_CELL = 28.0

_STAMINA_STOP_REASONS = frozenset({"low_stamina", "no_food", "eat_failed"})


@dataclass(frozen=True)
class AutoWaterResult:
    succeeded: bool
    cells_visited: int
    water_actions: int
    eats: int
    stop_reason: str
    zones_visited: int = 0


def _water_cell(
    runtime: Runtime,
    food_vision: FoodVision | None,
    *,
    auto_eat: bool,
    presses_per_cell: int,
    water_cooldown_sec: float,
    counters: dict[str, int],
    base_actions: int = 0,
) -> tuple[bool, str | None]:
    """Check stamina, trigger `primary_action` to water the current spot, and re-check stamina."""
    ok, eats_before, reason = ensure_stamina(
        runtime,
        food_vision,
        auto_eat=auto_eat,
        task_label="自动浇花",
    )
    counters["eats"] += eats_before
    if not ok:
        return False, reason

    for _ in range(presses_per_cell):
        if runtime.stopped:
            return False, "manual_stop"
        if not runtime.press_key("primary_action", post_delay=water_cooldown_sec):
            return False, "input_failed"
        counters["actions"] += 1
        total = base_actions + counters["actions"]
        if total == 1 or total % 10 == 0:
            runtime.log(f"自动浇花已执行 {total} 次。")
        if auto_eat and food_vision is not None and food_vision.ready and not runtime.stopped:
            ok_after, eats_after, reason_after = ensure_stamina(
                runtime,
                food_vision,
                auto_eat=auto_eat,
                task_label="自动浇花",
            )
            counters["eats"] += eats_after
            if not ok_after:
                return False, reason_after

    return True, None


def run_auto_water_loop(
    runtime: Runtime,
    *,
    rows: int = DEFAULT_ROWS,
    cols: int = DEFAULT_COLS,
    step_ms: int = DEFAULT_STEP_MS,
    row_step_ms: int = DEFAULT_ROW_STEP_MS,
    direction: str = DEFAULT_DIRECTION,
    auto_eat: bool = True,
    slow_walk: bool = False,
    water_cooldown_ms: int = DEFAULT_WATER_COOLDOWN_MS,
    presses_per_cell: int = DEFAULT_PRESSES_PER_CELL,
    food_vision: FoodVision | None = None,
) -> AutoWaterResult:
    """Sweep a `rows x cols` rectangular plot in a snake pattern and water each cell."""
    fv = FoodVision() if food_vision is None else food_vision
    shift_direction = "left" if str(direction).strip().lower() == "left" else "right"
    shift_key = "left" if shift_direction == "left" else "right"
    adapter = runtime._foreground_input()
    cells_visited = 0
    counters = {"actions": 0, "eats": 0}
    stop_reason = "completed"

    runtime.log(
        f"自动浇花（固定网格模式）已启动：{rows} 列 × {cols} 格，"
        f"行进={step_ms}ms / 换行={row_step_ms}ms，"
        f"方向={'向左换行' if shift_direction == 'left' else '向右换行'}。"
    )

    try:
        cells_visited, stop_reason = sweep_rectangle(
            runtime,
            adapter,
            rows=rows,
            cols=cols,
            step_sec=step_ms / 1000.0,
            row_step_sec=row_step_ms / 1000.0,
            shift_key=shift_key,
            slow_walk=slow_walk,
            on_cell=lambda: _water_cell(
                runtime,
                fv,
                auto_eat=auto_eat,
                presses_per_cell=presses_per_cell,
                water_cooldown_sec=water_cooldown_ms / 1000.0,
                counters=counters,
            ),
        )
    except TaskStopped:
        stop_reason = "manual_stop"
    finally:
        adapter.release()

    water_actions = counters["actions"]
    eats = counters["eats"]
    if stop_reason == "manual_stop":
        runtime.log(f"自动浇花已停止（共巡检 {cells_visited} 格，浇水 {water_actions} 次，进食 {eats} 次）。")
    elif stop_reason in _STAMINA_STOP_REASONS:
        runtime.log(
            f"自动浇花因体力/食物原因安全结束（{stop_reason}，巡检 {cells_visited} 格，浇水 {water_actions} 次）。"
        )
    else:
        runtime.log(f"自动浇花完成：共巡检 {cells_visited} 格，浇水 {water_actions} 次，进食 {eats} 次。")

    return AutoWaterResult(
        succeeded=stop_reason in {"completed", "manual_stop"},
        cells_visited=cells_visited,
        water_actions=water_actions,
        eats=eats,
        stop_reason=stop_reason,
    )


def run_planet_map_water(
    runtime: Runtime,
    *,
    step_ms: int = DEFAULT_STEP_MS,
    row_step_ms: int = DEFAULT_ROW_STEP_MS,
    auto_eat: bool = True,
    slow_walk: bool = False,
    water_cooldown_ms: int = DEFAULT_WATER_COOLDOWN_MS,
    presses_per_cell: int = DEFAULT_PRESSES_PER_CELL,
    px_per_cell: float = DEFAULT_PX_PER_CELL,
    food_vision: FoodVision | None = None,
) -> AutoWaterResult:
    """Navigate across all enabled `water` zones in `config/planet_map.json` and water each."""
    map_data = load_planet_map(ROOT / "config")
    if map_data is None:
        runtime.log("未找到 config/planet_map.json 或全景图，请先运行「扫描星球全图」或在「星球路线」工作台导入并保存。")
        return AutoWaterResult(
            succeeded=False,
            cells_visited=0,
            water_actions=0,
            eats=0,
            stop_reason="missing_planet_map",
        )

    water_zones = [z for z in map_data.zones if z.enabled and z.kind == "water"]
    if not water_zones:
        runtime.log("planet_map.json 中没有已启用的「浇花区」，请在「星球路线」工作台框选后保存。")
        return AutoWaterResult(
            succeeded=False,
            cells_visited=0,
            water_actions=0,
            eats=0,
            stop_reason="no_water_zones",
        )

    fv = FoodVision() if food_vision is None else food_vision
    adapter = runtime._foreground_input()
    cells_visited = 0
    water_actions = 0
    eats = 0
    zones_visited = 0
    stop_reason = "completed"
    player_name: str | None = None

    try:
        loc0 = locate_player_on_panorama(runtime, map_data.pano_bgr, close_on_finish=True)
        player_name = loc0.get("player_name")
        if not loc0.get("found") or loc0.get("xy") is None:
            runtime.log("无法将当前大地图定位配准到全景图，请确认视角未极端缩放或重新扫描全图。")
            return AutoWaterResult(
                succeeded=False,
                cells_visited=0,
                water_actions=0,
                eats=0,
                stop_reason=str(loc0.get("reason") or "locate_failed"),
            )

        cur_xy: tuple[float, float] = loc0["xy"]
        ordered = order_zones_nearest(water_zones, cur_xy)
        runtime.log(f"自动浇花（地图标注模式）已启动：共 {len(ordered)} 块浇花区。")

        for idx, zone in enumerate(ordered):
            if runtime.stopped:
                stop_reason = "manual_stop"
                break

            route = select_waypoint_route(cur_xy, zone.entry_bottom_left, map_data.waypoints)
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

            player_name = orient_north(runtime, map_data.pano_bgr, player_name)
            zone_rows = max(1, min(12, int(round(zone.w / max(10.0, px_per_cell)))))
            zone_cols = max(1, min(12, int(round(zone.h / max(10.0, px_per_cell)))))
            runtime.log(f"进入「{zone.name}」开始浇花（估算 {zone_rows}×{zone_cols} 格）...")

            zone_counters = {"actions": 0, "eats": 0}
            zc, z_reason = sweep_rectangle(
                runtime,
                adapter,
                rows=zone_rows,
                cols=zone_cols,
                step_sec=step_ms / 1000.0,
                row_step_sec=row_step_ms / 1000.0,
                shift_key="right",
                slow_walk=slow_walk,
                on_cell=lambda base=water_actions, c=zone_counters: _water_cell(
                    runtime,
                    fv,
                    auto_eat=auto_eat,
                    presses_per_cell=presses_per_cell,
                    water_cooldown_sec=water_cooldown_ms / 1000.0,
                    counters=c,
                    base_actions=base,
                ),
            )
            cells_visited += zc
            water_actions += zone_counters["actions"]
            eats += zone_counters["eats"]
            zones_visited += 1
            cur_xy = zone.center
            if z_reason == "manual_stop" or z_reason in _STAMINA_STOP_REASONS:
                stop_reason = z_reason
                break
    except TaskStopped:
        stop_reason = "manual_stop"
    finally:
        adapter.release()

    if stop_reason == "manual_stop":
        runtime.log(
            f"自动浇花已停止（已巡检 {zones_visited} 块区 / {cells_visited} 格，浇水 {water_actions} 次，进食 {eats} 次）。"
        )
    elif stop_reason in _STAMINA_STOP_REASONS:
        runtime.log(
            f"自动浇花因体力/食物原因安全结束（{stop_reason}，已巡检 {zones_visited} 块区 / {cells_visited} 格，浇水 {water_actions} 次）。"
        )
    else:
        runtime.log(
            f"自动浇花完成：共巡检 {zones_visited} 块区 / {cells_visited} 格，浇水 {water_actions} 次，进食 {eats} 次。"
        )

    return AutoWaterResult(
        succeeded=stop_reason in {"completed", "manual_stop"},
        cells_visited=cells_visited,
        water_actions=water_actions,
        eats=eats,
        stop_reason=stop_reason,
        zones_visited=zones_visited,
    )


@agent_action("maapetit.auto_water")
class AutoWaterAction(CustomAction):
    """Auto-water task supporting both planet-map routing and fixed grid sweep."""

    def run(self, context, argv):
        params = parse_custom_param(getattr(argv, "custom_action_param", None), "自动浇花参数")
        mode = str(params.get("mode", DEFAULT_MODE) or DEFAULT_MODE).strip().lower()
        step_ms = parse_int(params.get("step_ms"), DEFAULT_STEP_MS, 100, 2000)
        row_step_ms = parse_int(params.get("row_step_ms"), DEFAULT_ROW_STEP_MS, 100, 2000)
        auto_eat = parse_bool(params.get("auto_eat"), True)
        slow_walk = parse_bool(params.get("slow_walk"), False)
        water_cooldown_ms = parse_int(
            params.get("water_cooldown_ms"), DEFAULT_WATER_COOLDOWN_MS, 200, 2000
        )
        presses_per_cell = parse_int(
            params.get("presses_per_cell"), DEFAULT_PRESSES_PER_CELL, 1, 5
        )

        runtime = Runtime(context)
        if mode == "grid":
            rows = parse_int(params.get("rows"), DEFAULT_ROWS, 1, 30)
            cols = parse_int(params.get("cols"), DEFAULT_COLS, 1, 30)
            direction = str(params.get("direction", DEFAULT_DIRECTION) or DEFAULT_DIRECTION).strip().lower()
            if direction not in {"left", "right"}:
                direction = DEFAULT_DIRECTION
            result = run_auto_water_loop(
                runtime,
                rows=rows,
                cols=cols,
                step_ms=step_ms,
                row_step_ms=row_step_ms,
                direction=direction,
                auto_eat=auto_eat,
                slow_walk=slow_walk,
                water_cooldown_ms=water_cooldown_ms,
                presses_per_cell=presses_per_cell,
            )
        else:
            px_per_cell = float(parse_int(params.get("px_per_cell"), int(DEFAULT_PX_PER_CELL), 12, 80))
            result = run_planet_map_water(
                runtime,
                step_ms=step_ms,
                row_step_ms=row_step_ms,
                auto_eat=auto_eat,
                slow_walk=slow_walk,
                water_cooldown_ms=water_cooldown_ms,
                presses_per_cell=presses_per_cell,
                px_per_cell=px_per_cell,
            )

        from telemetry import record_task_metrics

        record_task_metrics(
            mode=mode,
            zones_visited=result.zones_visited,
            cells_visited=result.cells_visited,
            water_actions=result.water_actions,
            eats=result.eats,
            stop_reason=result.stop_reason,
        )
        return result.succeeded
