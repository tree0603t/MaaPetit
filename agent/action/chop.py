"""Auto-chop task for 《星布谷地》(Petit Planet), supporting both:
1. `planet_map` mode: navigates across all enabled `chop` zones in `config/planet_map.json`
   using live M-map registration and optional user waypoints, chopping & picking up wood.
2. `grid` mode: sweeps a single fixed-camera `rows x cols` rectangular grove from the current spot.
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
from daily.exploration import PICKUP_LABEL_HARVEST, PICKUP_LABEL_PICK, PickupDetector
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
DEFAULT_ROWS = 3
DEFAULT_COLS = 4
DEFAULT_STEP_MS = 520
DEFAULT_ROW_STEP_MS = 520
DEFAULT_DIRECTION = "right"
DEFAULT_SWINGS_PER_SPOT = 3
DEFAULT_SWING_INTERVAL_MS = 580
DEFAULT_PICKUP_COOLDOWN_MS = 320
DEFAULT_MAX_PICKUPS_PER_SPOT = 6
DEFAULT_PX_PER_SPOT = 36.0

_STAMINA_STOP_REASONS = frozenset({"low_stamina", "no_food", "eat_failed"})


@dataclass(frozen=True)
class AutoChopResult:
    succeeded: bool
    spots_visited: int
    swings: int
    pickups: int
    eats: int
    stop_reason: str
    zones_visited: int = 0


def _build_pickup_detector() -> PickupDetector:
    return PickupDetector(exact_labels=(PICKUP_LABEL_PICK, PICKUP_LABEL_HARVEST, "拾取", "收获"))


def _chop_spot(
    runtime: Runtime,
    food_vision: FoodVision | None,
    detector: PickupDetector | None,
    *,
    swings_per_spot: int,
    swing_interval_sec: float,
    auto_pickup: bool,
    auto_eat: bool,
    pickup_cooldown_sec: float,
    max_pickups_per_spot: int,
    counters: dict[str, int],
    base_swings: int = 0,
    base_pickups: int = 0,
) -> tuple[bool, str | None]:
    """Swing axe at current spot, checking stamina before/between swings, then pick up drops."""
    ok, eats_before, reason = ensure_stamina(
        runtime,
        food_vision,
        auto_eat=auto_eat,
        task_label="自动砍树",
    )
    counters["eats"] += eats_before
    if not ok:
        return False, reason

    for _ in range(swings_per_spot):
        if runtime.stopped:
            return False, "manual_stop"
        if not runtime.press_key("primary_action", post_delay=swing_interval_sec):
            return False, "input_failed"
        counters["swings"] += 1
        total_swings = base_swings + counters["swings"]
        if total_swings == 1 or total_swings % 10 == 0:
            runtime.log(f"自动砍树已挥斧 {total_swings} 次。")
        if auto_eat and food_vision is not None and food_vision.ready and not runtime.stopped:
            ok_mid, eats_mid, reason_mid = ensure_stamina(
                runtime,
                food_vision,
                auto_eat=auto_eat,
                task_label="自动砍树",
            )
            counters["eats"] += eats_mid
            if not ok_mid:
                return False, reason_mid

    if auto_pickup and detector is not None and detector.ready:
        for _ in range(max_pickups_per_spot):
            if runtime.stopped:
                return False, "manual_stop"
            frame = runtime.capture()
            hit = detector.detect(frame, runtime=runtime)
            if hit is None:
                break
            if runtime.stopped:
                return False, "manual_stop"
            if runtime.press_key("interact", post_delay=pickup_cooldown_sec):
                counters["pickups"] += 1
                total_pickups = base_pickups + counters["pickups"]
                if total_pickups == 1 or total_pickups % 10 == 0:
                    runtime.log(f"自动砍树已拾取掉落物 {total_pickups} 次（{hit.label}）。")
            else:
                break

    return True, None


def run_auto_chop_loop(
    runtime: Runtime,
    *,
    rows: int = DEFAULT_ROWS,
    cols: int = DEFAULT_COLS,
    step_ms: int = DEFAULT_STEP_MS,
    row_step_ms: int = DEFAULT_ROW_STEP_MS,
    direction: str = DEFAULT_DIRECTION,
    swings_per_spot: int = DEFAULT_SWINGS_PER_SPOT,
    swing_interval_ms: int = DEFAULT_SWING_INTERVAL_MS,
    auto_pickup: bool = True,
    auto_eat: bool = True,
    slow_walk: bool = False,
    pickup_cooldown_ms: int = DEFAULT_PICKUP_COOLDOWN_MS,
    max_pickups_per_spot: int = DEFAULT_MAX_PICKUPS_PER_SPOT,
    food_vision: FoodVision | None = None,
    detector: PickupDetector | None = None,
) -> AutoChopResult:
    """Sweep a `rows x cols` rectangular grove in a snake pattern, chop trees, and pick up wood."""
    fv = FoodVision() if food_vision is None else food_vision
    det = _build_pickup_detector() if (detector is None and auto_pickup) else detector
    shift_direction = "left" if str(direction).strip().lower() == "left" else "right"
    shift_key = "left" if shift_direction == "left" else "right"
    adapter = runtime._foreground_input()
    spots_visited = 0
    counters = {"swings": 0, "pickups": 0, "eats": 0}
    stop_reason = "completed"

    runtime.log(
        f"自动砍树（固定网格模式）已启动：{rows} 列 × {cols} 点，"
        f"每点挥斧 {swings_per_spot} 次，行进={step_ms}ms / 换行={row_step_ms}ms，"
        f"方向={'向左换行' if shift_direction == 'left' else '向右换行'}。"
    )

    try:
        spots_visited, stop_reason = sweep_rectangle(
            runtime,
            adapter,
            rows=rows,
            cols=cols,
            step_sec=step_ms / 1000.0,
            row_step_sec=row_step_ms / 1000.0,
            shift_key=shift_key,
            slow_walk=slow_walk,
            on_cell=lambda: _chop_spot(
                runtime,
                fv,
                det,
                swings_per_spot=swings_per_spot,
                swing_interval_sec=swing_interval_ms / 1000.0,
                auto_pickup=auto_pickup,
                auto_eat=auto_eat,
                pickup_cooldown_sec=pickup_cooldown_ms / 1000.0,
                max_pickups_per_spot=max_pickups_per_spot,
                counters=counters,
            ),
        )
    except TaskStopped:
        stop_reason = "manual_stop"
    finally:
        adapter.release()

    swings = counters["swings"]
    pickups = counters["pickups"]
    eats = counters["eats"]
    if stop_reason == "manual_stop":
        runtime.log(
            f"自动砍树已停止（巡检 {spots_visited} 点，挥斧 {swings} 次，拾取 {pickups} 次，进食 {eats} 次）。"
        )
    elif stop_reason in _STAMINA_STOP_REASONS:
        runtime.log(
            f"自动砍树因体力/食物原因安全结束（{stop_reason}，巡检 {spots_visited} 点，挥斧 {swings} 次，拾取 {pickups} 次）。"
        )
    else:
        runtime.log(
            f"自动砍树完成：共巡检 {spots_visited} 点，挥斧 {swings} 次，拾取 {pickups} 次，进食 {eats} 次。"
        )

    return AutoChopResult(
        succeeded=stop_reason in {"completed", "manual_stop"},
        spots_visited=spots_visited,
        swings=swings,
        pickups=pickups,
        eats=eats,
        stop_reason=stop_reason,
    )


def run_planet_map_chop(
    runtime: Runtime,
    *,
    step_ms: int = DEFAULT_STEP_MS,
    row_step_ms: int = DEFAULT_ROW_STEP_MS,
    swings_per_spot: int = DEFAULT_SWINGS_PER_SPOT,
    swing_interval_ms: int = DEFAULT_SWING_INTERVAL_MS,
    auto_pickup: bool = True,
    auto_eat: bool = True,
    slow_walk: bool = False,
    pickup_cooldown_ms: int = DEFAULT_PICKUP_COOLDOWN_MS,
    max_pickups_per_spot: int = DEFAULT_MAX_PICKUPS_PER_SPOT,
    px_per_spot: float = DEFAULT_PX_PER_SPOT,
    food_vision: FoodVision | None = None,
    detector: PickupDetector | None = None,
) -> AutoChopResult:
    """Navigate across all enabled `chop` zones in `config/planet_map.json` and chop each grove."""
    map_data = load_planet_map(ROOT / "config")
    if map_data is None:
        runtime.log("未找到 config/planet_map.json 或全景图，请先运行「扫描星球全图」或在「星球路线」工作台导入并保存。")
        return AutoChopResult(
            succeeded=False,
            spots_visited=0,
            swings=0,
            pickups=0,
            eats=0,
            stop_reason="missing_planet_map",
        )

    chop_zones = [z for z in map_data.zones if z.enabled and z.kind == "chop"]
    if not chop_zones:
        runtime.log("planet_map.json 中没有已启用的「砍树林区」，请在「星球路线」工作台框选后保存。")
        return AutoChopResult(
            succeeded=False,
            spots_visited=0,
            swings=0,
            pickups=0,
            eats=0,
            stop_reason="no_chop_zones",
        )

    fv = FoodVision() if food_vision is None else food_vision
    det = _build_pickup_detector() if (detector is None and auto_pickup) else detector
    adapter = runtime._foreground_input()
    spots_visited = 0
    swings = 0
    pickups = 0
    eats = 0
    zones_visited = 0
    stop_reason = "completed"
    player_name: str | None = None

    try:
        loc0 = locate_player_on_panorama(runtime, map_data.pano_bgr, close_on_finish=True)
        player_name = loc0.get("player_name")
        if not loc0.get("found") or loc0.get("xy") is None:
            runtime.log("无法将当前大地图定位配准到全景图，请确认视角未极端缩放或重新扫描全图。")
            return AutoChopResult(
                succeeded=False,
                spots_visited=0,
                swings=0,
                pickups=0,
                eats=0,
                stop_reason=str(loc0.get("reason") or "locate_failed"),
            )

        cur_xy: tuple[float, float] = loc0["xy"]
        ordered = order_zones_nearest(chop_zones, cur_xy)
        runtime.log(f"自动砍树（地图标注模式）已启动：共 {len(ordered)} 片林区。")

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
                runtime.log(f"未能到达「{zone.name}」，跳过该林区继续下一片。")
                continue

            player_name = orient_north(runtime, map_data.pano_bgr, player_name)
            zone_rows = max(1, min(10, int(round(zone.w / max(12.0, px_per_spot)))))
            zone_cols = max(1, min(10, int(round(zone.h / max(12.0, px_per_spot)))))
            runtime.log(f"进入「{zone.name}」开始砍伐（估算 {zone_rows}×{zone_cols} 点）...")

            zone_counters = {"swings": 0, "pickups": 0, "eats": 0}
            zs, z_reason = sweep_rectangle(
                runtime,
                adapter,
                rows=zone_rows,
                cols=zone_cols,
                step_sec=step_ms / 1000.0,
                row_step_sec=row_step_ms / 1000.0,
                shift_key="right",
                slow_walk=slow_walk,
                on_cell=lambda bs=swings, bp=pickups, c=zone_counters: _chop_spot(
                    runtime,
                    fv,
                    det,
                    swings_per_spot=swings_per_spot,
                    swing_interval_sec=swing_interval_ms / 1000.0,
                    auto_pickup=auto_pickup,
                    auto_eat=auto_eat,
                    pickup_cooldown_sec=pickup_cooldown_ms / 1000.0,
                    max_pickups_per_spot=max_pickups_per_spot,
                    counters=c,
                    base_swings=bs,
                    base_pickups=bp,
                ),
            )
            spots_visited += zs
            swings += zone_counters["swings"]
            pickups += zone_counters["pickups"]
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
            f"自动砍树已停止（已巡检 {zones_visited} 片林区 / {spots_visited} 点，挥斧 {swings} 次，拾取 {pickups} 次，进食 {eats} 次）。"
        )
    elif stop_reason in _STAMINA_STOP_REASONS:
        runtime.log(
            f"自动砍树因体力/食物原因安全结束（{stop_reason}，已巡检 {zones_visited} 片林区 / {spots_visited} 点，挥斧 {swings} 次，拾取 {pickups} 次）。"
        )
    else:
        runtime.log(
            f"自动砍树完成：共巡检 {zones_visited} 片林区 / {spots_visited} 点，挥斧 {swings} 次，拾取 {pickups} 次，进食 {eats} 次。"
        )

    return AutoChopResult(
        succeeded=stop_reason in {"completed", "manual_stop"},
        spots_visited=spots_visited,
        swings=swings,
        pickups=pickups,
        eats=eats,
        stop_reason=stop_reason,
        zones_visited=zones_visited,
    )


@agent_action("maapetit.auto_chop")
class AutoChopAction(CustomAction):
    """Auto-chop task supporting both planet-map routing and fixed grid sweep."""

    def run(self, context, argv):
        params = parse_custom_param(getattr(argv, "custom_action_param", None), "自动砍树参数")
        mode = str(params.get("mode", DEFAULT_MODE) or DEFAULT_MODE).strip().lower()
        step_ms = parse_int(params.get("step_ms"), DEFAULT_STEP_MS, 100, 2500)
        row_step_ms = parse_int(params.get("row_step_ms"), DEFAULT_ROW_STEP_MS, 100, 2500)
        swings_per_spot = parse_int(params.get("swings_per_spot"), DEFAULT_SWINGS_PER_SPOT, 1, 10)
        swing_interval_ms = parse_int(
            params.get("swing_interval_ms"), DEFAULT_SWING_INTERVAL_MS, 200, 2000
        )
        auto_pickup = parse_bool(params.get("auto_pickup"), True)
        auto_eat = parse_bool(params.get("auto_eat"), True)
        slow_walk = parse_bool(params.get("slow_walk"), False)
        pickup_cooldown_ms = parse_int(
            params.get("pickup_cooldown_ms"), DEFAULT_PICKUP_COOLDOWN_MS, 100, 1500
        )
        max_pickups_per_spot = parse_int(
            params.get("max_pickups_per_spot"), DEFAULT_MAX_PICKUPS_PER_SPOT, 1, 15
        )

        runtime = Runtime(context)
        if mode == "grid":
            rows = parse_int(params.get("rows"), DEFAULT_ROWS, 1, 30)
            cols = parse_int(params.get("cols"), DEFAULT_COLS, 1, 30)
            direction = str(params.get("direction", DEFAULT_DIRECTION) or DEFAULT_DIRECTION).strip().lower()
            if direction not in {"left", "right"}:
                direction = DEFAULT_DIRECTION
            result = run_auto_chop_loop(
                runtime,
                rows=rows,
                cols=cols,
                step_ms=step_ms,
                row_step_ms=row_step_ms,
                direction=direction,
                swings_per_spot=swings_per_spot,
                swing_interval_ms=swing_interval_ms,
                auto_pickup=auto_pickup,
                auto_eat=auto_eat,
                slow_walk=slow_walk,
                pickup_cooldown_ms=pickup_cooldown_ms,
                max_pickups_per_spot=max_pickups_per_spot,
            )
        else:
            px_per_spot = float(parse_int(params.get("px_per_spot"), int(DEFAULT_PX_PER_SPOT), 15, 100))
            result = run_planet_map_chop(
                runtime,
                step_ms=step_ms,
                row_step_ms=row_step_ms,
                swings_per_spot=swings_per_spot,
                swing_interval_ms=swing_interval_ms,
                auto_pickup=auto_pickup,
                auto_eat=auto_eat,
                slow_walk=slow_walk,
                pickup_cooldown_ms=pickup_cooldown_ms,
                max_pickups_per_spot=max_pickups_per_spot,
                px_per_spot=px_per_spot,
            )

        from telemetry import record_task_metrics

        record_task_metrics(
            mode=mode,
            zones_visited=result.zones_visited,
            spots_visited=result.spots_visited,
            swings=result.swings,
            pickups=result.pickups,
            eats=result.eats,
            stop_reason=result.stop_reason,
        )
        return result.succeeded
