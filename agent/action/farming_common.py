"""Shared helpers for grid sweeping, planet-map zone routing, and stamina checks."""
from __future__ import annotations

import math
from typing import Callable

from daily.runtime import Runtime
from food_vision import FoodVision, perform_safe_eat
from navigation.controller import relative_camera
from navigation.map_return import YAW_PX_PER_DEG, _shortest_signed_angle_deg
from navigation.planet_map import PlanetZone, locate_player_on_panorama


SETTLE_DELAY_SEC = 0.12


def parse_int(value: object, default: int, lo: int, hi: int) -> int:
    """Parse a bounded integer option value safely."""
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


def parse_bool(value: object, default: bool) -> bool:
    """Parse a boolean option value from bool, numeric, or string representations."""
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


def orient_north(runtime: Runtime, pano_bgr, player_name: str | None) -> str | None:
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


def order_zones_nearest(zones: list[PlanetZone], start_xy: tuple[float, float]) -> list[PlanetZone]:
    """Order zones greedily by Euclidean distance from `start_xy` to each zone center."""
    cur_xy = start_xy
    remaining = list(zones)
    ordered: list[PlanetZone] = []
    while remaining:
        nxt = min(remaining, key=lambda z: math.hypot(z.center[0] - cur_xy[0], z.center[1] - cur_xy[1]))
        remaining.remove(nxt)
        ordered.append(nxt)
        cur_xy = nxt.center
    return ordered


def step_move(
    runtime: Runtime,
    adapter,
    move_key: str,
    duration_sec: float,
    *,
    slow_walk: bool,
) -> None:
    """Step in `move_key` direction for `duration_sec`, optionally holding `slow_walk`."""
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


def sweep_rectangle(
    runtime: Runtime,
    adapter,
    *,
    rows: int,
    cols: int,
    step_sec: float,
    row_step_sec: float,
    shift_key: str,
    slow_walk: bool,
    on_cell: Callable[[], tuple[bool, str | None]],
) -> tuple[int, str]:
    """Run a fixed-camera snake sweep across `rows` strips of `cols` cells."""
    cells_visited = 0
    stop_reason = "completed"

    for row_idx in range(rows):
        if runtime.stopped:
            stop_reason = "manual_stop"
            break
        sweep_key = "forward" if (row_idx % 2 == 0) else "backward"

        ok, reason = on_cell()
        cells_visited += 1
        if not ok:
            stop_reason = reason or "manual_stop"
            break

        for _col_idx in range(1, cols):
            if runtime.stopped:
                stop_reason = "manual_stop"
                break
            step_move(runtime, adapter, sweep_key, step_sec, slow_walk=slow_walk)
            if runtime.stopped:
                stop_reason = "manual_stop"
                break
            ok, reason = on_cell()
            cells_visited += 1
            if not ok:
                stop_reason = reason or "manual_stop"
                break

        if stop_reason != "completed" or runtime.stopped:
            if stop_reason == "completed":
                stop_reason = "manual_stop"
            break

        if row_idx < rows - 1:
            step_move(runtime, adapter, shift_key, row_step_sec, slow_walk=slow_walk)

    if runtime.stopped and stop_reason == "completed":
        stop_reason = "manual_stop"
    return cells_visited, stop_reason


def ensure_stamina(
    runtime: Runtime,
    food_vision: FoodVision | None,
    *,
    auto_eat: bool,
    task_label: str,
) -> tuple[bool, int, str | None]:
    """Ensure the player has enough stamina; auto-eat via `[Z]` if needed and permitted."""
    if food_vision is None or not food_vision.ready:
        return True, 0, None

    frame = runtime.capture()
    status = food_vision.inspect(frame)
    if not status.hunger_zero and not status.low_stamina_toast:
        return True, 0, None

    if not auto_eat:
        runtime.log(f"{task_label}检测到体力不足，未开启自动进食，任务已安全停止。")
        return False, 0, "low_stamina"

    if status.hud_visible and not status.food_configured:
        runtime.log(f"{task_label}检测到体力不足且便携食物槽 [Z] 为空，任务已安全停止。")
        return False, 0, "no_food"

    recovered, eats, _ = perform_safe_eat(runtime, food_vision, frame, max_attempts=2)
    if recovered:
        runtime.log(f"{task_label}检测到体力不足，已自动进食补充（+{eats}）。")
        return True, eats, None

    runtime.log(f"{task_label}自动进食未能恢复体力，任务已安全停止。")
    return False, eats, "eat_failed"
