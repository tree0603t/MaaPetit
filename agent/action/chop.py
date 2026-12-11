"""Auto-chop task for 《星布谷地》(Petit Planet), supporting both:
1. `planet_map` mode: navigates across all enabled `chop` zones in `config/planet_map.json`
   using live M-map registration and optional user waypoints, chopping & picking up wood.
2. `grid` mode: sweeps a single fixed-camera `rows x cols` rectangular grove from the current spot.
"""
from __future__ import annotations

from dataclasses import dataclass
import json
import time

import cv2
import numpy as np

from maa.custom_action import CustomAction

from action.farming_common import (
    ensure_stamina,
    order_zones_nearest,
    parse_bool,
    parse_int,
    sweep_rectangle,
)
from client_config import parse_custom_param
from daily.exploration import PICKUP_LABEL_HARVEST, PICKUP_LABEL_PICK, PickupDetector
from daily.runtime import ROOT, Runtime
from food_vision import FoodVision
from daily.clock import server_day_key
from tree_vision import AxeHud, TreeDetectorAI, bag_full_hit, pick_nearest_tree, wood_feed_hit
from navigation.planet_map import (
    PlanetZone,
    load_planet_map,
    locate_player_on_panorama,
    navigate_to_panorama_point,
    select_waypoint_route,
    turn_camera_deg,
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


# ---------------------------------------------------------------------------
# Bump-and-chop: no tree recognition needed. Trees vary wildly (flowering, pine, fruit,
# cactus) and give no on-screen prompt, so inside a grove we walk forward until the world
# stops moving (blocked by something), swing, and treat a resulting [F] drop as proof that
# it was a tree. No drop -> back off and try another heading.
# ---------------------------------------------------------------------------
BLOCKED_MOTION_THRESHOLD = 1.6
BLOCKED_STILL_TICKS = 3
WALK_TICK_SEC = 0.2


def _world_motion(prev_bgr, cur_bgr) -> float:
    """Mean frame difference of the scenery, ignoring the character who keeps animating in place."""
    if prev_bgr is None or cur_bgr is None or prev_bgr.shape != cur_bgr.shape:
        return 999.0
    h, w = prev_bgr.shape[:2]
    y0, y1, x0, x1 = int(h * 0.12), int(h * 0.88), int(w * 0.06), int(w * 0.94)
    a = cv2.cvtColor(cv2.resize(prev_bgr[y0:y1, x0:x1], None, fx=0.25, fy=0.25), cv2.COLOR_BGR2GRAY)
    b = cv2.cvtColor(cv2.resize(cur_bgr[y0:y1, x0:x1], None, fx=0.25, fy=0.25), cv2.COLOR_BGR2GRAY)
    diff = cv2.absdiff(a, b).astype(np.float32)
    mask = np.ones_like(diff, dtype=bool)
    ch, cw = diff.shape
    # Character sits around the horizontal centre, from the upper third down to the bottom edge.
    mask[int(ch * 0.22) :, int(cw * 0.36) : int(cw * 0.64)] = False
    return float(diff[mask].mean())


def _walk_until_blocked(runtime: Runtime, adapter, *, max_sec: float, slow_walk: bool) -> bool:
    """Hold forward until the scenery stops moving (blocked) or `max_sec` passes."""
    slow_binding = adapter.bindings.get("slow_walk") if slow_walk else None
    prev = runtime.capture()
    still = 0
    elapsed = 0.0
    blocked = False
    if slow_binding is not None:
        adapter._down(slow_binding)
    adapter.key_down("forward")
    try:
        while elapsed < max_sec and not runtime.stopped:
            adapter.wait(WALK_TICK_SEC)
            elapsed += WALK_TICK_SEC
            cur = runtime.capture()
            if _world_motion(prev, cur) < BLOCKED_MOTION_THRESHOLD:
                still += 1
                if still >= BLOCKED_STILL_TICKS and elapsed >= 0.6:
                    blocked = True
                    break
            else:
                still = 0
            prev = cur
    finally:
        adapter.key_up("forward")
        if slow_binding is not None:
            adapter._up(slow_binding)
    runtime.sleep(0.1)
    return blocked


def _collect_drops(runtime: Runtime, detector, *, cooldown_sec: float, max_pickups: int) -> int:
    if detector is None or not detector.ready:
        return 0
    picked = 0
    for _ in range(max_pickups):
        if runtime.stopped:
            break
        if detector.detect(runtime.capture(), runtime=runtime) is None:
            break
        if not runtime.press_key("interact", post_delay=cooldown_sec):
            break
        picked += 1
    return picked


# Rough yaw per screen pixel (~77 deg horizontal FOV over 1280 px); every aim step re-detects,
# so an error here only costs one more correction.
AIM_DEG_PER_PX = 0.06
AIM_CENTRE_TOLERANCE_PX = 70
# A tree counts as "in reach" once its box is tall and straddles the screen centre.
CLOSE_MIN_HEIGHT_FRAC = 0.55
CLOSE_MIN_BOTTOM_FRAC = 0.70
APPROACH_TICK_SEC = 0.25
SWINGS_PER_TREE = 3
CHOP_MEMORY_FILE = ROOT / "config" / "chop_memory.json"


# ----------------------------------------------------------------------------- memory
def _load_chop_memory() -> dict:
    try:
        data = json.loads(CHOP_MEMORY_FILE.read_text(encoding="utf-8"))
        return data if isinstance(data, dict) else {}
    except (OSError, ValueError):
        return {}


def zone_done_today(zone_id: str) -> bool:
    day = _load_chop_memory().get(server_day_key(), {})
    return bool(day.get(zone_id, {}).get("done"))


def record_zone_result(zone_id: str, *, trees: int, done: bool) -> None:
    today = server_day_key()
    mem = _load_chop_memory()
    mem = {today: mem.get(today, {})}  # keep only today's record; it refreshes at 06:00
    entry = mem[today].setdefault(zone_id, {"trees": 0, "done": False})
    entry["trees"] = int(entry.get("trees", 0)) + int(trees)
    entry["done"] = bool(entry.get("done")) or done
    try:
        CHOP_MEMORY_FILE.parent.mkdir(parents=True, exist_ok=True)
        CHOP_MEMORY_FILE.write_text(json.dumps(mem, ensure_ascii=False, indent=2), encoding="utf-8")
    except OSError:
        pass


# ----------------------------------------------------------------------------- axe
def ensure_axe_equipped(runtime: Runtime, adapter, hud: AxeHud) -> bool:
    """Make sure the axe is in hand; switch via the Tab wheel using the user's recorded axe icon."""
    if not hud.ready:
        return True
    for _ in range(2):
        if hud.is_axe_equipped(runtime.capture()):
            return True
        runtime.sleep(0.4)  # mid-swing frames hide the glyph; look twice before switching
    if not hud.wheel_ready:
        runtime.log("当前手上不是斧头，且尚未录入工具轮盘中的斧头图标（resource/image/chop/wheel_axe_icon.png），请手动切换为斧头。")
        return False

    from fishing_vision import _resolve_tool_ring_vk
    from navigation.controller import relative_camera

    tool_vk = _resolve_tool_ring_vk(runtime)
    centre = (640, 360)
    for attempt in range(3):
        if runtime.stopped:
            return False
        adapter.check()
        held = False
        slot = None
        try:
            if adapter.controller.post_key_down(tool_vk).wait().succeeded:
                adapter.held.add(tool_vk)
                held = True
            runtime.sleep(0.32)
            slot = hud.find_wheel_axe(runtime.capture())
            if slot is None:
                runtime.sleep(0.22)
                slot = hud.find_wheel_axe(runtime.capture())
            if slot is not None:
                vx, vy = slot[0] - centre[0], slot[1] - centre[1]
                relative_camera(runtime.controller, int(vx), int(vy))
                runtime.sleep(0.15)
                runtime.move(*slot)
                runtime.sleep(0.15)
        finally:
            if held:
                adapter.release_key(tool_vk)
        runtime.sleep(0.45)
        frame = runtime.capture()
        if slot is not None and hud.find_wheel_axe(frame) is not None:
            # Toggle-style wheel stayed open after release: click the slot directly.
            runtime.click(int(slot[0]), int(slot[1]), post_delay=0.45)
            frame = runtime.capture()
        if hud.is_axe_equipped(frame):
            runtime.log("已通过工具轮盘自动切换为斧头。")
            return True
        runtime.sleep(0.25)
    runtime.log("未能自动切换为斧头，请确认工具轮盘中的斧头图标与录入的一致，或手动切换后重试。")
    return False


# ----------------------------------------------------------------------------- targeting
def _find_target(runtime: Runtime, tree_det: TreeDetectorAI):
    frame = runtime.capture()
    return pick_nearest_tree(tree_det.detect(frame), frame=frame)


def _is_close(t) -> bool:
    return t.h >= CLOSE_MIN_HEIGHT_FRAC * 720 and t.bottom >= CLOSE_MIN_BOTTOM_FRAC * 720 and t.x <= 640 <= t.x + t.w


def _aim_at_nearest_tree(runtime: Runtime, tree_det: TreeDetectorAI, *, scan_turns: int = 5) -> bool:
    """Centre the nearest unchopped tree; scan in 60 deg steps when none is visible."""
    for scan in range(scan_turns + 1):
        if runtime.stopped:
            return False
        target = _find_target(runtime, tree_det)
        if target is not None:
            for _ in range(3):
                dx = target.cx - 640.0
                if abs(dx) <= AIM_CENTRE_TOLERANCE_PX:
                    break
                turn_camera_deg(runtime, dx * AIM_DEG_PER_PX)
                nxt = _find_target(runtime, tree_det)
                if nxt is None:
                    break
                target = nxt
            return True
        if scan < scan_turns:
            turn_camera_deg(runtime, 60.0)
    return False


def _approach_tree(runtime: Runtime, adapter, tree_det: TreeDetectorAI, *, slow_walk: bool, max_sec: float = 6.0) -> str:
    """Walk toward the centred tree, steering as we go. Returns close / blocked / lost / timeout."""
    target = _find_target(runtime, tree_det)
    if target is not None and _is_close(target):
        return "close"
    slow_binding = adapter.bindings.get("slow_walk") if slow_walk else None
    prev = runtime.capture()
    still = lost = 0
    elapsed = 0.0
    result = "timeout"
    if slow_binding is not None:
        adapter._down(slow_binding)
    adapter.key_down("forward")
    try:
        while elapsed < max_sec and not runtime.stopped:
            adapter.wait(APPROACH_TICK_SEC)
            elapsed += APPROACH_TICK_SEC
            cur = runtime.capture()
            target = pick_nearest_tree(tree_det.detect(cur), frame=cur)
            if target is None:
                lost += 1
                if lost >= 3:
                    result = "lost"
                    break
            else:
                lost = 0
                if _is_close(target):
                    result = "close"
                    break
                dx = target.cx - 640.0
                if abs(dx) > 110:
                    turn_camera_deg(runtime, dx * AIM_DEG_PER_PX * 0.6)
            if _world_motion(prev, cur) < BLOCKED_MOTION_THRESHOLD:
                still += 1
                if still >= BLOCKED_STILL_TICKS and elapsed >= 0.75:
                    result = "blocked"
                    break
            else:
                still = 0
            prev = cur
    finally:
        adapter.key_up("forward")
        if slow_binding is not None:
            adapter._up(slow_binding)
    runtime.sleep(0.1)
    return result


def _swing_and_check(runtime: Runtime, swing_interval_sec: float) -> str | None:
    if not runtime.press_key("primary_action", post_delay=swing_interval_sec):
        return None
    got = wood_feed_hit(runtime)
    if got is None:
        runtime.sleep(0.35)
        got = wood_feed_hit(runtime)
    return got


def _chop_tree(runtime: Runtime, *, swing_interval_sec: float, counters: dict[str, int], swings: int = SWINGS_PER_TREE) -> str:
    """Probe with one swing; continue to SWINGS_PER_TREE only if wood drops. Returns chopped / spent."""
    first = _swing_and_check(runtime, swing_interval_sec)
    counters["swings"] += 1
    if first is None:
        # One more probe: the drop toast can lag behind the swing animation.
        first = _swing_and_check(runtime, swing_interval_sec)
        counters["swings"] += 1
        if first is None:
            return "spent"
    for _ in range(max(0, swings - 1)):
        if runtime.stopped:
            break
        runtime.press_key("primary_action", post_delay=swing_interval_sec)
        counters["swings"] += 1
    return "chopped"


# ----------------------------------------------------------------------------- grove loop
def _chop_zone(
    runtime: Runtime,
    adapter,
    food_vision,
    pickup_det,
    zone: PlanetZone,
    pano_bgr,
    *,
    player_name: str | None,
    swing_interval_sec: float,
    swings_per_tree: int,
    auto_eat: bool,
    slow_walk: bool,
    pickup_cooldown_sec: float,
    max_pickups_per_spot: int,
    time_budget_sec: float,
    counters: dict[str, int],
    tree_det: TreeDetectorAI,
    axe_hud: AxeHud,
) -> tuple[str, str | None, bool]:
    """Chop every unchopped tree of one grove. Returns (stop_reason, player_name, grove_exhausted)."""
    deadline = time.monotonic() + time_budget_sec
    spent_in_row = 0
    empty_scans = 0
    trees_since_check = 0
    turn_sign = 1

    while time.monotonic() < deadline:
        if runtime.stopped:
            return "manual_stop", player_name, False
        ok, eats, reason = ensure_stamina(runtime, food_vision, auto_eat=auto_eat, task_label="自动砍树")
        counters["eats"] += eats
        if not ok:
            return reason or "low_stamina", player_name, False
        if not ensure_axe_equipped(runtime, adapter, axe_hud):
            return "no_axe", player_name, False

        if not _aim_at_nearest_tree(runtime, tree_det):
            empty_scans += 1
            if empty_scans >= 2:
                runtime.log(f"「{zone.name}」周围已找不到未砍过的树。")
                return "completed", player_name, True
            runtime.log("附近没有未砍过的树，返回林区中心再找一圈。")
            ok_nav, player_name = navigate_to_panorama_point(runtime, adapter, pano_bgr, zone.center, player_name=player_name)
            if not ok_nav:
                return "left_zone", player_name, False
            continue
        empty_scans = 0

        approach = _approach_tree(runtime, adapter, tree_det, slow_walk=slow_walk)
        # Blocked before the tree is in reach = an obstacle (rock, fence, bush): sidestep and retry.
        detours = 0
        while approach == "blocked" and detours < 2 and not runtime.stopped:
            target = _find_target(runtime, tree_det)
            if target is not None and _is_close(target):
                break
            detours += 1
            side = "left" if (detours + (turn_sign > 0)) % 2 else "right"
            runtime.log(f"前方有障碍物挡住去路，后退并向{'左' if side == 'left' else '右'}绕行（第 {detours} 次）。")
            adapter.hold("backward", 0.4)
            adapter.hold(side, 0.7)
            if not _aim_at_nearest_tree(runtime, tree_det, scan_turns=0):
                approach = "lost"
                break
            approach = _approach_tree(runtime, adapter, tree_det, slow_walk=slow_walk)
        if runtime.stopped:
            return "manual_stop", player_name, False
        counters["spots"] += 1
        if approach == "blocked":
            target = _find_target(runtime, tree_det)
            if target is None or not _is_close(target):
                runtime.log("绕行两次仍被挡住，放弃这棵树。")
                adapter.hold("backward", 0.35)
                turn_camera_deg(runtime, 90.0 * turn_sign)
                turn_sign = -turn_sign
                continue
        if approach in ("lost", "timeout"):
            turn_camera_deg(runtime, 45.0 * turn_sign)
            continue

        outcome = _chop_tree(runtime, swing_interval_sec=swing_interval_sec, counters=counters, swings=swings_per_tree)
        counters["pickups"] += _collect_drops(
            runtime, pickup_det, cooldown_sec=pickup_cooldown_sec, max_pickups=max_pickups_per_spot
        )
        full = bag_full_hit(runtime)
        if full:
            runtime.log(f"检测到提示「{full}」，背包空间不足，停止自动砍树。请清理背包后再运行。")
            return "bag_full", player_name, False
        if outcome == "chopped":
            counters["trees"] += 1
            trees_since_check += 1
            spent_in_row = 0
            runtime.log(f"砍完第 {counters['trees']} 棵树（{zone.name}）。")
        else:
            spent_in_row += 1
            runtime.log("这棵树挥斧后没有掉碎木/树胶，判定今天已砍过，换下一棵。")
            if spent_in_row >= 5:
                runtime.log(f"「{zone.name}」连续 5 棵都已砍过，判定本片林区今天已砍完。")
                return "completed", player_name, True

        # Step back and look away so the next pick is a different tree.
        adapter.hold("backward", 0.35)
        turn_camera_deg(runtime, 110.0 * turn_sign)
        turn_sign = -turn_sign

        if trees_since_check >= 4:
            trees_since_check = 0
            loc = locate_player_on_panorama(runtime, pano_bgr, player_name=player_name, close_on_finish=True)
            player_name = loc.get("player_name") or player_name
            xy = loc.get("xy")
            margin = 40.0
            if xy is None or not (
                zone.x - margin <= xy[0] <= zone.x + zone.w + margin
                and zone.y - margin <= xy[1] <= zone.y + zone.h + margin
            ):
                runtime.log(f"已离开「{zone.name}」，返回林区中心。")
                ok_nav, player_name = navigate_to_panorama_point(
                    runtime, adapter, pano_bgr, zone.center, player_name=player_name
                )
                if not ok_nav:
                    return "left_zone", player_name, False

    runtime.log(f"「{zone.name}」达到本片时间上限，转去下一片林区。")
    return "completed", player_name, False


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
    tree_det = TreeDetectorAI()
    axe_hud = AxeHud()
    if not tree_det.ready:
        adapter.release()
        runtime.log("未找到树木识别模型 resource/model/tree/tree_det.onnx，无法自动砍树。")
        return AutoChopResult(succeeded=False, spots_visited=0, swings=0, pickups=0, eats=0, stop_reason="missing_tree_model")
    runtime.log(
        f"已加载树木识别模型（{tree_det.backend}）；"
        + ("已录入斧头图标，可自动切换斧头。" if axe_hud.wheel_ready else "未录入斧头图标，手上不是斧头时会提示手动切换。")
    )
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
        skipped = [z for z in chop_zones if zone_done_today(z.id)]
        if skipped:
            runtime.log("今天已砍完、跳过的林区：" + "、".join(z.name for z in skipped) + "（每天 06:00 刷新）。")
        pending = [z for z in chop_zones if z not in skipped]
        if not pending:
            runtime.log("所有林区今天都已砍完。")
        ordered = order_zones_nearest(pending, cur_xy)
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

            area_spots = max(1.0, (zone.w * zone.h) / max(144.0, px_per_spot * px_per_spot))
            budget = max(60.0, min(420.0, area_spots * 15.0))
            runtime.log(f"进入「{zone.name}」开始寻找未砍过的树（本片最多 {budget:.0f} 秒）...")
            zone_counters = {"swings": 0, "pickups": 0, "eats": 0, "spots": 0, "trees": 0}
            z_reason, player_name, exhausted = _chop_zone(
                runtime,
                adapter,
                fv,
                det,
                zone,
                map_data.pano_bgr,
                player_name=player_name,
                swing_interval_sec=swing_interval_ms / 1000.0,
                swings_per_tree=swings_per_spot,
                auto_eat=auto_eat,
                slow_walk=slow_walk,
                pickup_cooldown_sec=pickup_cooldown_ms / 1000.0,
                max_pickups_per_spot=max_pickups_per_spot,
                time_budget_sec=budget,
                counters=zone_counters,
                tree_det=tree_det,
                axe_hud=axe_hud,
            )
            record_zone_result(zone.id, trees=zone_counters["trees"], done=exhausted)
            runtime.log(f"「{zone.name}」结束：砍完 {zone_counters['trees']} 棵树，挥斧 {zone_counters['swings']} 次。")
            spots_visited += zone_counters["spots"]
            swings += zone_counters["swings"]
            pickups += zone_counters["pickups"]
            eats += zone_counters["eats"]
            zones_visited += 1
            cur_xy = zone.center
            if z_reason in ("manual_stop", "no_axe", "bag_full") or z_reason in _STAMINA_STOP_REASONS:
                stop_reason = z_reason
                break
    except TaskStopped:
        stop_reason = "manual_stop"
    finally:
        adapter.release()
        tree_det.close()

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
