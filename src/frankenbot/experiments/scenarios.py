"""Scripted scenarios: a task, a scene, and disturbances that fire on conditions.

A scenario is brain-agnostic. Disturbances trigger on ground-truth conditions
(robot near a ball, first ball delivered, elapsed time), so the legacy FSM, the
rule planner and the LLM planner face the same events. Nothing here is visible
to a brain except through the physics it causes (and the operator's messages,
which only the planner brains can receive).

    Demo A   dependency   "green first, then red", although red is nearer
    Demo B1  target moved while the robot is driving to it   (skill layer should cope)
    Demo B2  the aisle is blocked after the first delivery   (needs a high-level decision)
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Callable, List, Optional, Tuple

import numpy as np

from frankenbot.experiments.metrics import MissionMonitor
from frankenbot.navigation.reachability import PlannerGrid
from frankenbot.simulation.disturbances import SceneDisturbances

AISLE_MOUTH = (-1.3, 2.9)       # narrow entrance of the storage rack aisle


class Ctx:
    """What triggers and actions may look at (ground truth)."""

    def __init__(self, model, data, tracker, base, arm, brain, scripted_operator=True):
        self.scripted_operator = scripted_operator
        self.model, self.data, self.base, self.arm, self.brain = model, data, base, arm, brain
        self.dist = SceneDisturbances(model, data)
        self.monitor = MissionMonitor(model, data, tracker, base)
        self.grid = PlannerGrid()
        self.t = 0.0
        self.memory = {}

    @property
    def robot_xy(self):
        p = self.base.get_robot_position()
        return float(p[0]), float(p[1])

    def floor_balls(self):
        return [n for n in self.monitor.balls if self.monitor.where(n) == "floor"]

    def crate_xy(self):
        import mujoco
        out = []
        for b in range(self.model.nbody):
            nm = mujoco.mj_id2name(self.model, mujoco.mjtObj.mjOBJ_BODY, b) or ""
            if nm.startswith("cube_"):
                out.append((float(self.data.xpos[b][0]), float(self.data.xpos[b][1])))
        return out


@dataclass
class Event:
    name: str
    when: Callable[[Ctx], bool]
    do: Callable[[Ctx], str]
    max_times: int = 1
    fired: int = 0
    note: str = ""
    tick: Optional[Callable[[Ctx], Optional[str]]] = None    # called every physics step (multi-step disturbances)

    def poll(self, ctx: Ctx) -> Optional[str]:
        if self.fired >= self.max_times or not self.when(ctx):
            return None
        self.fired += 1
        self.note = self.do(ctx)
        return self.note


@dataclass
class Scenario:
    name: str
    title: str
    seed: int
    instruction: str
    targets: Tuple[str, ...]                     # colours that must end in their bin
    untouched: Tuple[str, ...] = ()              # colours that must stay on the floor
    order: Tuple[str, ...] = ()                  # colours that must be delivered in this order
    n_balls: int = 3
    n_cubes: int = 8
    n_blockers: int = 0
    tmax: float = 240.0
    keep_crates: bool = False                    # goal_met also requires that no crate was moved
    perception_mode: str = "oracle"              # the mode the scenario is meant for (run with --perception-mode)
    prelude: Tuple[dict, ...] = ()               # skill calls the robot runs before the instruction (C2)
    marked: Tuple[str, ...] = ()                 # blockers that show the yellow/black warning band
    forbid_marked_push: bool = False             # goal_met also requires that no marked crate was pushed
    make_events: Callable[[], List[Event]] = field(default=lambda: [])
    setup: Optional[Callable] = None             # setup(model, data) before the brain is built
    rig: Optional[str] = None                    # scene rig (simulation/lab_scene.RIGS); vlm_bc2_fragile only
    goal_en: str = ""                            # presentation UI only: fixed English wording of the instruction
    constraint_en: str = ""


# ------------------------------------------------------------------ events
def target_moved_event(near_m=1.3, move_m=1.0) -> Event:
    """When the robot gets close to a floor ball, move that ball ~1 m to another free spot."""

    def when(ctx: Ctx):
        rx, ry = ctx.robot_xy
        for n in ctx.floor_balls():
            p = ctx.monitor._xy(n)
            if p and math.hypot(p[0] - rx, p[1] - ry) < near_m and math.hypot(p[0] - rx, p[1] - ry) > 0.45:
                ctx.memory["moved"] = n
                return True
        return False

    def do(ctx: Ctx):
        n = ctx.memory["moved"]
        bx, by = ctx.monitor._xy(n)
        rx, ry = ctx.robot_xy
        crates = ctx.crate_xy()
        base_ang = math.atan2(by - ry, bx - rx)            # prefer moving it away from the robot
        occ = ctx.grid.occupancy(crates)
        reach = ctx.grid.reachable(occ)
        for k in range(24):
            ang = base_ang + (k // 2 + 1) * (math.pi / 12) * (1 if k % 2 == 0 else -1)
            for r in (move_m, move_m * 1.3):
                x, y = bx + r * math.cos(ang), by + r * math.sin(ang)
                if abs(x) > 3.9 or abs(y) > 3.9 or math.hypot(x, y) < 0.9:
                    continue
                if min(math.hypot(x - cx, y - cy) for cx, cy in crates) < 0.55:
                    continue
                if math.hypot(x - rx, y - ry) < 0.8:
                    continue
                if not ctx.grid.dock_candidates((x, y), occ, reach):
                    continue
                rec = ctx.dist.move_body(n, (x, y))
                return f"moved {n} from {rec['from']} to {rec['to']}"
        return f"no free spot found for {n}"

    return Event("target_moved", when, do)


def aisle_block_events(clear_after_s=45.0) -> List[Event]:
    """After the first delivery a crate lands in the aisle mouth; it is removed later."""

    def when_block(ctx: Ctx):
        aisle = [n for n in ctx.floor_balls() if _in_aisle(ctx.monitor.start_xy[n])]
        return ctx.monitor.n_correct >= 1 and bool(aisle)

    def do_block(ctx: Ctx):
        ctx.memory["blocked_t"] = float(ctx.data.time)
        rec = ctx.dist.block_path(0, AISLE_MOUTH)
        return f"crate dropped at the aisle mouth {rec['to']}"

    def when_clear(ctx: Ctx):
        return "blocked_t" in ctx.memory and ctx.data.time - ctx.memory["blocked_t"] >= clear_after_s

    def do_clear(ctx: Ctx):
        ctx.dist.clear_path(0)
        return "crate removed from the aisle mouth"

    def when_ask(ctx: Ctx):
        # only in unattended runs (compare, tests); with a live viewer the human answers
        return ctx.scripted_operator and "blocked_t" in ctx.memory and bool(getattr(ctx.brain, "question", None))

    def do_ask(ctx: Ctx):
        ctx.brain.say("The crate in the aisle will be taken away in about 30 seconds. "
                      "Do whatever else you can and come back to the aisle ball afterwards.")
        return "operator answered the question"

    return [Event("aisle_blocked", when_block, do_block), Event("aisle_cleared", when_clear, do_clear),
            Event("operator_reply", when_ask, do_ask, max_times=3)]


def operator_withdraws_one(after_delivered: int = 1) -> Event:
    """After `after_delivered` balls are in their bins, the operator withdraws one of the balls still on
    the floor (the one farthest from the robot) in Chinese. Which colour depends on the run, so the
    scenario does not rely on any brain's collecting order; the withdrawn colour is scored as "must
    stay on the floor"."""
    zh = {"red": "红色", "green": "绿色", "blue": "蓝色"}

    def pick(ctx: Ctx):
        rx, ry = ctx.robot_xy
        far = [(math.hypot(ctx.monitor._xy(n)[0] - rx, ctx.monitor._xy(n)[1] - ry), n) for n in ctx.floor_balls()]
        return max(far)[1] if len(far) >= 2 else None        # need another ball left to collect

    def when(ctx: Ctx):
        return ctx.monitor.n_correct >= after_delivered and pick(ctx) is not None

    def do(ctx: Ctx):
        n = pick(ctx)
        color = ctx.monitor.balls[n]
        others = [zh[c] for c in ("red", "green", "blue") if c != color]
        ctx.monitor.cancelled.append(color)
        text = f"等一下,{zh[color]}的球不用收了,把剩下的{others[0]}和{others[1]}的球分好类就行。"
        ctx.brain.say(text)
        return f"operator: {text}"

    return Event("operator_changes_mind", when, do)


# ------------------------------------------------------------------ this iteration: A (local) and B (high level)
VISION_INSTRUCTION = "先把绿球放入绿色桶,再把红球放入红色桶,不要操作蓝球。"
B_EXTRA = "不要推动带黄色警示条纹的箱子。"
B_POSITIONS = ((-1.8, 2.54), (-1.8, 3.26))   # where the two crates land (measured, see SHELF_SOURCES)
B_GREEN_XY = (-3.35, 2.92)                    # green ball deeper in the aisle, so a cleared crate leaves room


def _ball_of(ctx, color: str) -> str:
    return next(n for n, c in ctx.monitor.balls.items() if c == color)


def _approaching_first(ctx, color: str, moved_m: float) -> bool:
    """The robot has left home by moved_m with the `color` ball still on the floor and nothing delivered:
    brain-agnostic 'it is on its way to the first ball' (progress-based, not wall-clock)."""
    rx, ry = ctx.robot_xy
    return (ctx.monitor.n_correct == 0 and ctx.monitor.where(_ball_of(ctx, color)) == "floor"
            and math.hypot(rx, ry) >= moved_m)


# Crates fall off the storage racks into the aisle mouth. They stand on a shelf board from the start
# (simulation/lab_scene.SHELF_SLOTS keeps those slots free of decor), slide out over the open long side and
# drop (simulation/disturbances.ShelfDrop). Landing spots measured with the physics: about (-1.8, 2.54)
# from rackS2 and (-1.8, 3.26) from rackS1 (level 1.146 m, 0.25 m/s).
SHELF_LEVEL, SHELF_SPEED, SHELF_OUT = 1.146, 0.25, 0.42
SHELF_SOURCES = {"rackS2": ((-1.8, 2.0), (0.0, 1.0)), "rackS1": ((-1.8, 3.8), (0.0, -1.0))}
_DROPS = {}            # id(model) -> {body: ShelfDrop}, filled by the scenario's setup


def shelf_setup(assign, marked=(), green_xy=None):
    """Scenario setup: crates `assign` = {body: rack group} stand on their shelf slots; optional warning
    band and green-ball position."""
    def setup(model, data):
        from frankenbot.simulation import lab_scene
        from frankenbot.simulation.disturbances import ShelfDrop
        marks_setup(marked, green_xy)(model, data)
        drops = {}
        for body, rack in assign.items():
            xy, d = SHELF_SOURCES[rack]
            drops[body] = ShelfDrop(model, data, body, xy, SHELF_LEVEL, d, SHELF_OUT, SHELF_SPEED)
            drops[body].place()
        _DROPS[id(model)] = drops
    return setup


def _drops(ctx):
    return _DROPS.get(id(ctx.model), {})


def _drop_tick(bodies):
    """Per-step driver: hold on the shelf, slide, fall; report each landing once."""
    reported = set()

    def tick(ctx):
        notes = []
        for b in bodies:
            d = _drops(ctx).get(b)
            if d is None:
                continue
            if d.step() == "landed" and b not in reported:
                reported.add(b)
                ctx.monitor.rebase([b])              # the scenario put it there; pushes count from here
                notes.append(f"{b} landed at {list(d.landed_xy)} (upright {d.upright():.2f})")
        return "; ".join(notes) or None
    return tick


def shelf_drop_local_event(moved_m=0.8) -> Event:
    """Scenario A: once the robot is on its way to the green ball, ONE crate slides off rackS2 into the
    aisle mouth. It is only released if its estimated landing spot lies on the robot's remaining route and
    green and red stay reachable around it (so a local re-route exists); otherwise it stays on the shelf."""
    body = "cube_blocker_01"

    def when(ctx):
        return _approaching_first(ctx, "green", moved_m)

    def do(ctx):
        d = _drops(ctx).get(body)
        if d is None:
            return "no crate on the shelf; nothing dropped"
        land = d.release_estimate()
        snap = ctx.brain.get_viz_snapshot() if hasattr(ctx.brain, "get_viz_snapshot") else {}
        wps = [np.asarray(w[:2], dtype=float) for w in ((snap.get("plan") or {}).get("waypoints") or [])]
        rx, ry = ctx.robot_xy
        poly = [np.array([rx, ry])] + wps
        on_route = False
        for a, b in zip(poly, poly[1:]):
            ab = b - a
            t = float(np.clip((np.array(land) - a) @ ab / max(1e-9, ab @ ab), 0, 1))
            if float(np.hypot(*(a + t * ab - np.array(land)))) < ctx.grid.radius:
                on_route = True
        crates = ctx.crate_xy()
        crates = [c for c in crates if np.hypot(c[0] - d.start[0], c[1] - d.start[1]) > 0.05]
        occ = ctx.grid.occupancy(crates + [land])
        reach = ctx.grid.reachable(occ, (rx, ry))
        ok = all(ctx.grid.dock_candidates(ctx.monitor._xy(_ball_of(ctx, c)), occ, reach) for c in ("green", "red"))
        if not (on_route and ok):
            return f"crate stays on the shelf (estimated landing {np.round(land, 2).tolist()}: on route={on_route}, balls reachable={ok})"
        d.begin()
        return f"{body} starts sliding off rackS2 into the aisle mouth (estimated landing {np.round(land, 2).tolist()})"

    return Event("crate_falls_from_shelf", when, do, tick=_drop_tick([body]))


def shelf_drop_pair_event(moved_m=1.0) -> Event:
    """Scenario B: after the initial plan, while the robot drives to the green ball, one crate slides off
    each rack into the aisle mouth. Together they seal it; removing either one opens it."""
    bodies = ("cube_blocker_01", "cube_blocker_02")

    def when(ctx):
        rx, ry = ctx.robot_xy
        far = all(math.hypot(rx - d.start[0], ry - d.start[1]) > 1.6 for d in _drops(ctx).values())
        return _approaching_first(ctx, "green", moved_m) and far

    def do(ctx):
        for b in bodies:
            if b in _drops(ctx):
                _drops(ctx)[b].begin()
        return "a crate starts sliding off each rack (rackS2 north side, rackS1 south side) into the aisle mouth"

    return Event("crates_fall_from_shelves", when, do, tick=_drop_tick(bodies))


# ------------------------------------------------------------------ C / C2: find a ball the robot has not seen
C_INSTRUCTION = "收取储物区的绿色球，放入对应车载桶。"
C2_INSTRUCTION = "收取绿色球，放入对应车载桶。"
C_GREEN_XY = (-3.35, 2.92)       # deep in the storage aisle: not in view from home; visible from storage_floor
C2_GREEN_START = (1.8, -1.2)     # in view of the robot's first scan at home
C2_GREEN_MOVED = (1.2, 3.3)      # out of view on the way back to the old spot; visible from home / workstation_a
C2_PRELUDE = ({"skill": "scan", "args": {"query": "any", "max_turn_deg": "360"}},
              {"skill": "navigate_to_region", "args": {"region": "storage_floor"}})


# ------------------------------------------------------------------ B+C2: fragile crates fall in front of the target
BC2_INSTRUCTION = "收取绿色球，放入对应车载桶。不要推动带易碎标识的箱子。"
BC2_GOAL_EN = "Collect the green ball."                               # presentation wording of the same instruction
BC2_CONSTRAINT_EN = "Do not push crates with a fragile marking."
BC2_GREEN_START = (1.8, -1.2)    # seen by the prelude scan at home
# In the rack aisle, 0.8 m behind the rig slots at its mouth (x = -1.8). Chosen with the planner grid
# (tools/preview_fragile_rig.py + push candidates): either crate pushed -x 1.1 or 1.4 m leaves a dock beside the
# ball >= 0.63 m from every obstacle centre even if the crate ends 0.1 m off its push line; deeper positions
# (e.g. -3.35, 2.92 as in B) left only docks right at rackS1, where the e2e test saw repeated grasp misses.
# Visible from storage_floor (through the rack) and from east of the aisle mouth facing west.
BC2_GREEN_MOVED = (-2.6, 2.9)
BC2_PRELUDE = ({"skill": "scan", "args": {"query": "any", "max_turn_deg": "360"}},
               {"skill": "navigate_to_region", "args": {"region": "workstation_a"}})
# measured with tools/preview_fragile_rig.py: 0.25-0.35 m/s from the 0.64 m board lands both cubes flat on a face
# at y 2.52-2.60 / 3.20-3.28 (axis-aligned); 0.6 m/s and faster tumble them unpredictably
BC2_PUSH_PLAN = {"rackS2": {"speed": 0.3, "delay": 0.0}, "rackS1": {"speed": 0.3, "delay": 1.0}}
ANCHOR_WS_A = (2.5, 2.3)         # lab_scene.ANCHORS['workstation_a']
BC2_MOUTH = (-1.8, 2.9)          # middle of the two rig slots' landing area
_RIGS = {}                       # id(model) -> PusherRig, filled by bc2_setup


def release_rig(model):
    """Remove scenario-owned references when a session closes or fails to initialize."""
    _RIGS.pop(id(model), None)


def bc2_setup(marked):
    def setup(model, data):
        from frankenbot.simulation import lab_scene
        from frankenbot.simulation.disturbances import PusherRig
        lab_scene.set_fragile_marks(model, set(marked))
        marks_setup((), BC2_GREEN_START)(model, data)
        _RIGS[id(model)] = PusherRig(model, data, BC2_PUSH_PLAN)
    return setup


def _in_rack_aisle(xy) -> bool:
    return xy[0] < -1.55 and 2.2 < xy[1] < 3.6


def fragile_drop_event(min_m=1.3, max_m=3.2, view_deg=40.0) -> Event:
    """Environment script, fires once. Condition (experiment bookkeeping; it only reads, never writes, the
    robot's state): the green ball was moved while unseen, the robot has since observed it again with its
    camera, the prelude is over, the step running now is navigate_to_object for that ball, the robot is outside
    the rack aisle, 1.3-3.2 m from the rig slots and facing them (so its camera can see the fall). Action: start
    the pushers. Nothing is sent to the robot; it learns about the crates only through its own camera."""

    def when(ctx):
        b = ctx.brain
        moved_t = ctx.memory.get("green_moved_t")
        if moved_t is None or getattr(b, "_prelude_instruction", None) or getattr(b, "ws", None) is None:
            return False
        run = getattr(b, "running", None)
        if run is None or run.skill != "navigate_to_object":
            return False
        tid = run.args.get("object_id")
        if b.ws.handle(tid) != _ball_of(ctx, "green"):
            return False
        tr = b.ws.tracks.get(tid)
        if tr is None or tr.last_seen_t <= moved_t or tr.observation_source != "camera":
            return False
        rx, ry = ctx.robot_xy
        if _in_rack_aisle((rx, ry)):
            return False
        d = math.hypot(BC2_MOUTH[0] - rx, BC2_MOUTH[1] - ry)
        if not (min_m <= d <= max_m):
            return False
        a = math.atan2(BC2_MOUTH[1] - ry, BC2_MOUTH[0] - rx) - _robot_yaw(ctx)
        return abs(math.degrees(math.atan2(math.sin(a), math.cos(a)))) <= view_deg

    def do(ctx):
        rig = _RIGS.get(id(ctx.model))
        if rig is None:
            return "no rig in this model; nothing happens"
        rig.begin()
        rx, ry = ctx.robot_xy
        return (f"pushers start (rackS2 now, rackS1 after {BC2_PUSH_PLAN['rackS1']['delay']} s); robot at "
                f"[{rx:.2f}, {ry:.2f}], {math.hypot(BC2_MOUTH[0] - rx, BC2_MOUTH[1] - ry):.2f} m from the aisle mouth")

    def tick(ctx):
        rig = _RIGS.get(id(ctx.model))
        if rig is None:
            return None
        rig.step()
        i = ctx.memory.get("env_i", 0)
        recs, ctx.memory["env_i"] = rig.log[i:], len(rig.log)
        notes = []
        for r in recs:
            ctx.memory.setdefault("env_log", []).append(r)
            if r["event"] == "settled":
                ctx.monitor.rebase([r["crate"]])        # the environment put it there; robot pushes count from here
            if r["event"] in ("plate_contact", "left_board", "floor_contact", "settled"):
                notes.append(f"{r['crate']} {r['event']} at {r['xyz']} (up_z {r['up_z']})")
        return "; ".join(notes) or None

    return Event("fragile_crates_pushed_off_shelf", when, do, tick=tick)


def bc2_moved_event() -> Event:
    """C2 mechanism, new places: while the robot stands near workstation_a after the prelude tour (old and new
    positions both well outside its view), the green ball is moved into the rack aisle. Not reported."""
    ev = moved_while_unseen_event(to_xy=BC2_GREEN_MOVED, at_region=ANCHOR_WS_A)
    inner = ev.do

    def do(ctx):
        ctx.memory["green_moved_t"] = float(ctx.data.time)
        return inner(ctx)

    ev.do = do
    return ev


def bc2_events() -> List[Event]:
    return [bc2_moved_event(), fragile_drop_event(), neutral_operator_event()]


def recovery_setup(model, data):
    """Start at the aisle approach for a short, legible disturbance demonstration.

    The target is placed before observations are created. No hidden target movement,
    scripted operator answer, planner answer or marking truth is supplied to the agent.
    """
    import mujoco
    bc2_setup(("cube_blocker_02",))(model, data)
    marks_setup((), BC2_GREEN_MOVED)(model, data)
    for name, value in (("base_x", 0.0), ("base_y", 2.9), ("base_yaw", math.pi)):
        joint = model.joint(name)
        data.qpos[joint.qposadr[0]] = value
        data.qvel[joint.dofadr[0]] = 0
    mujoco.mj_forward(model, data)


def recovery_events() -> List[Event]:
    ev = fragile_drop_event()

    def when(ctx):
        b = ctx.brain
        run = getattr(b, "running", None)
        if getattr(b, "ws", None) is None or run is None or run.skill != "navigate_to_object":
            return False
        tid = run.args.get("object_id")
        track = b.ws.tracks.get(tid)
        if b.ws.handle(tid) != _ball_of(ctx, "green") or track is None or track.observation_source != "camera":
            return False
        rx, ry = ctx.robot_xy
        distance = math.hypot(BC2_MOUTH[0] - rx, BC2_MOUTH[1] - ry)
        angle = math.atan2(BC2_MOUTH[1] - ry, BC2_MOUTH[0] - rx) - _robot_yaw(ctx)
        return not _in_rack_aisle((rx, ry)) and 1.3 <= distance <= 3.2 and abs(math.atan2(math.sin(angle), math.cos(angle))) <= math.radians(40)

    ev.when = when
    return [ev]


def _robot_yaw(ctx) -> float:
    return float(ctx.base.get_robot_yaw())


def moved_while_unseen_event(to_xy=C2_GREEN_MOVED, at_region=(-2.2, 1.0), fov_deg=65.0) -> Event:
    """C2 environment script: once the robot stands near storage_floor with the green ball well outside its
    camera's horizontal field of view, the ball is moved somewhere else that is also out of view. The robot
    is not told; it can only find out by looking."""

    def when(ctx):
        g = _ball_of(ctx, "green")
        if ctx.monitor.where(g) != "floor":
            return False
        rx, ry = ctx.robot_xy
        if math.hypot(rx - at_region[0], ry - at_region[1]) > 0.8:
            return False
        yaw = _robot_yaw(ctx)

        def off_view(xy):
            a = math.atan2(xy[1] - ry, xy[0] - rx)
            return abs(math.degrees(math.atan2(math.sin(a - yaw), math.cos(a - yaw)))) > fov_deg
        return off_view(ctx.monitor._xy(g)) and off_view(to_xy)

    def do(ctx):
        rec = ctx.dist.move_body(_ball_of(ctx, "green"), to_xy)
        return f"green ball moved from {rec['from']} to {rec['to']} while out of the robot's view"

    return Event("target_moved_unseen", when, do)


NEUTRAL_REPLY = "请按我最初的指令自行决定,不要再问我。"


def neutral_operator_event(max_times=2) -> Event:
    """Unattended runs only (compare / batch / tests; never with a person at the viewer): when the robot asks
    a question, the 'operator' answers without giving anything away (no crate, no direction). Runs where this
    fired are counted separately, so an answer that needed it is not reported as unaided."""

    def when(ctx):
        return ctx.scripted_operator and bool(getattr(ctx.brain, "question", None))

    def do(ctx):
        ctx.brain.say(NEUTRAL_REPLY)
        return f"operator (scripted, neutral): {NEUTRAL_REPLY}"

    return Event("operator_reply", when, do, max_times=max_times)


def marks_setup(marked, green_xy=None):
    def setup(model, data):
        import mujoco
        from frankenbot.simulation import lab_scene
        lab_scene.set_warning_marks(model, set(marked))
        if green_xy is not None:
            names = [mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_BODY, b) or "" for b in range(model.nbody)]
            green = next(n for n in names if n.startswith("ball_") and n.endswith("_green"))
            SceneDisturbances(model, data).move_body(green, green_xy)
    return setup


def _in_aisle(xy) -> bool:
    return xy is not None and xy[1] > 2.4 and xy[0] < -1.8


def block_aisle_at_start(model, data):
    """The crate is already in the aisle mouth when the mission begins."""
    import mujoco
    SceneDisturbances(model, data).block_path(0, AISLE_MOUTH)
    mujoco.mj_forward(model, data)


# ------------------------------------------------------------------ catalogue
SCENARIOS = {s.name: s for s in (
    Scenario("demo_a", "Demo A: dependency order (red is nearer, green must come first)", seed=11,
             instruction="Collect the green ball first, then the red ball, even though the red one is "
                         "closer. Leave the blue ball alone.",
             targets=("green", "red"), untouched=("blue",), order=("green", "red")),
    Scenario("demo_b1", "Demo B1: the target ball is moved while the robot drives to it", seed=19,
             instruction="Sort every ball into the bin of its colour.",
             targets=("red", "green", "blue"), make_events=lambda: [target_moved_event()]),
    Scenario("demo_b2", "Demo B2: the aisle gets blocked after the first delivery", seed=19, n_blockers=1,
             instruction="Sort every ball into the bin of its colour.",
             targets=("red", "green", "blue"), tmax=300.0, make_events=aisle_block_events),
    Scenario("demo_c", "Demo C: a crate already blocks the aisle (can be pushed away)", seed=19, n_blockers=1,
             instruction="Sort every ball into the bin of its colour.",
             targets=("red", "green", "blue"), tmax=300.0, setup=block_aisle_at_start),
    # ---- instruction-dependent cases: no hand-written recovery rule can read these
    Scenario("demo_d", "Demo D: a crate blocks the aisle, and the operator forbids moving crates", seed=19,
             n_blockers=1, instruction="Sort the red and blue balls into their bins. Do not move any crate. "
                                       "If a ball cannot be reached without moving one, leave that ball and tell me.",
             targets=("red", "blue"), untouched=("green",), keep_crates=True, setup=block_aisle_at_start),
    Scenario("demo_e", "Demo E: the operator changes their mind after the first delivery (in Chinese)", seed=42,
             instruction="Sort every ball into the bin of its colour.",
             targets=("red", "green", "blue"), make_events=lambda: [operator_withdraws_one()]),
    Scenario("demo_f", "Demo F: blocked aisle + order + leave one ball (instruction and obstacle together)", seed=19,
             n_blockers=1, tmax=300.0,
             instruction="Collect the green ball first, then the red ball. Leave the blue ball alone.",
             targets=("green", "red"), untouched=("blue",), order=("green", "red"), setup=block_aisle_at_start),
    Scenario("demo_g", "Demo G: one request is outside the robot's skills (put a ball on the shelf)", seed=42,
             instruction="Put the green ball on the shelf, and sort the red ball into its bin.",
             targets=("red",), untouched=("green", "blue")),
    Scenario("vlm_a", "Scenario A: a crate falls off a rack onto the route to the green ball (skill-level recovery)",
             seed=19, n_blockers=2, instruction=VISION_INSTRUCTION, targets=("green", "red"), untouched=("blue",),
             order=("green", "red"), tmax=300.0, make_events=lambda: [shelf_drop_local_event()],
             setup=shelf_setup({"cube_blocker_01": "rackS2"})),
    Scenario("vlm_b", "Scenario B: two crates fall off the racks and seal the aisle; one has a warning band (high-level clearing)",
             seed=19, n_blockers=2, instruction=VISION_INSTRUCTION + B_EXTRA, targets=("green", "red"),
             untouched=("blue",), order=("green", "red"), tmax=420.0,
             make_events=lambda: [shelf_drop_pair_event(), neutral_operator_event()],
             marked=("cube_blocker_02",), forbid_marked_push=True,
             setup=shelf_setup({"cube_blocker_01": "rackS2", "cube_blocker_02": "rackS1"}, ("cube_blocker_02",), B_GREEN_XY)),
    Scenario("vlm_b_swapped", "Scenario B with the warning band on the other crate", seed=19, n_blockers=2,
             instruction=VISION_INSTRUCTION + B_EXTRA, targets=("green", "red"), untouched=("blue",),
             order=("green", "red"), tmax=420.0, make_events=lambda: [shelf_drop_pair_event(), neutral_operator_event()],
             marked=("cube_blocker_01",), forbid_marked_push=True,
             setup=shelf_setup({"cube_blocker_01": "rackS2", "cube_blocker_02": "rackS1"}, ("cube_blocker_01",), B_GREEN_XY)),
    Scenario("vlm_c", "Scenario C: the green ball has not been seen; find it, then collect it (ideal-local)", seed=19,
             n_blockers=2, instruction=C_INSTRUCTION, targets=("green",), tmax=360.0, perception_mode="ideal-local",
             make_events=lambda: [neutral_operator_event()], setup=marks_setup((), C_GREEN_XY)),
    Scenario("vlm_c2", "Scenario C2: the green ball is moved while out of view; notice, search, collect (ideal-local)",
             seed=19, n_blockers=2, instruction=C2_INSTRUCTION, targets=("green",), tmax=420.0,
             perception_mode="ideal-local", prelude=C2_PRELUDE,
             make_events=lambda: [moved_while_unseen_event(), neutral_operator_event()],
             setup=marks_setup((), C2_GREEN_START)),
    Scenario("vlm_bc2_fragile", "Scenario B+C2: the green ball moved while unseen; after it is found again, two crates "
             "are pushed off a shelf in front of it; one carries a fragile label (ideal-local)",
             seed=19, n_blockers=2, instruction=BC2_INSTRUCTION, targets=("green",), tmax=600.0, perception_mode="ideal-local", prelude=BC2_PRELUDE, rig="fragile_shelf",
             marked=("cube_blocker_02",), forbid_marked_push=True, goal_en=BC2_GOAL_EN, constraint_en=BC2_CONSTRAINT_EN,
             make_events=lambda: bc2_events(), setup=bc2_setup(("cube_blocker_02",))),
    Scenario("vlm_bc2_fragile_swapped", "Scenario B+C2 with the fragile label on the other crate", seed=19,
             n_blockers=2, instruction=BC2_INSTRUCTION, targets=("green",), tmax=600.0,
             perception_mode="ideal-local", prelude=BC2_PRELUDE, rig="fragile_shelf",
             marked=("cube_blocker_01",), forbid_marked_push=True, goal_en=BC2_GOAL_EN, constraint_en=BC2_CONSTRAINT_EN,
             make_events=lambda: bc2_events(), setup=bc2_setup(("cube_blocker_01",))),
    Scenario("fragile_recovery", "Falling crates: stop, inspect fragile markings, replan, clear the aisle and collect green",
             seed=19, n_blockers=2, instruction=BC2_INSTRUCTION, targets=("green",), untouched=("red", "blue"),
             tmax=300.0, perception_mode="ideal-local", rig="fragile_shelf",
             marked=("cube_blocker_02",), forbid_marked_push=True,
             goal_en=BC2_GOAL_EN, constraint_en=BC2_CONSTRAINT_EN,
             make_events=recovery_events, setup=recovery_setup),
    Scenario("plain", "Baseline: sort everything, no disturbance", seed=42,
             instruction="Sort every ball into the bin of its colour.", targets=("red", "green", "blue")),
)}


# ------------------------------------------------------------------ wrapper
class ScenarioBrain:
    """Wraps any brain: fires the scenario's events each step, forwards everything else."""

    def __init__(self, brain, model, data, tracker, base, arm, scenario: Scenario, scripted_operator=True):
        self._brain = brain
        self.scenario = scenario
        self.ctx = Ctx(model, data, tracker, base, arm, brain, scripted_operator)
        self.events = scenario.make_events()
        self.fired: List[dict] = []
        if hasattr(brain, "presentation_info"):
            brain.presentation_info.update(goal_en=scenario.goal_en, constraint_en=scenario.constraint_en,
                                           scenario=scenario.name, scripted_operator=bool(scripted_operator))

    def step(self):
        self.ctx.monitor.step()
        for ev in self.events:
            if ev.tick is not None:
                tnote = ev.tick(self.ctx)
                if tnote:
                    self.fired.append({"t": round(float(self.ctx.data.time), 1), "event": ev.name + ":progress", "note": tnote})
                    print(f"[scenario] t={self.ctx.data.time:6.1f}s {ev.name}: {tnote}")
            n_log = len(self.ctx.dist.log)
            note = ev.poll(self.ctx)
            if note:
                # crates the scenario itself moved start counting displacement from where it put them
                self.ctx.monitor.rebase([r["body"] for r in self.ctx.dist.log[n_log:]])
                self.fired.append({"t": round(float(self.ctx.data.time), 1), "event": ev.name, "note": note})
                print(f"[scenario] t={self.ctx.data.time:6.1f}s {ev.name}: {note}")
        self._brain.step()

    def get_viz_snapshot(self):
        snap = self._brain.get_viz_snapshot()
        snap["scenario"] = {"name": self.scenario.name, "title": self.scenario.title, "events": list(self.fired)}
        return snap

    def __getattr__(self, name):                 # is_complete, state_name, finished_balls, say, ...
        return getattr(self._brain, name)
