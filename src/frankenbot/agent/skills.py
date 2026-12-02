"""L2 skill library.

Each skill is a non-blocking behaviour ticked at physics rate. It
declares preconditions, verifies its own outcome and has a time
budget, so the executive gets an explicit SUCCEEDED / FAILED(reason)
instead of silently moving on. Skills only call the existing L3
controllers (BaseController, ArmController, GridPlanner).

Pick and drop timings are copied from the legacy state machine
(logic/state_machine.py), where they were tuned.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum
from typing import Optional

import numpy as np

from frankenbot.navigation.docking import compute_docking_point, get_cube_obstacles


class SkillStatus(Enum):
    RUNNING = "running"
    SUCCEEDED = "succeeded"
    FAILED = "failed"


@dataclass
class SkillResult:
    status: SkillStatus
    reason: str = ""
    info: dict = field(default_factory=dict)


RUNNING = SkillResult(SkillStatus.RUNNING)


@dataclass
class SkillContext:
    model: object
    data: object
    base: object
    arm: object
    planner: object
    world: object
    obstacles: object = None          # OracleObstacles | LocalObstacles (agent/local_perception.py)
    sensors: object = None            # LocalSensors in ideal-local (camera / near-field), else None


def obstacle_map(ctx) -> dict:
    """Planner obstacles the robot knows about: {id: position}. Oracle: every cube_* live."""
    if ctx.obstacles is None:
        from frankenbot.agent.local_perception import OracleObstacles
        ctx.obstacles = OracleObstacles(ctx.model, ctx.data)
    return ctx.obstacles.positions()


def obstacle_list(ctx) -> list:
    return list(obstacle_map(ctx).values())


def handle(ctx, oid):
    """Simulator handle of an object for actuation (weld) and declared contact sensing only."""
    h = getattr(ctx.world, "handle", None)
    return h(oid) if h is not None else oid


class Skill:
    name = "skill"
    timeout_s = 20.0

    def __init__(self, ctx: SkillContext, target: Optional[str] = None):
        self.ctx = ctx
        self.target = target
        self.t0 = None

    # ---- helpers
    @property
    def now(self):
        return float(self.ctx.data.time)

    @property
    def elapsed(self):
        return self.now - self.t0

    def describe(self):
        return f"{self.name}({self.target})" if self.target else self.name

    def ok(self, reason="", **info):
        return SkillResult(SkillStatus.SUCCEEDED, reason, info)

    def fail(self, reason, **info):
        self.ctx.base.stop()
        return SkillResult(SkillStatus.FAILED, reason, info)

    # ---- lifecycle
    def precondition_error(self) -> Optional[str]:
        return None

    def start(self):
        self.t0 = self.now
        self.on_start()

    def on_start(self):
        pass

    def tick(self) -> SkillResult:
        if self.elapsed > self.timeout_s:
            return self.fail("timeout", budget_s=round(self.timeout_s, 1))
        return self.update()

    def update(self) -> SkillResult:
        raise NotImplementedError

    def cancel(self):
        self.ctx.base.stop()

    def viz(self) -> dict:
        return {}


# =====================================================================
# navigate_to: dock next to a floor ball
# =====================================================================

def _seg_dist(p, a, b) -> float:
    ab = b - a
    t = float(np.clip((p - a) @ ab / max(1e-9, float(ab @ ab)), 0.0, 1.0))
    return float(np.linalg.norm(a + t * ab - p))


class NavigateTo(Skill):
    name = "navigate_to"
    POS_TOLERANCE = 0.08
    TOO_CLOSE = 0.30          # same early-dock rule as the legacy FSM
    TARGET_MOVED = 0.15       # ball displaced this far -> plan is stale
    STUCK_WINDOW_S = 6.0
    STUCK_MIN_MOVE = 0.03
    STUCK_MIN_TURN = 0.15
    SETTLE_S = 2.0            # wait for a falling/rolling ball to land
    PATH_CHECK_S = 0.5        # how often the remaining path is checked against the live obstacles
    MOVING_M = 0.02           # an obstacle that moved this far since the last check is still moving
    SETTLE_OBSTACLE_S = 6.0   # longest wait for a moving obstacle on the path to come to rest
    RISK_MARGIN_M = 0.45      # ideal-local: an observed moving / unsettled crate this far beyond the inflation radius
    RISK_WAIT_S = 10.0        # longest pause for fresh evidence that it has come to rest (then: fail, never "stable")
    LOOK_TOL = 0.25           # rad: facing the risk object closely enough to re-observe it

    def __init__(self, ctx, target=None, dock=None):
        super().__init__(ctx, target)
        # Optional fixed docking spot (x, y). The skill layer passes one it has
        # checked is reachable; with None the original dock selection is used.
        self.dock_override = None if dock is None else np.array([dock[0], dock[1]], dtype=float)

    def precondition_error(self):
        w = self.ctx.world
        if w.holding is not None:
            return f"already_holding:{w.holding}"
        loc = w.locate(self.target)
        # "elsewhere" can be a ball still falling after a dropped lift;
        # update() waits for it to settle instead of failing at once.
        if loc not in ("floor", "elsewhere"):
            return f"target_not_on_floor:{loc}"
        return None

    def on_start(self):
        w = self.ctx.world
        w.docked_at = None
        self.ball_ref = w.position(self.target)
        dist = w.distance_to(self.target) or 0.0
        self.timeout_s = 30.0 + 15.0 * dist
        self.phase = "settle" if w.locate(self.target) != "floor" else "wait_planner"
        self.waypoints = []
        self.wp_index = 0
        self.dock = None
        self.pause = {"reason": "route_planning"}     # why the base is stopped (None while driving)
        self._risk_since = None
        self._look_at = None

    def _robot_pose(self):
        b = self.ctx.base
        return b.get_robot_position()[:2].copy(), float(b.get_robot_yaw())

    def _docked(self, why):
        self.ctx.base.stop()
        confirm = getattr(self.ctx.world, "confirm_present", None)
        if confirm is not None and confirm(self.target) is False:
            # ideal-local: at the dock, the near-field sensor finds nothing at the last known position
            return self.fail("target_not_confirmed", detail="nothing at the last observed position")
        self.ctx.arm.open_gripper()
        self.ctx.world.docked_at = self.target
        return self.ok(why)

    def update(self):
        c = self.ctx
        if self.phase == "settle":
            c.base.stop()
            loc = c.world.locate(self.target)
            if loc == "floor":
                self.ball_ref = c.world.position(self.target)
                self.phase = "wait_planner"
            elif self.elapsed > self.SETTLE_S:
                return self.fail(f"target_not_on_floor:{loc}")
            return RUNNING

        if self.phase == "wait_planner":
            c.base.stop()
            if c.planner.is_planning():
                return RUNNING
            c.planner.consume_plan_result()   # drop any stale result
            obstacles = obstacle_list(c)
            robot_pos = c.base.get_robot_position()
            if self.dock_override is not None:
                self.dock = np.array([self.dock_override[0], self.dock_override[1], self.ball_ref[2]])
            else:
                self.dock = compute_docking_point(
                    c.planner, obstacles, robot_pos, self.ball_ref, log_tag="[skill]")
            if not c.planner.start_async_plan(robot_pos, self.dock, obstacles):
                return RUNNING
            self._plan_obstacles = {k: np.array(v[:2], dtype=float) for k, v in obstacle_map(c).items()}
            self.phase = "planning"
            return RUNNING

        if self.phase == "planning":
            c.base.stop()
            if not c.planner.is_plan_ready():
                return RUNNING
            wps = c.planner.consume_plan_result() or []
            plan = c.planner.last_plan
            if plan is None or not plan.get("success", False):
                robot_xy = c.base.get_robot_position()[:2]
                gap = float(np.linalg.norm(robot_xy - self.dock[:2]))
                if gap < 0.12:
                    return self._docked("already_at_dock")
                # A* never checks the start cell, but if the robot sits
                # deep inside a cube's inflation every neighbour is
                # blocked and the search dies after a few cells.
                if c.planner.is_occupied(robot_xy, obstacle_list(c)):
                    return self.fail("start_blocked", dock_gap_m=round(gap, 2))
                return self.fail("no_path", dock_gap_m=round(gap, 2))
            self.waypoints = wps
            self.wp_index = 0
            self.phase = "follow"
            self.pause = None
            self._path_check_t = self.now
            self._last_obs = None
            self._wait_since = None
            self._anchor_t = self.now
            self._anchor_xy, self._anchor_yaw = self._robot_pose()
            return RUNNING

        # ---- follow
        live = c.world.position(self.target)
        if live is None:
            return self.fail("target_lost")
        moved = float(np.linalg.norm(live[:2] - self.ball_ref[:2]))
        if moved > self.TARGET_MOVED:
            return self.fail("target_moved", moved_m=round(moved, 2))
        if c.base.too_close_to_ball(live, min_safe_distance=self.TOO_CLOSE):
            return self._docked("close_enough")
        if self.wp_index >= len(self.waypoints):
            return self._docked("final_waypoint")
        if self.now - self._path_check_t >= self.PATH_CHECK_S and getattr(c.obstacles, "risks", None) is not None:
            risky = self._route_risks(c)
            if risky:
                self._path_check_t = self.now
                c.base.stop()
                self._risk_since = self._risk_since if self._risk_since is not None else self.now
                moving = [r for r in risky if r["motion"] == "moving"]
                self.pause = {"reason": "observed_motion_risk" if moving else "awaiting_fresh_stability_evidence",
                              "objects": [r["track_id"] for r in risky], "evidence": risky,
                              "since_t": round(self._risk_since, 2)}
                seen_now = [r for r in risky if r["visible"]]
                self._look_at = None if seen_now else np.array(risky[0]["xy"], dtype=float)
                if self.now - self._risk_since >= self.RISK_WAIT_S:
                    return self.fail("obstacle_unsettled", objects=[r["track_id"] for r in risky],
                                     waited_s=round(self.now - self._risk_since, 1),
                                     detail="no fresh observation showed the object at rest; not treated as stable")
                return RUNNING
            if self._risk_since is not None:
                self._risk_since, self._look_at, self.pause = None, None, None
        if self._risk_since is not None:
            # paused: keep still, or turn towards an unsettled object that is out of view to look at it again
            if self._look_at is not None:
                xy, yaw = self._robot_pose()
                err = c.base.wrap_angle(float(np.arctan2(self._look_at[1] - xy[1], self._look_at[0] - xy[0])) - yaw)
                if abs(err) > self.LOOK_TOL:
                    (c.base.rotate_left if err > 0 else c.base.rotate_right)(0.6)
                    self.pause["action"] = "turning to re-observe"
                    return RUNNING
            c.base.stop()
            return RUNNING
        if self.now - self._path_check_t >= self.PATH_CHECK_S:
            info = getattr(c.world, "track_info", None)
            if info is not None and (info(self.target) or {}).get("loc_status") == "not_confirmed":
                c.base.stop()
                return self.fail("target_not_confirmed", detail="the camera looked at the last observed position "
                                                                "and the object was not there")
            # an obstacle that appeared after planning: the rest of the path (or the dock) is now inside
            # an obstacle's inflation. Stop here and let the skill layer decide; the controller itself
            # does not re-route.
            self._path_check_t = self.now
            hit, moving = self._blocked_waypoint(c)
            if hit is not None and moving:
                # something is still falling / sliding into the path: stop and let it come to rest before
                # deciding (re-planning around a moving object would only be invalidated again)
                c.base.stop()
                self._wait_since = self._wait_since if self._wait_since is not None else self.now
                self.pause = {"reason": "path_monitor_wait_settle", "path_hit": [round(float(hit[0]), 2), round(float(hit[1]), 2)],
                              "since_t": round(self._wait_since, 2)}
                if self.now - self._wait_since < self.SETTLE_OBSTACLE_S:
                    return RUNNING
            if hit is not None:
                c.base.stop()
                self.pause = {"reason": "path_blocked", "path_hit": [round(float(hit[0]), 2), round(float(hit[1]), 2)]}
                return self.fail("path_blocked", blocked_at=[round(float(hit[0]), 2), round(float(hit[1]), 2)],
                                 waypoints_left=len(self.waypoints) - self.wp_index,
                                 waited_for_settle_s=round(self.now - self._wait_since, 1) if self._wait_since else 0.0)
            self._wait_since = None
            self.pause = None
        elif self._wait_since is not None:
            c.base.stop()
            return RUNNING

        if c.base.move_toward_position_simple(
                self.waypoints[self.wp_index], pos_tolerance=self.POS_TOLERANCE):
            self.wp_index += 1
            if self.wp_index >= len(self.waypoints):
                return self._docked("final_waypoint")

        # Progress watchdog: neither translating nor turning -> stuck.
        if self.now - self._anchor_t >= self.STUCK_WINDOW_S:
            xy, yaw = self._robot_pose()
            moved_xy = float(np.linalg.norm(xy - self._anchor_xy))
            turned = abs(c.base.wrap_angle(yaw - self._anchor_yaw))
            if moved_xy < self.STUCK_MIN_MOVE and turned < self.STUCK_MIN_TURN:
                return self.fail("stuck", window_s=self.STUCK_WINDOW_S)
            self._anchor_t, self._anchor_xy, self._anchor_yaw = self.now, xy, yaw
        return RUNNING

    def _route_poly(self, c):
        poly = [np.asarray(c.base.get_robot_position()[:2], dtype=float)]
        poly += [np.asarray(w[:2], dtype=float) for w in self.waypoints[self.wp_index:]]
        if self.dock is not None:
            poly.append(np.asarray(self.dock[:2], dtype=float))
        return poly

    def _route_risks(self, c):
        """Observed unsettled / moving crates (LocalObstacles.risks) near the remaining route."""
        poly = self._route_poly(c)
        lim = c.planner.obstacle_radius + self.RISK_MARGIN_M
        out = []
        for r in c.obstacles.risks(self.now):
            p = np.asarray(r["xy"], dtype=float)
            d = min(_seg_dist(p, a, b) for a, b in zip(poly, poly[1:])) if len(poly) > 1 else float(np.linalg.norm(p - poly[0]))
            if d < lim:
                out.append({**r, "route_distance_m": round(d, 2)})
        return out

    def _blocked_waypoint(self, c):
        """First point of the remaining route (robot -> waypoints -> dock, sampled every 0.1 m) that lies
        inside an obstacle's inflation, or None. The first 0.25 m are skipped: the robot may legally
        start a little inside the inflation (A* never checks its start cell)."""
        now = {k: np.array(v[:2], dtype=float) for k, v in obstacle_map(c).items()}
        before = getattr(self, "_plan_obstacles", None)
        last = getattr(self, "_last_obs", None)
        self._last_obs = now
        # only obstacles that are new or have moved since the path was planned (keyed by id: in ideal-local
        # the known set grows as crates come into view): the simplified path may graze the inflation of
        # obstacles A* already knew about, and that is not a change
        idx = [k for k, o in now.items()
               if before is None or k not in before or float(np.linalg.norm(o - before[k])) > 0.10]
        if not idx:
            return None, False
        is_moving = getattr(c.obstacles, "is_moving", None)
        if is_moving is not None:
            # ideal-local: motion comes from observation samples (re-reading an unchanged record is no evidence)
            moving = {k for k in idx if k not in c.obstacles.static and is_moving(k)}
        else:
            moving = {k for k in idx if last is not None and k in last
                      and float(np.linalg.norm(now[k] - last[k])) > self.MOVING_M}
        obstacles = [now[k] for k in idx]
        poly = [np.asarray(c.base.get_robot_position()[:2], dtype=float)]
        poly += [np.asarray(w[:2], dtype=float) for w in self.waypoints[self.wp_index:]]
        if self.dock is not None:
            poly.append(np.asarray(self.dock[:2], dtype=float))
        along = 0.0
        for a, b in zip(poly, poly[1:]):
            L = float(np.linalg.norm(b - a))
            n = max(1, int(L / 0.1))
            for k in range(1, n + 1):
                p = a + (b - a) * (k / n)
                if along + L * k / n < 0.25:
                    continue
                for i, o in zip(idx, obstacles):
                    if float(np.linalg.norm(p - o[:2])) < c.planner.obstacle_radius:
                        return p, i in moving
            along += L
        return None, False

    def viz(self):
        return {"current_wp_index": int(self.wp_index), "phase": self.phase, "pause": self.pause}


# =====================================================================
# grasp: align, hover, descend, close, verify, weld
# =====================================================================

class Grasp(Skill):
    name = "grasp"
    timeout_s = 30.0
    MAX_REACH = 0.50          # base-to-ball distance the arm can cover
    EMERGENCY_CLOSE = 0.25
    # Max gripper-tip to ball-centre distance at weld time. Measured over
    # 12 successful legacy grasps (seeds 42/7/123/2024): 0.043-0.085 m;
    # the weld locks that relative pose and the ball still reaches the
    # bin. A no-path "grasp" in the legacy FSM measured 1.44 m.
    GRASP_TOLERANCE = 0.12
    # ---- precise mode (default): servo the chassis until the gripper axis passes through the ball,
    # then weld only if the ball really sits between the two fingers.
    PRECISE = True
    FINE_TOL = 0.007          # m, horizontal error between the gripper axis and the ball centre
    FINE_SETTLE_S = 0.4       # error must stay inside the tolerance this long
    FINE_TIMEOUT_S = 12.0
    PIN_AXIS_MAX = 0.012      # m, ball centre distance from the gripper axis at weld time
    # The gripper base block ends 3.8 cm along the axis and the fingers end at 6.7 cm, so the ball can sit no
    # closer than 6.0 cm (touching the block) and is still gripped at its equator only up to about 6.7 cm.
    GOAL_S = 0.062            # m along the axis where the ball centre should end up
    READY_FWD = 0.352         # m ahead of the chassis centre where that point lies in the lowered pose
    PRE_TOL = 0.02            # m, coarse alignment done while the gripper is still raised
    PRE_TIMEOUT_S = 8.0
    PIN_S_RANGE = (0.052, 0.072)
    PIN_FINGER_MAX = 0.012    # m, finger surface to ball surface, both fingers

    def precondition_error(self):
        w = self.ctx.world
        if w.holding is not None:
            return f"already_holding:{w.holding}"
        if w.docked_at != self.target:
            return "not_docked"
        confirm = getattr(w, "confirm_present", None)
        if confirm is not None and confirm(self.target) is not True:
            return "target_not_confirmed"
        d = w.distance_to(self.target)
        if d is None:
            return "target_lost"
        if d > self.MAX_REACH:
            return f"out_of_reach:{d:.2f}m"
        return None

    def on_start(self):
        self.phase = "align"
        self.phase_t0 = self.now

    def update(self):
        c = self.ctx
        ball = c.world.position(self.target)
        if ball is None:
            return self.fail("target_lost")

        if self.phase == "align":
            if c.base.too_close_to_ball(ball, min_safe_distance=self.EMERGENCY_CLOSE):
                c.base.escape_from_ball(ball)
                return RUNNING
            c.base.stop()
            if c.base.rotate_to_face_position(ball, yaw_tolerance=0.05):
                c.base.stop()
                c.arm.hover_pick_pose()
                if self.elapsed > 1.2:
                    self.phase, self.phase_t0 = "close", self.now
            return RUNNING

        if self.PRECISE:
            return self._update_precise(ball)
        # ---- legacy: descend [0, 0.7), close fingers [0.7, 1.3), verify with the loose tolerance
        c.base.stop()
        t = self.now - self.phase_t0
        c.arm.reach_pick_pose()
        if t < 0.7:
            c.arm.open_gripper()
            return RUNNING
        if t < 1.3:
            c.arm.close_gripper()
            return RUNNING
        tip = c.world.tip_position()
        gap = float(np.linalg.norm(tip - ball)) if tip is not None else 0.0
        if gap > self.GRASP_TOLERANCE:
            c.arm.open_gripper()
            return self.fail("grasp_miss", tip_gap_m=round(gap, 3))
        if not c.arm.attach_ball(handle(c, self.target)):
            c.arm.open_gripper()
            return self.fail("weld_unavailable")
        c.world.holding = self.target
        return self.ok("grasped", tip_gap_m=round(gap, 3))

    # ------------------------------------------------------------------ precise grasp
    def _axis(self):
        """Gripper axis in the world: (origin, unit vector pointing from the wrist towards the fingers)."""
        m, d = self.ctx.model, self.ctx.data
        gb = m.body("gripper_base").id
        return np.array(d.xpos[gb]), np.array(d.xmat[gb]).reshape(3, 3)[:, 2]

    def _axis_error(self, ball):
        """Horizontal vector (robot frame: forward, left) from the point GOAL_S along the gripper axis
        to the ball centre, plus GOAL_S. Zero means the ball sits between the finger tips."""
        o, ax = self._axis()
        if ax[2] > -0.05:                       # axis not pointing down: cannot reach the floor
            return None
        e = np.asarray(ball[:2]) - (o + ax * self.GOAL_S)[:2]
        yaw = self.ctx.base.get_robot_yaw()
        c, sn = np.cos(yaw), np.sin(yaw)
        return np.array([c * e[0] + sn * e[1], -sn * e[0] + c * e[1]]), self.GOAL_S

    def _creep(self, e):
        """Move the chassis by about e (forward, left): full power while far, short pulses near the goal
        (full power overshoots by ~5 mm, pulses land within ~1 mm)."""
        self._n = getattr(self, "_n", 0) + 1
        out = [0.0, 0.0]
        for i in (0, 1):
            if abs(e[i]) < self.FINE_TOL * 0.6:
                continue
            on = abs(e[i]) > 0.03 or (self._n % 8) < 2
            out[i] = (1.0 if e[i] > 0 else -1.0) if on else 0.0
        f, sl = out
        self.ctx.base._set_wheels(f + sl, f - sl, f - sl, f + sl)

    def _update_precise(self, ball):
        c = self.ctx
        t = self.now - self.phase_t0
        if self.phase == "close":              # first tick after the hover
            self.phase, self.phase_t0, t = "pre", self.now, 0.0
        if self.phase == "pre":
            # Still raised: slide the chassis so that lowering the gripper puts the ball between the
            # fingers, not under the wrist block (ball too close) or out of reach (too far).
            c.arm.hover_pick_pose()
            c.arm.open_gripper()
            rb = np.asarray(ball[:2]) - c.base.get_robot_position()[:2]
            yaw = c.base.get_robot_yaw()
            cy, sy = np.cos(yaw), np.sin(yaw)
            e = np.array([cy * rb[0] + sy * rb[1] - self.READY_FWD, -sy * rb[0] + cy * rb[1]])
            if float(np.max(np.abs(e))) < self.PRE_TOL:
                c.base.stop()
                self.phase, self.phase_t0, t = "descend", self.now, 0.0
            elif t > self.PRE_TIMEOUT_S:
                c.arm.open_gripper()
                return self.fail("grasp_miss", reason_detail="could not get the ball into reach",
                                 reach_error_cm=[round(float(v) * 100, 1) for v in e])
            else:
                self._creep(e)
                return RUNNING
        if self.phase == "descend":
            c.base.stop()
            c.arm.reach_pick_pose()
            c.arm.open_gripper()
            if t >= 0.9:
                self.phase, self.phase_t0, self._ok_since = "fine", self.now, None
            return RUNNING
        if self.phase == "fine":
            c.arm.reach_pick_pose()
            c.arm.open_gripper()
            err = self._axis_error(ball)
            if err is None:
                return self.fail("out_of_reach", detail="gripper axis does not point at the floor")
            e, s = err
            if t > self.FINE_TIMEOUT_S:
                c.arm.open_gripper()
                return self.fail("grasp_miss", reason_detail="could not centre the gripper on the ball",
                                 axis_error_cm=[round(float(v) * 100, 1) for v in e])
            if float(np.max(np.abs(e))) < self.FINE_TOL:
                c.base.stop()
                if self._ok_since is None:
                    self._ok_since = self.now
                if self.now - self._ok_since >= self.FINE_SETTLE_S:
                    self.phase, self.phase_t0 = "close_fingers", self.now
                return RUNNING
            self._ok_since = None
            self._creep(e)
            return RUNNING
        # close_fingers: wait, then verify the ball is between the fingers and weld
        c.base.stop()
        c.arm.reach_pick_pose()
        c.arm.close_gripper()
        if t < 0.7:
            return RUNNING
        return self._verify_and_weld(ball)

    def _verify_and_weld(self, ball):
        import mujoco
        c = self.ctx
        m, d = c.model, c.data
        o, ax = self._axis()
        rel = np.asarray(ball) - o
        s = float(rel @ ax)
        off = float(np.linalg.norm(rel - ax * s))
        # declared grasp sensor: finger-to-object contact distance of the object being grasped
        bgeom = next(g for g in range(m.ngeom) if m.geom_bodyid[g] == m.body(handle(c, self.target)).id)
        fing = []
        for name in ("finger_left_geom", "finger_right_geom"):
            fromto = np.zeros(6)
            fing.append(float(mujoco.mj_geomDistance(m, d, m.geom(name).id, bgeom, 0.2, fromto)))
        info = dict(axis_offset_cm=round(off * 100, 1), along_axis_cm=round(s * 100, 1),
                    finger_gap_mm=[round(v * 1000, 1) for v in fing])
        ok = (off <= self.PIN_AXIS_MAX and self.PIN_S_RANGE[0] <= s <= self.PIN_S_RANGE[1]
              and max(fing) <= self.PIN_FINGER_MAX)
        if not ok:
            c.arm.open_gripper()
            return self.fail("grasp_miss", **info)
        if not c.arm.attach_ball(handle(c, self.target)):
            c.arm.open_gripper()
            return self.fail("weld_unavailable")
        c.world.holding = self.target
        return self.ok("grasped", **info)

    def cancel(self):
        super().cancel()
        self.ctx.arm.open_gripper()


# =====================================================================
# lift: raise the held ball and confirm it came along
# =====================================================================

class Lift(Skill):
    name = "lift"
    timeout_s = 5.0
    DURATION = 1.0
    MIN_RISE_Z = 0.065

    def precondition_error(self):
        if self.ctx.world.holding != self.target:
            return "not_holding_target"
        return None

    def update(self):
        c = self.ctx
        c.base.stop()
        c.arm.lift_pose()
        if self.elapsed < self.DURATION:
            return RUNNING
        ball = c.world.position(self.target)
        if ball is None or ball[2] < self.MIN_RISE_Z:
            c.arm.detach_ball(handle(c, self.target))
            c.arm.open_gripper()
            c.world.holding = None
            return self.fail("object_dropped",
                             z=None if ball is None else round(float(ball[2]), 3))
        return self.ok("lifted", z=round(float(ball[2]), 3))


# =====================================================================
# deposit: swing over the matching bin, release, check where it landed
# =====================================================================

class Deposit(Skill):
    name = "deposit"
    timeout_s = 6.0
    SWING_S = 1.6             # legacy DROPPING phase A
    MIN_SETTLE_S = 0.3
    MAX_SETTLE_S = 1.5

    def precondition_error(self):
        if self.ctx.world.holding != self.target:
            return "not_holding_target"
        return None

    def on_start(self):
        self.color = self.ctx.world.objects[self.target].color
        self.release_t = None

    def update(self):
        c = self.ctx
        c.base.stop()
        c.arm.drop_pose(self.color)
        if self.elapsed < self.SWING_S:
            return RUNNING

        if self.release_t is None:
            c.arm.detach_ball(handle(c, self.target))
            c.arm.open_gripper()
            c.world.holding = None
            self.release_t = self.now
            return RUNNING

        dt = self.now - self.release_t
        loc = c.world.locate(self.target)
        if loc == "floor":
            return self.fail("missed_bin")
        if loc.startswith("bin_") and dt >= self.MIN_SETTLE_S:
            landed = loc[len("bin_"):]
            return self.ok("in_bin" if landed == self.color else f"wrong_bin:{landed}",
                           bin=landed)
        if dt >= self.MAX_SETTLE_S:
            return self.fail("missed_bin_unreachable", location=loc)
        return RUNNING


# =====================================================================
# back_off: leave an obstacle's inflation zone so A* can start
# =====================================================================

class BackOff(Skill):
    name = "back_off"
    timeout_s = 10.0
    RADII = np.arange(0.08, 1.21, 0.08)
    N_ANGLES = 16
    GOAL_MARGIN = 0.12        # aim this far outside the inflation radius
    DONE_MARGIN = 0.04        # stop once this far outside it

    def on_start(self):
        c = self.ctx
        self.ctx.arm.home()
        obstacles = obstacle_list(c)
        self.obstacles = obstacles
        robot = c.base.get_robot_position()
        lo, hi = c.planner.world_min, c.planner.world_max
        self.goal = None
        for r in self.RADII:               # nearest free ring first
            best, best_clear = None, -1.0
            for k in range(self.N_ANGLES):
                a = 2.0 * np.pi * k / self.N_ANGLES
                p = robot[:2] + r * np.array([np.cos(a), np.sin(a)])
                if not (lo < p[0] < hi and lo < p[1] < hi):
                    continue
                clear = self._clearance(p)
                if clear < c.planner.obstacle_radius + self.GOAL_MARGIN:
                    continue
                if clear > best_clear:
                    best, best_clear = p, clear
            if best is not None:
                self.goal = np.array([best[0], best[1], robot[2]])
                break

    def _clearance(self, xy):
        return min((float(np.linalg.norm(xy[:2] - o[:2])) for o in self.obstacles),
                   default=1e9)

    def _done(self):
        c = self.ctx
        xy = c.base.get_robot_position()[:2]
        clear = self._clearance(xy)
        if clear < c.planner.obstacle_radius + self.DONE_MARGIN:
            return None
        c.base.stop()
        return self.ok("clear", xy=[round(float(v), 2) for v in xy],
                       clearance_m=round(clear, 2))

    def update(self):
        c = self.ctx
        if self.goal is None:
            return self.fail("no_free_cell")
        done = self._done()
        if done is not None:
            return done
        if c.base.move_toward_position_simple(self.goal, pos_tolerance=0.06):
            done = self._done()
            return done if done is not None else self.fail("still_blocked")
        return RUNNING


# =====================================================================
# push_forward: drive straight into a crate and shove it along a direction
# =====================================================================

class PushForward(Skill):
    """Align with `direction`, drive forward so the chassis pushes the crate, stop after
    `distance` metres of crate travel, then back away. No arm involved.

    Fails with: crate_missing, crate_toppled, no_progress (wheels turn, crate does not move),
    crate_off_line (it slid sideways out of the push line), timeout.
    """
    name = "push_forward"
    ALIGN_TOL = 0.06            # rad
    CENTRE_TOL = 0.03           # m, sideways offset from the crate's centre line
    SPEED = 2.5
    NO_PROGRESS_S = 8.0
    LATERAL_MAX = 0.45
    CLEAR_GAP = 0.85            # m between chassis and crate centres before the skill ends
    BACKOFF_MAX_S = 6.0

    def __init__(self, ctx, crate_id, direction, distance):
        super().__init__(ctx, crate_id)
        self.crate_id = crate_id
        self.dir = np.asarray(direction, dtype=float)
        self.dir = self.dir / np.linalg.norm(self.dir)
        self.distance = float(distance)
        self.timeout_s = 25.0 + 30.0 * self.distance

    def _crate(self):
        if self.ctx.obstacles is not None:
            return self.ctx.obstacles.pose(self.crate_id)     # oracle: live; ideal-local: near-field / last seen
        try:
            bid = self.ctx.model.body(self.crate_id).id
        except KeyError:
            return None, None
        return self.ctx.data.xpos[bid], self.ctx.data.xmat[bid]

    def on_start(self):
        pos, mat = self._crate()
        self.p0 = None if pos is None else np.array(pos[:2])
        # the face the crate rests on at the start (body z for an upright crate; another face for a cube crate
        # that landed on its side, which the precondition crate_pushable allows); leaving it = toppled
        self.rest_axis = None if mat is None else self._rest_axis(mat)
        self.phase = "align"
        self.best, self.t_best = 0.0, self.now
        self.t_release = None

    @staticmethod
    def _rest_axis(mat):
        row = np.asarray(mat, dtype=float).reshape(-1)[6:9]       # world z of the body axes
        k = int(np.argmax(np.abs(row)))
        return k, (1 if row[k] >= 0 else -1), float(abs(row[k]))

    def _yaw_error(self):
        target = float(np.arctan2(self.dir[1], self.dir[0]))
        return self.ctx.base.wrap_angle(target - self.ctx.base.get_robot_yaw())

    def update(self):
        c = self.ctx
        pos, mat = self._crate()
        if pos is None or self.p0 is None:
            return self.fail("crate_missing")
        k, sign, mag = self._rest_axis(mat)
        if mag < 0.7 or (self.rest_axis is not None and (k, sign) != self.rest_axis[:2]):
            # the box no longer rests on the face it started on (for an upright crate: its up-axis tipped)
            return self.fail("crate_toppled", crate_xy=[round(float(pos[0]), 2), round(float(pos[1]), 2)])
        rel = np.array(pos[:2]) - self.p0
        progress = float(rel @ self.dir)
        lateral = float(abs(rel[0] * self.dir[1] - rel[1] * self.dir[0]))
        info = dict(crate_xy=[round(float(pos[0]), 2), round(float(pos[1]), 2)], moved_m=round(progress, 2))

        if self.phase == "release":
            # back straight out until the chassis is outside the planner's inflation of the crate;
            # standing inside it would make every other target look unreachable
            gap = float(np.linalg.norm(c.base.get_robot_position()[:2] - np.array(pos[:2])))
            if gap < self.CLEAR_GAP and self.now - self.t_release < self.BACKOFF_MAX_S:
                c.base.backward(2.0)
                return RUNNING
            c.base.stop()
            return self.ok("pushed", clearance_m=round(gap, 2), **info)

        if lateral > self.LATERAL_MAX:
            return self.fail("crate_off_line", **info)
        err = self._yaw_error()
        if self.phase == "align":
            if abs(err) < self.ALIGN_TOL:
                c.base.stop()
                self.phase = "centre"
                self.t_centre = self.now
                return RUNNING
            (c.base.rotate_left if err > 0 else c.base.rotate_right)(0.6)
            return RUNNING
        if self.phase == "centre":
            # slide sideways until the chassis is on the crate's centre line, so the push is straight
            if abs(self._offset()) < self.CENTRE_TOL or self.now - self.t_centre > 10.0:
                c.base.stop()
                self.phase, self.t_best = "push", self.now
                return RUNNING
            # wheel commands below ~0.8 do not overcome static friction, so correct with full-strength pulses
            self._drive(0.0, -1.0 if self._offset() > 0 else 1.0, 0.0)
            return RUNNING

        # push
        if progress >= self.distance:
            c.base.stop()
            self.phase, self.t_release = "release", self.now
            return RUNNING
        if progress > self.best + 0.02:
            self.best, self.t_best = progress, self.now
        elif self.now - self.t_best > self.NO_PROGRESS_S:
            return self.fail("no_progress", **info)
        corr = float(np.clip(1.5 * err, -0.4 * self.SPEED, 0.4 * self.SPEED))
        off = self._offset()
        side = 0.0 if abs(off) < 2 * self.CENTRE_TOL else (-1.0 if off > 0 else 1.0)
        self._drive(self.SPEED, side, corr)
        return RUNNING

    def _offset(self) -> float:
        """Signed distance of the chassis from the push line (positive = to the left of it)."""
        left = np.array([-self.dir[1], self.dir[0]])
        return float((self.ctx.base.get_robot_position()[:2] - self.p0) @ left)

    def _drive(self, forward, strafe_left, rotate_ccw):
        """Mecanum mix: forward, sideways (left positive) and rotation (counter-clockwise positive)."""
        f, s, r = forward, strafe_left, rotate_ccw
        self.ctx.base._set_wheels(f + s + r, f - s - r, f - s + r, f + s - r)


# =====================================================================
# home_arm
# =====================================================================

class HomeArm(Skill):
    name = "home_arm"
    timeout_s = 3.0
    DURATION = 1.0            # legacy RESETTING

    def update(self):
        self.ctx.base.stop()
        self.ctx.arm.home()
        if self.elapsed >= self.DURATION:
            return self.ok("home")
        return RUNNING


SKILL_LIBRARY = {cls.name: cls for cls in
                 (NavigateTo, Grasp, Lift, Deposit, BackOff, HomeArm)}

# Task templates: how a task chosen by the orchestrator expands into
# skills. The orchestrator decides WHAT to do; templates fix HOW.
TASK_TEMPLATES = {
    "pick_and_place": ["navigate_to", "grasp", "lift", "deposit", "home_arm"],
}
