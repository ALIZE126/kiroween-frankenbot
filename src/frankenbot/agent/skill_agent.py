"""Skill-Level Agent.

Takes a SkillCall from the high level, checks its preconditions against the
real robot state, runs it by sequencing the existing primitive skills
(agent/skills.py, which drive the unchanged A* planner and arm controller),
and returns a SkillReport.

What it does on its own (local recovery, a small fixed budget per call):
  navigate_to_object   dock unreachable -> try the next reachable dock;
                       target moved -> re-plan to its new position;
                       stuck / start blocked -> back off, then re-plan
  pick_object          grasp missed or ball dropped -> re-dock and grasp again

What it does not do: change the task. When the local budget is used up, or
when the problem needs a different plan (target unreachable, ball in the wrong
bin, ball missed the bin), it reports failure with a diagnosis and lets the
high-level agent decide.

Every call is non-blocking: tick() is called once per physics step and returns
None while running.
"""

from __future__ import annotations

import math
from typing import Dict, List, Optional

import numpy as np

from frankenbot.agent.skill_interface import (DIRECTIONS, SKILL_SPECS, PreconditionResult, SkillCall, SkillReport,
                                   evaluate_preconditions)
from frankenbot.agent.skills import (BackOff, Deposit, Grasp, HomeArm, Lift, NavigateTo, PushForward, RUNNING, Skill,
                          SkillContext, SkillResult, SkillStatus, handle, obstacle_list, obstacle_map)
from frankenbot.navigation.docking import get_cube_obstacles
from frankenbot.navigation.reachability import PlannerGrid

LOCAL_BUDGET = {"navigate_to_object": 3, "pick_object": 2, "navigate_to_region": 2, "push_object": 1}
SCAN_STEP_DEG = 30.0        # turn this far, stop, take one camera frame
SCAN_STEP_TIMEOUT_S = 4.0
SCAN_TIMEOUT_S = 45.0
SCAN_TURN_SPEED = 1.0
SCAN_TURN_CLEAR_M = 0.62    # no known obstacle centre closer than this to the chassis centre (turning circle)
PUSH_STANDOFF_M = 0.60      # crate centre to the robot start point behind it (outside the planner's inflation)


# =====================================================================
# Real-state facts (the runtime counterpart of SymbolicFacts)
# =====================================================================

class RuntimeFacts:
    """Answers predicate questions from the robot's own state and sensing."""

    def __init__(self, agent: "SkillAgent"):
        self.a = agent

    def holding(self):
        return self.a.ctx.world.holding

    def docked_at(self):
        return self.a.ctx.world.docked_at

    def obj(self, object_id):
        w = self.a.ctx.world
        o = w.objects.get(object_id)
        if o is None:
            return None
        loc = w.locate(object_id)
        d = {"location": {"carried": "held"}.get(loc, "in_bin" if loc.startswith("bin_") else loc),
             "color": o.color}
        if loc == "floor":
            diag = self.a.diagnose_reach(object_id)
            d["reachable"] = diag["reachable"]
            d["blocked_by"] = diag["blocked_by"]
        return d

    def regions(self):
        return set(self.a.regions)

    def crate(self, crate_id):
        obstacle_map(self.a.ctx)                         # makes sure a source exists
        return self.a.ctx.obstacles.crate(crate_id)

    def turn_space(self) -> bool:
        return self.a.turn_space()


# =====================================================================
# Go to a point (for navigate_to_region)
# =====================================================================

class GoToPoint(Skill):
    """Plan with A* and follow the path to a fixed point. Same loop as NavigateTo."""
    name = "go_to_point"
    POS_TOLERANCE = 0.12
    STUCK_WINDOW_S = 6.0

    def __init__(self, ctx, goal_xy, label):
        super().__init__(ctx, label)
        self.goal = np.array([goal_xy[0], goal_xy[1], 0.0])
        self.label = label

    def on_start(self):
        c = self.ctx
        c.world.docked_at = None
        dist = float(np.linalg.norm(c.base.get_robot_position()[:2] - self.goal[:2]))
        self.timeout_s = 30.0 + 15.0 * dist
        self.phase, self.wps, self.i = "start", [], 0
        self._anchor = (self.now, c.base.get_robot_position()[:2].copy())

    def update(self):
        c = self.ctx
        if self.phase == "start":
            c.base.stop()
            if c.planner.is_planning():
                return RUNNING
            c.planner.consume_plan_result()
            if not c.planner.start_async_plan(c.base.get_robot_position(), self.goal, obstacle_list(c)):
                return RUNNING
            self.phase = "planning"
            return RUNNING
        if self.phase == "planning":
            c.base.stop()
            if not c.planner.is_plan_ready():
                return RUNNING
            self.wps = c.planner.consume_plan_result() or []
            plan = c.planner.last_plan
            gap = float(np.linalg.norm(c.base.get_robot_position()[:2] - self.goal[:2]))
            if plan is None or not plan.get("success", False):
                return self.ok("already_there") if gap < 0.2 else self.fail("no_path", gap_m=round(gap, 2))
            self.phase = "follow"
            self._anchor = (self.now, c.base.get_robot_position()[:2].copy())
            return RUNNING
        if self.i >= len(self.wps):
            c.base.stop()
            return self.ok("arrived")
        if c.base.move_toward_position_simple(self.wps[self.i], pos_tolerance=self.POS_TOLERANCE):
            self.i += 1
        if self.now - self._anchor[0] >= self.STUCK_WINDOW_S:
            xy = c.base.get_robot_position()[:2]
            if float(np.linalg.norm(xy - self._anchor[1])) < 0.03:
                return self.fail("stuck")
            self._anchor = (self.now, xy.copy())
        return RUNNING


# =====================================================================
# The agent
# =====================================================================

class SkillAgent:
    def __init__(self, ctx: SkillContext, regions: Optional[Dict[str, List[float]]] = None):
        self.ctx = ctx
        self.regions = dict(regions or {})
        self.grid = PlannerGrid()
        self.facts = RuntimeFacts(self)
        self.call: Optional[SkillCall] = None
        self.report: Optional[SkillReport] = None
        self.current: Optional[Skill] = None
        self.stage = ""
        self.budget = 0
        self._dock_tried: List[tuple] = []
        self._t0 = 0.0
        self.history: List[SkillReport] = []

    # ---------------------------------------------------------- diagnosis
    def diagnose_reach(self, object_id: str) -> Dict:
        """Can the robot dock beside this ball? If not, which movable obstacles are to blame?"""
        c = self.ctx
        pos = c.world.position(object_id)
        obstacles = {k: (float(v[0]), float(v[1])) for k, v in obstacle_map(c).items()}
        movable = [k for k in c.obstacles.movable() if k in obstacles]
        occ = self.grid.occupancy(obstacles.values())
        start = tuple(c.base.get_robot_position()[:2])
        dist = self.grid.distance_field(occ, start)
        best = self.grid.best_dock((float(pos[0]), float(pos[1])), occ, dist, exclude=self._dock_tried)
        out = {"reachable": best is not None, "dock": None if best is None else best[0],
               "path_m": None if best is None else round(best[1], 1), "blocked_by": []}
        if best is None:
            ever = self.grid.best_dock((float(pos[0]), float(pos[1])), occ, dist)
            if ever is None:
                out["blocked_by"] = self.grid.blockers_of(obstacles, movable, start, (float(pos[0]), float(pos[1])))
        return out

    # ---------------------------------------------------------- API
    @property
    def busy(self) -> bool:
        return self.call is not None and self.report is not None and self.report.execution_status == "running"

    def check(self, call: SkillCall) -> List[PreconditionResult]:
        return evaluate_preconditions(call.skill, call.args, self.facts)

    def start(self, call: SkillCall) -> Optional[SkillReport]:
        """Begin a call. Returns a finished 'rejected' report if its preconditions fail."""
        c = self.ctx
        self.call = call
        self._dock_tried = []
        self._t0 = float(c.data.time)
        self.report = SkillReport(call.id, call.skill, dict(call.args), call.subgoal,
                                  t_start=self._t0, execution_status="running")
        bad = self._bad_args(call)
        if bad:
            return self._finish("rejected", failure="bad_arguments", outcome={"detail": bad})
        pre = self.check(call)
        self.report.preconditions = pre
        unmet = [p for p in pre if not p.satisfied]
        if unmet:
            return self._finish("rejected", failure="preconditions_not_met",
                                outcome={"unmet": [p.name for p in unmet]})
        self.budget = LOCAL_BUDGET.get(call.skill, 0)
        self.stage = "begin"
        self.current = None
        return None

    @staticmethod
    def _bad_args(call: SkillCall) -> str:
        spec = SKILL_SPECS.get(call.skill)
        if spec is None:
            return f"unknown skill {call.skill!r}"
        if set(call.args) != set(spec.params):
            return f"arguments must be exactly {sorted(spec.params)}"
        if "direction" in call.args and call.args["direction"] not in DIRECTIONS:
            return f"direction must be one of {sorted(DIRECTIONS)}"
        for key in ("distance_m", "seconds", "max_turn_deg"):
            if key in call.args:
                try:
                    float(call.args[key])
                except ValueError:
                    return f"{key} must be a number"
        return ""

    def cancel(self):
        if self.current is not None:
            self.current.cancel()
        self.ctx.base.stop()
        if self.report is not None and self.report.execution_status == "running":
            self._finish("failed", failure="cancelled", outcome={})

    def tick(self) -> Optional[SkillReport]:
        """One physics step. Returns the report when the call has finished, else None."""
        if self.report is None or self.report.execution_status != "running":
            return None
        fn = getattr(self, f"_run_{self.call.skill}")
        return fn()

    # ---------------------------------------------------------- bookkeeping
    FAILURE_CATEGORY = {"unreachable": "route_blocked", "no_path": "route_blocked", "path_blocked": "route_blocked",
                        "start_blocked": "route_blocked", "no_approach": "route_blocked", "stuck": "motion",
                        "timeout": "motion", "grasp_miss": "grasp", "object_dropped": "grasp",
                        "weld_unavailable": "grasp", "wrong_bin": "placement", "no_progress": "push_dynamics",
                        "crate_off_line": "push_dynamics", "crate_toppled": "push_dynamics",
                        "preconditions_not_met": "precondition", "bad_arguments": "bad_call",
                        "constraint_guard": "task_constraint", "cancelled": "cancelled"}

    def _finish(self, status, failure=None, outcome=None) -> SkillReport:
        r = self.report
        r.execution_status = status
        r.failure_reason = failure
        r.observed_outcome = dict(outcome or {})
        if failure:
            r.failure_category = self.FAILURE_CATEGORY.get(str(failure).split(":")[0], "other")
            r.remaining_local_options = max(0, int(getattr(self, "budget", 0) or 0))
            r.affected_subgoal = self.call.args.get("object_id")
        r.t_end = float(self.ctx.data.time)
        r.sim_duration_s = r.t_end - r.t_start
        self.ctx.base.stop()
        self.history.append(r)
        self.current = None
        return r

    def _recovered(self, reason, action, result):
        self.report.local_recoveries.append(
            {"reason": reason, "action": action, "result": result, "t": round(float(self.ctx.data.time), 1)})
        print(f"[skill-agent] local recovery: {self.call.describe()} {reason} -> {action} ({result})")

    def _pos(self, oid):
        p = self.ctx.world.position(oid)
        return None if p is None else [round(float(p[0]), 2), round(float(p[1]), 2)]

    def _body_xy(self, name):
        obstacle_map(self.ctx)
        p, _ = self.ctx.obstacles.pose(name)
        return None if p is None else [round(float(p[0]), 2), round(float(p[1]), 2)]

    def _step(self, prim: Skill) -> Optional[SkillResult]:
        """Run one primitive; returns its result when done, None while running."""
        if self.current is not prim:
            self.current = prim
            err = prim.precondition_error()
            if err is not None:
                return SkillResult(SkillStatus.FAILED, f"precondition:{err}", {})
            prim.start()
        res = prim.tick()
        if res.status == SkillStatus.RUNNING:
            return None
        self.current = None
        return res

    # ---------------------------------------------------------- navigate_to_object
    def _run_navigate_to_object(self):
        oid = self.call.args["object_id"]
        if self.stage == "begin":
            diag = self.diagnose_reach(oid)
            if not diag["reachable"]:
                return self._finish("failed", "unreachable",
                                    {"object": oid, "blocked_by": diag["blocked_by"],
                                     "object_xy": self._pos(oid), "tried_docks": len(self._dock_tried)})
            self._dock_tried.append(diag["dock"])
            self.prim = NavigateTo(self.ctx, oid, dock=diag["dock"])
            self.stage = "nav"
        if self.stage == "backoff":
            res = self._step(self.prim)
            if res is None:
                return None
            self.stage = "begin"
            return None
        res = self._step(self.prim)
        if res is None:
            return None
        if res.status == SkillStatus.SUCCEEDED:
            xy = self.ctx.base.get_robot_position()[:2]
            return self._finish("succeeded", outcome={
                "docked_at": oid, "object_xy": self._pos(oid), "dock_reason": res.reason,
                "robot_xy": [round(float(xy[0]), 2), round(float(xy[1]), 2)],
                "path_m": (self.ctx.planner.last_plan or {}).get("waypoints") and
                round(float(sum(np.linalg.norm(np.array(a[:2]) - np.array(b[:2]))
                                for a, b in zip(self.ctx.planner.last_plan["waypoints"],
                                                self.ctx.planner.last_plan["waypoints"][1:]))), 1)})
        reason = res.reason
        if self.budget <= 0:
            return self._finish("failed", reason, {"object": oid, "object_xy": self._pos(oid), **res.info})
        if reason in ("target_moved", "no_path", "timeout", "path_blocked"):
            self.budget -= 1
            if reason == "no_path":
                self._recovered(reason, "choose another reachable dock", "retrying")
            elif reason == "path_blocked":
                self._recovered(reason, f"new obstacle on the path at {res.info.get('blocked_at')}: "
                                        "re-check reachability, choose a dock and route around it", "retrying")
            else:
                self._recovered(reason, "re-plan from the current positions", "retrying")
            self.stage = "begin"
            return None
        if reason in ("stuck", "start_blocked"):
            self.budget -= 1
            self._recovered(reason, "back off, then re-plan", "retrying")
            self.prim = BackOff(self.ctx, oid)
            self.stage = "backoff"
            return None
        return self._finish("failed", reason, {"object": oid, "object_xy": self._pos(oid), **res.info})

    # ---------------------------------------------------------- pick_object
    def _run_pick_object(self):
        oid = self.call.args["object_id"]
        if self.stage == "begin":
            self.prim = Grasp(self.ctx, oid)
            self.stage = "grasp"
        if self.stage in ("grasp", "lift"):
            res = self._step(self.prim)
            if res is None:
                return None
            if res.status == SkillStatus.SUCCEEDED:
                if self.stage == "grasp":
                    self.prim, self.stage = Lift(self.ctx, oid), "lift"
                    return None
                return self._finish("succeeded", outcome={"holding": oid, "object_z_m": res.info.get("z")})
            reason = res.reason
            if self.budget > 0 and reason in ("grasp_miss", "object_dropped", "timeout", "weld_unavailable"):
                self.budget -= 1
                self._recovered(reason, "re-dock beside the ball and grasp again", "retrying")
                self.ctx.arm.detach_ball(handle(self.ctx, oid))
                self.ctx.arm.open_gripper()
                self.ctx.arm.home()
                self.ctx.world.holding = None
                self.ctx.world.docked_at = None
                self.prim = NavigateTo(self.ctx, oid, dock=None)
                self.stage = "redock"
                return None
            return self._release_failed_pick(oid, reason, res.info)
        if self.stage == "redock_backoff":
            res = self._step(self.prim)
            if res is None:
                return None
            self.prim, self.stage = NavigateTo(self.ctx, oid, dock=None), "redock"
            return None
        if self.stage == "redock":
            res = self._step(self.prim)
            if res is None:
                return None
            if res.status == SkillStatus.SUCCEEDED:
                self.stage = "begin"
                return None
            if res.reason in ("start_blocked", "stuck") and self.budget > 0:
                # the missed grasp left the robot inside an obstacle's inflation (e.g. close to a rack): A* cannot
                # start there, so back off first (same recovery navigate_to_object uses)
                self.budget -= 1
                self._recovered(f"redock_{res.reason}", "back off, then re-dock", "retrying")
                self.prim, self.stage = BackOff(self.ctx, oid), "redock_backoff"
                return None
            self.ctx.world.docked_at = None
            return self._release_failed_pick(oid, f"redock_{res.reason}", {})

    def _release_failed_pick(self, oid, reason, info):
        """A pick that gave up must not leave a weld or a 'holding' flag behind."""
        self.ctx.arm.detach_ball(handle(self.ctx, oid))
        self.ctx.arm.open_gripper()
        self.ctx.arm.home()
        self.ctx.world.holding = None
        return self._finish("failed", reason, {"object": oid, "object_xy": self._pos(oid), **info})

    # ---------------------------------------------------------- place_in_bin
    def _run_place_in_bin(self):
        oid = self.call.args["object_id"]
        if self.stage == "begin":
            self.prim, self.stage = Deposit(self.ctx, oid), "deposit"
        res = self._step(self.prim)
        if res is None:
            return None
        if self.stage == "deposit":
            if res.status == SkillStatus.SUCCEEDED:
                self.outcome = {"object": oid, "result": res.reason, **res.info}
                self.prim, self.stage = HomeArm(self.ctx, oid), "home"
                return None
            return self._finish("failed", res.reason, {"object": oid, "object_xy": self._pos(oid), **res.info})
        if res.status == SkillStatus.SUCCEEDED:
            matches = self.outcome["result"] == "in_bin"
            if not matches:
                return self._finish("failed", "wrong_bin", {**self.outcome, "bin_matches": False})
            return self._finish("succeeded", outcome={**self.outcome, "bin_matches": True})
        return self._finish("failed", res.reason, self.outcome)

    # ---------------------------------------------------------- retreat
    def _run_retreat(self):
        if self.stage == "begin":
            self.prim, self.stage = BackOff(self.ctx, None), "retreat"
        res = self._step(self.prim)
        if res is None:
            return None
        self.ctx.world.docked_at = None
        if res.status == SkillStatus.SUCCEEDED:
            xy = self.ctx.base.get_robot_position()[:2]
            return self._finish("succeeded", outcome={"robot_xy": [round(float(xy[0]), 2), round(float(xy[1]), 2)]})
        return self._finish("failed", res.reason, {})

    # ---------------------------------------------------------- navigate_to_region
    def _run_navigate_to_region(self):
        region = self.call.args["region"]
        if self.stage == "begin":
            self.prim, self.stage = GoToPoint(self.ctx, self.regions[region], region), "go"
        res = self._step(self.prim)
        if res is None:
            return None
        if res.status == SkillStatus.SUCCEEDED:
            xy = self.ctx.base.get_robot_position()[:2]
            return self._finish("succeeded", outcome={"region": region, "robot_xy": [round(float(xy[0]), 2), round(float(xy[1]), 2)]})
        if self.budget > 0 and res.reason in ("stuck", "timeout"):
            self.budget -= 1
            self._recovered(res.reason, "re-plan", "retrying")
            self.stage = "begin"
            return None
        return self._finish("failed", res.reason, {"region": region})

    # ---------------------------------------------------------- wait
    def _run_wait(self):
        sec = float(self.call.args["seconds"])
        self.ctx.base.stop()
        if float(self.ctx.data.time) - self._t0 >= sec:
            return self._finish("succeeded", outcome={"waited_s": round(sec, 1)})
        return None

    # ---------------------------------------------------------- scan
    def turn_space(self) -> bool:
        xy = self.ctx.base.get_robot_position()[:2]
        return all(float(np.linalg.norm(np.asarray(v[:2]) - xy)) >= SCAN_TURN_CLEAR_M
                   for v in obstacle_map(self.ctx).values())

    def _contact(self) -> Optional[str]:
        """Declared own-body contact sensor: the chassis/wheels touch something other than the floor."""
        import mujoco
        m, d = self.ctx.model, self.ctx.data
        ch = m.body("chassis").id
        for i in range(d.ncon):
            con = d.contact[i]
            for a, b in ((con.geom1, con.geom2), (con.geom2, con.geom1)):
                ba = m.geom_bodyid[a]
                root = ba
                while root > 0 and root != ch:
                    root = m.body_parentid[root]
                if root == ch and m.geom_bodyid[b] != 0:
                    nm = mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_BODY, int(m.geom_bodyid[b])) or ""
                    if not nm.startswith("ball_"):
                        return "contact"
        return None

    def _run_scan(self):
        """Turn in place in SCAN_STEP_DEG steps up to max_turn_deg, one camera frame after each step; stop
        early when an observed ball matches the query. Bounded by angle, time and number of frames."""
        c = self.ctx
        q = self.call.args["query"].strip().lower()
        if self.stage == "begin":
            if c.sensors is None:
                return self._finish("failed", "no_camera", {"detail": "scan needs perception_mode=ideal-local"})
            self.total = float(self.call.args["max_turn_deg"])
            self.turned, self.frames, self.found = 0.0, [], []
            self.yaw0 = float(c.base.get_robot_yaw())
            self.stage = "look"
        if float(c.data.time) - self._t0 > SCAN_TIMEOUT_S:
            return self._scan_done("timeout")
        if self.stage == "look":
            c.base.stop()
            try:
                obs = c.sensors.sense(reason=f"scan {self.call.id}")
            except Exception as e:
                return self._finish("failed", "camera_failed", {"detail": str(e)[:160], "frames": self.frames})
            ws = c.sensors.ws
            seen = [ws.track_of(d.handle) for d in obs.detections]
            self.frames.append({"frame_id": obs.frame_id, "t": round(obs.sim_time, 2),
                                "yaw_deg": round(math.degrees(obs.robot_pose[2]), 1), "seen": seen})
            match = [t for t in seen if t and ws.tracks[t].category == "ball"
                     and (q == "any" or ws.tracks[t].color == q)]
            self.found = sorted(set(self.found) | set(match))
            if match and q != "any":
                return self._scan_done("found")
            if self.turned >= self.total - 3.0:
                return self._scan_done("done")
            self.step_goal = max(5.0, min(SCAN_STEP_DEG, self.total - self.turned))
            self.step_yaw0, self.step_t0 = float(c.base.get_robot_yaw()), float(c.data.time)
            self.stage = "turn"
            return None
        if self.stage == "settle":
            c.base.stop()
            if float(c.data.time) - self.settle_t >= 0.3:      # let the chassis stop swaying before the frame
                self.stage = "look"
            return None
        # turn one step (counter-clockwise), watching own-body contact
        if self._contact():
            c.base.stop()
            return self._finish("failed", "contact", {"turned_deg": round(self.turned, 1), "frames": self.frames,
                                                      "found": self.found})
        done = abs(c.base.wrap_angle(float(c.base.get_robot_yaw()) - self.step_yaw0))
        if math.degrees(done) >= self.step_goal - 1.0 or float(c.data.time) - self.step_t0 > SCAN_STEP_TIMEOUT_S:
            c.base.stop()
            self.turned += math.degrees(done)
            self.settle_t = float(c.data.time)
            self.stage = "settle"
            return None
        c.base.rotate_left(SCAN_TURN_SPEED)          # ~32 deg/s on this base
        return None

    def _scan_done(self, why):
        self.ctx.base.stop()
        out = {"result": "found" if self.found else "not_found", "query": self.call.args["query"],
               "turned_deg": round(self.turned, 1), "frames": self.frames, "found": self.found,
               "stopped": why}
        if not self.found:
            out["hint"] = "nothing matching was seen from here; another observation point may be needed"
        return self._finish("succeeded", outcome=out)

    # ---------------------------------------------------------- push_object
    def _run_push_object(self):
        cid = self.call.args["object_id"]
        d = np.array(DIRECTIONS[self.call.args["direction"]], dtype=float)
        dist = float(self.call.args["distance_m"])
        pos = self._body_xy(cid)
        if self.stage == "begin":
            if pos is None:
                return self._finish("failed", "crate_missing", {"object": cid})
            start = np.array(pos) - d * PUSH_STANDOFF_M
            lo, hi = self.ctx.planner.world_min, self.ctx.planner.world_max
            if not (lo < start[0] < hi and lo < start[1] < hi):
                return self._finish("failed", "no_approach", {"object": cid, "crate_xy": pos,
                                                              "detail": "the spot behind the crate is outside the map"})
            self.prim = GoToPoint(self.ctx, start, f"behind {cid}")
            self.stage = "approach"
        if self.stage == "approach":
            res = self._step(self.prim)
            if res is None:
                return None
            if res.status == SkillStatus.SUCCEEDED:
                self.prim = PushForward(self.ctx, cid, d, dist)
                self.stage = "push"
                return None
            if res.reason in ("stuck", "timeout") and self.budget > 0:
                self.budget -= 1
                self._recovered(res.reason, "re-plan the approach", "retrying")
                self.stage = "begin"
                return None
            reason = "no_approach" if res.reason == "no_path" else res.reason
            return self._finish("failed", reason, {"object": cid, "crate_xy": pos,
                                                   "detail": "cannot get behind the crate" if reason == "no_approach" else ""})
        res = self._step(self.prim)
        if res is None:
            return None
        if res.status == SkillStatus.SUCCEEDED:
            self.ctx.world.docked_at = None
            return self._finish("succeeded", outcome={"object": cid, **res.info})
        return self._finish("failed", res.reason, {"object": cid, **res.info})
