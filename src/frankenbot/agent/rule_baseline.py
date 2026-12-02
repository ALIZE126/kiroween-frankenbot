"""A hand-written baseline for the High-Level Agent: "if a ball is blocked, push the crate away first".

Purpose: an honest opponent for the LLM planner. `RulePlanner` (task_planner.py) never pushes, which
only shows that an agent with push_object beats one without it. This class is what an engineer would
write by hand with the same skills and the same observation:

  plan        every floor ball, nearest first; a ball that is blocked gets a push_object of its blocker
              in front of it (the push is simulated on the planner grid: it must make the ball dockable,
              leave every other ball dockable, not sweep over a ball or another crate, and leave a
              reachable spot behind the crate for the chassis)
  failure     a failed push is retried in the next best direction; any other failed step is retried
              once, then skipped (or re-planned when the ball turned out to be blocked)
  world       "no longer reachable" -> re-plan with a push; moved / reachable again -> carry on
  completion  balls left on the floor -> plan once more (at most twice), else finish

What it cannot do, by construction: read the instruction. It has no way to know which balls to leave
alone, in which order to collect them, that crates must not be moved, or that the operator changed
their mind. Those are the cases where a language model is supposed to help; the comparison scripts
measure that from MuJoCo ground truth.
"""

from __future__ import annotations

import math
from typing import Dict, List, Optional, Sequence, Tuple

from frankenbot.agent.skill_agent import PUSH_STANDOFF_M      # where the skill parks the chassis behind the crate
from frankenbot.agent.skill_interface import DIRECTIONS
from frankenbot.agent.task_plan import Subtask
from frankenbot.agent.task_planner import PlannerResult

MODULE = 0.4                         # edge of one furniture module / crate
PUSH_DISTANCES = (0.6, 0.9, 1.2, 1.5)
CRATE_CLEAR = 0.47                   # Chebyshev centre distance below which two crates would touch
BALL_CLEAR = 0.35                    # a swept crate must stay this far from any floor ball
BOUND = 3.6                          # crate centres stay inside the room
MAX_COMPLETION_ROUNDS = 2


class RulePushPlanner:
    name = "rule-push"

    def __init__(self):
        from frankenbot.navigation.reachability import PlannerGrid
        self.grid = PlannerGrid()
        self._results: Dict[int, PlannerResult] = {}
        self._next = 0
        self.tried: set = set()              # (crate, direction) pairs whose push failed
        self.retried: set = set()            # step ids already retried once
        self.completion_rounds = 0
        self.unfixable: List[str] = []       # balls the rules gave up on

    # ---------------------------------------------------------------- planner interface
    def pending(self) -> List[dict]:
        return []

    def poll(self, rid: int) -> Optional[PlannerResult]:
        return self._results.pop(rid, None)

    def submit(self, kind, payload, facts, known_ids, existing_ids, frames=None, extras=None) -> int:
        self._next += 1
        res = PlannerResult(kind=kind, ok=True, source="rule", request_id=self._next, attempts=0)
        obs = payload["observation"]
        event = payload.get("event") or {}
        plan = payload.get("plan") or []
        running = [s for s in plan if s.get("status") == "running"]
        exclude = {o["id"] for o in obs["objects"] if any(o["id"] in s.get("do", "") for s in running)}
        prev = running[-1]["id"] if running else None
        existing = list(existing_ids)

        def replan(why: str, step_id: str = "") -> None:
            steps = self.plan_all(obs, existing, exclude, prev)
            if steps:
                res.decision, res.steps, res.reason, res.step_id = "replan", steps, why, step_id
            else:
                res.decision, res.reason, res.step_id = "skip", why + " (nothing left to plan)", step_id

        if kind == "plan":
            res.decision = "plan"
            res.reply = "(rule-push planner: nearest first, push a blocking crate away; the instruction text is not read)"
            res.steps = self.plan_all(obs, existing)
        elif kind == "completion":
            left = [o for o in obs["objects"] if o.get("location") == "floor" and o["id"] not in self.unfixable]
            self.completion_rounds += 1
            if left and self.completion_rounds <= MAX_COMPLETION_ROUNDS:
                steps = self.plan_all(obs, existing)
                if steps:
                    res.decision, res.steps, res.reason = "replan", steps, "balls are still on the floor"
                else:
                    res.decision, res.reason = "finish", "nothing more the rules can do"
            else:
                res.decision, res.reason = "finish", "all planned steps ran"
        elif event.get("type") == "skill_failed":
            sid = event.get("step_id", "")
            skill, args = _parse_call((event.get("report") or {}).get("call", ""))
            if skill == "push_object" and len(args) >= 2:
                self.tried.add((args[0], args[1]))
                replan("push failed, trying another direction", sid)
            else:
                ball = next((o for o in obs["objects"] if args and o["id"] == args[0]), None)
                if ball is not None and ball.get("location") == "floor" and not ball.get("reachable") \
                        and ball.get("blocked_by"):
                    replan("the ball is blocked", sid)
                elif sid not in self.retried:
                    self.retried.add(sid)
                    res.decision, res.reason, res.step_id = "retry", "retry once", sid
                else:
                    res.decision, res.reason, res.step_id = "skip", "failed twice", sid
        elif event.get("type") == "world_changed" and "no longer reachable" in event.get("detail", ""):
            steps = self.plan_all(obs, existing, exclude, prev)
            if any(s.skill == "push_object" for s in steps):
                res.decision, res.steps, res.reason = "replan", steps, "a ball became blocked: push the crate away"
            else:
                res.decision, res.reason = "continue", "blocked and no push helps"
        elif event.get("type") == "plan_blocked":
            res.decision, res.reason = "skip", "dropping steps that depend on a failed step"
        else:
            res.decision, res.reason = "continue", "nothing to change"
        self._results[self._next] = res
        return self._next

    # ---------------------------------------------------------------- planning
    def plan_all(self, obs: dict, existing_ids: Sequence[str], exclude: Sequence[str] = (),
                 prev_id: Optional[str] = None) -> List[Subtask]:
        balls = [o for o in obs["objects"] if o["id"] not in exclude]
        held = [o for o in balls if o.get("location") == "held"]
        floor = [o for o in balls if o.get("location") == "floor"]
        free = sorted((o for o in floor if o.get("reachable")),
                      key=lambda o: o["path_length_m"] if o.get("path_length_m") is not None else 1e9)
        blocked = [o for o in floor if not o.get("reachable")]
        steps: List[Subtask] = []
        state = {"prev": prev_id, "n": 0}

        def add(skill: str, args: Dict[str, str], why: str):
            state["n"] += 1
            sid = f"r{len(existing_ids) + state['n']}"
            steps.append(Subtask(id=sid, skill=skill, args=args,
                                 depends_on=[state["prev"]] if state["prev"] else [], why=why))
            state["prev"] = sid

        for o in held:
            add("place_in_bin", {"object_id": o["id"]}, "ball in hand (rule)")
        for o in free:
            for skill in ("navigate_to_object", "pick_object", "place_in_bin"):
                add(skill, {"object_id": o["id"]}, "nearest-first (rule)")
        for o in blocked:
            cand = None
            for crate in o.get("blocked_by") or []:
                cand = self.best_push(obs, crate, tuple(o["xy"]))
                if cand:
                    break
            if cand is None:
                if o["id"] not in self.unfixable:
                    self.unfixable.append(o["id"])
                continue
            crate, direction, dist = cand
            add("push_object", {"object_id": crate, "direction": direction, "distance_m": f"{dist:g}"},
                f"clear the way to {o['id']} (rule)")
            for skill in ("navigate_to_object", "pick_object", "place_in_bin"):
                add(skill, {"object_id": o["id"]}, "after the push (rule)")
        return steps

    # ---------------------------------------------------------------- push choice
    def best_push(self, obs: dict, crate_id: str, ball_xy: Tuple[float, float]):
        """(crate, direction, distance) of the shortest push that frees the ball, or None."""
        crates = {o["id"]: (float(o["xy"][0]), float(o["xy"][1])) for o in obs["obstacles"]}
        info = next((o for o in obs["obstacles"] if o["id"] == crate_id), None)
        if info is None or info.get("stacked"):
            return None
        fixed = _fixed_points(obs)
        robot = tuple(obs["robot"]["xy"])
        c = crates[crate_id]
        others = [p for k, p in crates.items() if k != crate_id]
        floor_balls = [tuple(o["xy"]) for o in obs["objects"] if o.get("location") == "floor"]
        reachable_balls = [tuple(o["xy"]) for o in obs["objects"]
                           if o.get("location") == "floor" and o.get("reachable")]
        g = self.grid
        occ_now = g.occupancy(fixed + list(crates.values()))
        reach_now = g.reachable(occ_now, robot)
        for dist in PUSH_DISTANCES:
            for name, (dx, dy) in DIRECTIONS.items():
                if (crate_id, name) in self.tried:
                    continue
                dest = (c[0] + dx * dist, c[1] + dy * dist)
                if abs(dest[0]) > BOUND or abs(dest[1]) > BOUND:
                    continue
                if not _sweep_free(c, (dx, dy), dist, fixed + others, floor_balls):
                    continue
                behind = (c[0] - dx * PUSH_STANDOFF_M, c[1] - dy * PUSH_STANDOFF_M)
                cell = g.cell(*behind)
                if not g.in_bounds(cell) or occ_now[cell] or not reach_now[cell]:
                    continue
                occ_after = g.occupancy(fixed + others + [dest])
                reach_after = g.reachable(occ_after, robot)
                if not g.dock_candidates(ball_xy, occ_after, reach_after):
                    continue
                if any(not g.dock_candidates(b, occ_after, reach_after) for b in reachable_balls):
                    continue                                    # the push would cut off another ball
                return crate_id, name, dist
        return None


# ------------------------------------------------------------------------ helpers
def _parse_call(call: str) -> Tuple[str, List[str]]:
    if "(" not in call:
        return call, []
    skill, rest = call.split("(", 1)
    return skill.strip(), [a.strip() for a in rest.rstrip(")").split(",") if a.strip()]


def _fixed_points(obs: dict) -> List[Tuple[float, float]]:
    """Furniture modules (0.4 m squares) rebuilt from the map's rectangles."""
    pts = []
    for f in obs["map"]["fixed_obstacles"]:
        x0, y0, x1, y1 = f["rect"]
        nx, ny = max(1, round((x1 - x0) / MODULE)), max(1, round((y1 - y0) / MODULE))
        for i in range(nx):
            for j in range(ny):
                pts.append((x0 + MODULE * (i + 0.5), y0 + MODULE * (j + 0.5)))
    return pts


def _sweep_free(start, d, dist, obstacles, balls) -> bool:
    n = max(1, int(dist / 0.1))
    for k in range(1, n + 1):
        p = (start[0] + d[0] * dist * k / n, start[1] + d[1] * dist * k / n)
        for q in obstacles:
            if max(abs(p[0] - q[0]), abs(p[1] - q[1])) < CRATE_CLEAR:
                return False
        for b in balls:
            if math.hypot(p[0] - b[0], p[1] - b[1]) < BALL_CLEAR:
                return False
    return True
