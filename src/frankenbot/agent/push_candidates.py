"""Push candidates: which (crate, direction, distance) pushes are geometrically possible, and what
each would do to the rest of the task.

Pure geometry on the planner's own grid (navigation/reachability.PlannerGrid, same inflation as A*)
and on copies of the obstacle positions; nothing here touches mjData, so it can also run in the
planner's worker thread to check a model's answer.

For one candidate it checks
  approach   the spot behind the crate where push_object parks the chassis (PUSH_STANDOFF_M) is in
             the map, outside every other obstacle's inflation, and reachable from the robot
  crate      the crate's whole swept footprint stays clear of furniture modules, other crates,
             walls and floor balls
  chassis    the robot's swept footprint, from the approach spot to where it stops pushing, stays
             clear of everything except the pushed crate (that contact is the point of the push)
  after      with the crate at its predicted end position and the robot backed off, which of the
             goal balls still have a reachable docking spot (and how far)

Categories: physically_infeasible (an exclusion reason above), feasible_with_downside (possible,
but the target stays blocked or another goal ball is cut off) and feasible. Task rules that depend
on what the crate looks like (for example a warning marking) are NOT applied here: this module
never sees them. The estimate says nothing about friction, slip or the crate rotating; those are
listed under `unverified`.
"""

from __future__ import annotations

import math
from typing import Dict, Iterable, List, Optional, Sequence, Tuple

import numpy as np

from frankenbot.agent.skill_agent import PUSH_STANDOFF_M
from frankenbot.agent.skill_interface import DIRECTIONS, PUSH_MAX_M, PUSH_MIN_M

DEFAULT_DISTANCES = (0.5, 0.8, 1.1, 1.4)
CRATE_CLEAR = 0.47        # centre distance (Chebyshev) below which two 0.4 m footprints touch (crates may be rotated)
BALL_CLEAR = 0.30         # a swept crate centre this close to a ball would shove it
ROBOT_CLEAR = 0.45        # chassis half width (0.26-0.31 m) + a module's half edge
ROBOT_BALL_CLEAR = 0.32
CONTACT_OFFSET = 0.46     # chassis centre behind the crate centre while pushing
RELEASE_GAP = 0.85        # PushForward backs out to this centre distance before it reports
ROOM_HALF = 3.75          # crate centres must stay this far inside the walls
END_JITTER = ((0.0, 0.06), (0.0, -0.06), (0.12, 0.0), (-0.12, 0.0))   # (along, lateral) m around the estimate
UNVERIFIED = ["friction and contact: the crate can rotate or slide off the push line",
              "the end position is a straight-line estimate; the skill stops on measured crate travel",
              "objects closer than the planner grid resolution (0.08 m)"]


class PushWorld:
    """Immutable copy of what the estimate needs (built on the simulation thread)."""

    def __init__(self, obstacles: Dict[str, Tuple[float, float]], fixed_ids: Iterable[str],
                 stacked: Iterable[str], balls: Dict[str, Tuple[float, float]], robot_xy, goal_balls=(),
                 unpushable: Optional[Dict[str, str]] = None):
        self.obstacles = {k: (float(v[0]), float(v[1])) for k, v in obstacles.items()}
        self.fixed = set(fixed_ids)
        self.stacked = set(stacked)
        # crate -> reason it may not be pushed in its observed state (off the floor, not at rest, unsupported pose)
        self.unpushable = dict(unpushable or {})
        self.balls = {k: (float(v[0]), float(v[1])) for k, v in balls.items()}
        self.robot = (float(robot_xy[0]), float(robot_xy[1]))
        self.goal_balls = [b for b in goal_balls if b in self.balls]

    def movable(self) -> List[str]:
        return [k for k in self.obstacles if k not in self.fixed and abs(self.obstacles[k][0]) <= 4.2
                and abs(self.obstacles[k][1]) <= 4.2]


_GRID = None


def _grid():
    global _GRID
    if _GRID is None:
        from frankenbot.navigation.reachability import PlannerGrid
        _GRID = PlannerGrid()
    return _GRID


def candidate_id(crate: str, direction: str, dist: float) -> str:
    return f"{crate}:{direction}:{dist:g}"


def evaluate(world: PushWorld, crate: str, direction: str, dist: float, target_ball: Optional[str] = None) -> dict:
    g = _grid()
    dx, dy = DIRECTIONS[direction]
    c = world.obstacles[crate]
    dest = (c[0] + dx * dist, c[1] + dy * dist)
    approach = (c[0] - dx * PUSH_STANDOFF_M, c[1] - dy * PUSH_STANDOFF_M)
    robot_end = (dest[0] - dx * RELEASE_GAP, dest[1] - dy * RELEASE_GAP)
    others = {k: p for k, p in world.obstacles.items() if k != crate}
    out = {"candidate_id": candidate_id(crate, direction, dist), "object_id": crate, "direction": direction,
           "distance_m": dist, "crate_from": _r(c), "crate_to_est": _r(dest), "approach_xy": _r(approach),
           "excluded": [], "unverified": list(UNVERIFIED)}
    ex = out["excluded"]
    if crate in world.stacked:
        ex.append("stacked: another crate rests on it (push_object requires crate_unstacked)")
    if crate in world.unpushable:
        ex.append(f"not_pushable_now: {world.unpushable[crate]} (push_object requires crate_pushable)")
    if not PUSH_MIN_M <= dist <= PUSH_MAX_M:
        ex.append(f"distance outside {PUSH_MIN_M:g}-{PUSH_MAX_M:g} m")

    # ---- approach spot
    occ_now = g.occupancy(list(world.obstacles.values()))
    dist_now = g.distance_field(occ_now, world.robot)
    cell = g.cell(*approach)
    if not (g.in_bounds(cell) and abs(approach[0]) < 3.8 and abs(approach[1]) < 3.8):
        ex.append("approach_outside_map")
    else:
        hit = _nearest(others, approach, g.radius)
        if hit:
            ex.append(f"approach_blocked_by:{hit}")
        elif not np.isfinite(dist_now[cell]):
            ex.append("approach_unreachable")
        else:
            out["approach_path_m"] = round(float(dist_now[cell]), 1)

    # ---- crate sweep
    if max(abs(dest[0]), abs(dest[1])) > ROOM_HALF:
        ex.append("crate_sweep_hits:wall")
    n = max(2, int(math.ceil(dist / 0.05)))
    crate_hit = ball_hit = robot_hit = robot_ball = None
    for k in range(1, n + 1):
        p = (c[0] + dx * dist * k / n, c[1] + dy * dist * k / n)
        crate_hit = crate_hit or next((q for q, xy in others.items()
                                       if max(abs(p[0] - xy[0]), abs(p[1] - xy[1])) < CRATE_CLEAR), None)
        ball_hit = ball_hit or next((b for b, xy in world.balls.items()
                                     if math.hypot(p[0] - xy[0], p[1] - xy[1]) < BALL_CLEAR), None)
    if crate_hit:
        ex.append(f"crate_sweep_hits:{crate_hit}")
    if ball_hit:
        ex.append(f"crate_sweep_hits_ball:{ball_hit}")

    # ---- chassis sweep: approach spot -> pushing position at the end (contact with `crate` expected)
    start = approach
    stop = (dest[0] - dx * CONTACT_OFFSET, dest[1] - dy * CONTACT_OFFSET)
    seg = math.hypot(stop[0] - start[0], stop[1] - start[1])
    m = max(2, int(math.ceil(seg / 0.05)))
    for k in range(m + 1):
        p = (start[0] + (stop[0] - start[0]) * k / m, start[1] + (stop[1] - start[1]) * k / m)
        robot_hit = robot_hit or next((q for q, xy in others.items()
                                       if math.hypot(p[0] - xy[0], p[1] - xy[1]) < ROBOT_CLEAR), None)
        robot_ball = robot_ball or next((b for b, xy in world.balls.items()
                                         if math.hypot(p[0] - xy[0], p[1] - xy[1]) < ROBOT_BALL_CLEAR), None)
    if robot_hit:
        ex.append(f"chassis_sweep_hits:{robot_hit}")
    if robot_ball:
        ex.append(f"chassis_sweep_hits_ball:{robot_ball}")

    # ---- after the push: nominal end position, plus END_JITTER variations (a real push ends a few cm
    # off the line and short/long). A ball counts as reachable only if it is reachable in all of them.
    reach_before = np.isfinite(dist_now)
    variants = [dest] + [(dest[0] + dx * a + (-dy) * l, dest[1] + dy * a + dx * l) for a, l in END_JITTER]
    fields = []
    for v in variants:
        occ_v = g.occupancy(list(others.values()) + [v])
        fields.append((occ_v, g.distance_field(occ_v, robot_end)))
    after, cut = {}, []
    for b in dict.fromkeys(([target_ball] if target_ball else []) + world.goal_balls):
        if b is None or b not in world.balls:
            continue
        xy = world.balls[b]
        bests = [g.best_dock(xy, o, d) for o, d in fields]
        nominal = bests[0]
        robust = all(x is not None for x in bests)
        before = bool(g.dock_candidates(xy, occ_now, reach_before))
        after[b] = {"reachable": robust, "path_m": None if nominal is None else round(nominal[1], 1),
                    "reachable_before": before}
        if nominal is not None and not robust:
            after[b]["marginal"] = "reachable only if the crate stops exactly at the estimate"
        if before and not robust:
            cut.append(b)
    out["after_push"] = after
    out["robot_end_xy"] = _r(robot_end)

    if ex:
        out["category"] = "physically_infeasible"
    else:
        downs = []
        if target_ball and not after.get(target_ball, {}).get("reachable"):
            downs.append(f"{target_ball} is still unreachable afterwards" if not after.get(target_ball, {}).get("marginal")
                         else f"{target_ball} is reachable only if the crate stops exactly at the estimate")
        downs += [f"cuts off {b}" for b in cut if b != target_ball]
        out["downsides"] = downs
        out["category"] = "feasible_with_downside" if downs else "feasible"
    return out


def generate(world: PushWorld, crates: Sequence[str], target_ball: Optional[str] = None,
             distances: Sequence[float] = DEFAULT_DISTANCES) -> List[dict]:
    out = []
    for crate in crates:
        if crate not in world.obstacles or crate in world.fixed:
            continue
        for direction in DIRECTIONS:
            for dist in distances:
                out.append(evaluate(world, crate, direction, float(dist), target_ball))
    return out


def match(cands: List[dict], crate: str, direction: str, dist: float) -> Optional[dict]:
    for c in cands:
        if c["object_id"] == crate and c["direction"] == direction and abs(c["distance_m"] - dist) < 0.051:
            return c
    return None


def for_prompt(cands: List[dict]) -> dict:
    """Compact form for the model: usable candidates in full, excluded ones grouped by reason."""
    usable = [{k: c[k] for k in ("candidate_id", "object_id", "direction", "distance_m", "category",
                                 "crate_to_est", "approach_xy", "approach_path_m", "after_push", "downsides")
               if k in c} for c in cands if c["category"] != "physically_infeasible"]
    excluded = {}
    for c in cands:
        if c["category"] == "physically_infeasible":
            key = f'{c["object_id"]}:{c["direction"]}'
            excluded.setdefault(key, {"distances_m": [], "reasons": set()})
            excluded[key]["distances_m"].append(c["distance_m"])
            excluded[key]["reasons"].update(c["excluded"])
    return {"usable": usable,
            "excluded": [{"crate_direction": k, "distances_m": v["distances_m"], "reasons": sorted(v["reasons"])}
                         for k, v in excluded.items()],
            "note": "geometric estimate only; it does not know what a crate looks like or what the instruction "
                    "forbids, and does not guarantee the physical result"}


def _nearest(points: Dict[str, Tuple[float, float]], xy, radius) -> Optional[str]:
    best = None
    for k, p in points.items():
        d = math.hypot(p[0] - xy[0], p[1] - xy[1])
        if d < radius and (best is None or d < best[1]):
            best = (k, d)
    return best[0] if best else None


def _r(p):
    return [round(float(p[0]), 2), round(float(p[1]), 2)]
