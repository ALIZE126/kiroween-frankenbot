"""Simulated perception: what the high-level agent is allowed to know.

MuJoCo holds the ground truth (exact poses, velocities, contacts, body ids).
The high-level agent never sees that. SimulatedPerception is the one place
that turns simulator state into an Observation, and it deliberately
degrades it:

  * positions are quantised to QUANTUM (5 cm) and can carry seeded noise
  * only task-relevant facts are exposed: categories, regions, obstacle
    footprints, whether an object is on the floor / held / in a bin
  * reachability and path length come from a planner-grid analysis of the
    OBSERVED obstacles, not from querying the simulator
  * no velocities, contact data, body ids, joint states or masses

The skill layer is robot-side and keeps its own direct access to the
simulator (it needs it to dock, grasp and detect collisions). That is a
different channel and its results reach the high level only as SkillReports.

Static knowledge (the room map: zones, furniture footprints, named regions)
is given up front, like a map a real robot would be loaded with. Loose
crates and anything that appears later are perceived, not known.
"""

from __future__ import annotations

import math
import random
import re
from typing import Dict, List, Optional

import numpy as np

from frankenbot.navigation.docking import get_cube_obstacles
from frankenbot.navigation.reachability import PlannerGrid

QUANTUM = 0.05
FURNITURE_RE = re.compile(r"^cube_(rack|bench|cab|lock)")
BLOCKER_RE = re.compile(r"^cube_blocker_")

# keys that must never appear in an Observation (checked by the tests)
FORBIDDEN_KEYS = {"qpos", "qvel", "xpos", "xmat", "quat", "velocity", "vel", "contact", "contacts",
                  "body_id", "mass", "joint", "joints", "ctrl", "eq_active"}


def _q(v: float, q: float = QUANTUM) -> float:
    return round(round(v / q) * q, 3)


class SimulatedPerception:
    def __init__(self, model, data, world, base, *, seed: int = 0, noise_sigma: float = 0.0,
                 quantum: float = QUANTUM, obstacles=None, mode: str = "oracle"):
        self.model, self.data, self.world, self.base = model, data, world, base
        self.mode = mode
        if obstacles is None:
            from frankenbot.agent.local_perception import OracleObstacles
            obstacles = OracleObstacles(model, data)
        self.obstacles = obstacles                 # OracleObstacles | LocalObstacles
        self.rng = random.Random(seed)
        self.sigma = float(noise_sigma)
        self.quantum = float(quantum)
        self.grid = PlannerGrid()
        self._static = self._build_static_map()
        self.last_obstacles: Dict[str, tuple] = {}

    # ------------------------------------------------------------ static map
    def _build_static_map(self) -> Dict:
        try:
            from frankenbot.simulation import lab_scene
        except Exception:                       # legacy layouts have no map
            return {"zones": [], "furniture": [], "regions": {}, "ids": set()}
        names = {self._body_name(b) for b in range(self.model.nbody)}
        mods = [m for m in lab_scene.furniture() if m.name in names]
        if not mods:
            return {"zones": [], "furniture": [], "regions": {}, "ids": set()}
        groups: Dict[str, dict] = {}
        for m in mods:
            g = groups.setdefault(m.group, {"id": m.group, "kind": m.kind, "height_m": m.h,
                                            "x0": 9, "y0": 9, "x1": -9, "y1": -9, "modules": 0})
            g["x0"], g["y0"] = min(g["x0"], m.x - 0.2), min(g["y0"], m.y - 0.2)
            g["x1"], g["y1"] = max(g["x1"], m.x + 0.2), max(g["y1"], m.y + 0.2)
            g["modules"] += 1
        furniture = [{"id": g["id"], "kind": g["kind"], "height_m": g["height_m"],
                      "rect": [round(g["x0"], 2), round(g["y0"], 2), round(g["x1"], 2), round(g["y1"], 2)]}
                     for g in groups.values()]
        zones = [{"name": k, "label": z["label"], "rect": list(z["rect"])}
                 for k, z in lab_scene.ZONES.items()]
        return {"zones": zones, "furniture": furniture,
                "regions": {k: [round(v[0], 2), round(v[1], 2)] for k, v in lab_scene.ANCHORS.items()},
                "ids": {m.name for m in mods}}

    def _body_name(self, b: int) -> str:
        import mujoco
        return mujoco.mj_id2name(self.model, mujoco.mjtObj.mjOBJ_BODY, b) or ""

    def regions(self) -> Dict[str, List[float]]:
        return dict(self._static["regions"])

    # ------------------------------------------------------------ helpers
    def _observe_xy(self, x: float, y: float) -> List[float]:
        if self.sigma > 0:
            x += self.rng.gauss(0, self.sigma)
            y += self.rng.gauss(0, self.sigma)
        return [_q(x, self.quantum), _q(y, self.quantum)]

    def _zone_of(self, x: float, y: float) -> Optional[str]:
        for z in self._static["zones"]:
            r = z["rect"]
            if r[0] <= x <= r[2] and r[1] <= y <= r[3]:
                return z["name"]
        return None

    def obstacle_positions(self) -> Dict[str, tuple]:
        """Every planner obstacle as perceived: map furniture exactly, dynamic ones quantised. In ideal-local
        the dynamic ones are the crates the robot has observed, at their last observed position."""
        out = {}
        for name, p in self.obstacles.positions().items():
            if name in self._static["ids"]:
                out[name] = (round(float(p[0]), 3), round(float(p[1]), 3))      # known map
            else:
                out[name] = tuple(self._observe_xy(float(p[0]), float(p[1])))    # perceived
        return out

    # ------------------------------------------------------------ main entry
    def observe(self, feedback: Optional[List[dict]] = None) -> Dict:
        w = self.world
        w.refresh()
        robot_true = self.base.get_robot_position()
        robot_xy = self._observe_xy(float(robot_true[0]), float(robot_true[1]))
        try:
            yaw = round(math.degrees(float(self.base.get_robot_yaw())) / 5.0) * 5.0
        except Exception:
            yaw = None

        obstacles = self.obstacle_positions()
        self.last_obstacles = obstacles
        movable = [k for k in obstacles if k not in self._static["ids"]]
        occ = self.grid.occupancy(obstacles.values())
        dist = self.grid.distance_field(occ, robot_xy)
        reach = np.isfinite(dist)

        objects = []
        for o in w.objects.values():
            loc = w.locate(o.name)
            pos = w.position(o.name)
            entry = {"id": o.name, "category": "ball", "color": o.color,
                     "target_region": f"bin_{o.color}"}
            if loc == "carried":
                entry.update(location="held")
            elif loc.startswith("bin_"):
                entry.update(location="in_bin", bin=loc[4:], bin_matches=(loc[4:] == o.color))
            elif loc == "elsewhere" and self.mode != "oracle":
                entry.update(location="unknown", detail="released outside a bin; position not observed yet")
            elif loc == "floor" and pos is not None:
                xy = self._observe_xy(float(pos[0]), float(pos[1]))
                best = self.grid.best_dock(tuple(xy), occ, dist)
                entry.update(location="floor", xy=xy, zone=self._zone_of(xy[0], xy[1]),
                             reachable=best is not None,
                             path_length_m=None if best is None else round(best[1], 1))
                if best is None:
                    entry["blocked_by"] = self.grid.blockers_of(
                        obstacles, movable, robot_xy, tuple(xy))
            else:
                entry.update(location="unknown")
            info = getattr(w, "track_info", None)
            if info is not None:
                ti = info(o.name)
                if ti:
                    entry.update(visibility=ti["visibility"], loc_status=ti["loc_status"],
                                 last_seen_s_ago=ti["last_seen_s_ago"], last_frame=ti["last_frame"],
                                 observation_source=ti["observation_source"])
            objects.append(entry)

        names = {self._body_name(b) for b in range(self.model.nbody)}
        dynamic = [{"id": k, "kind": "blocker" if BLOCKER_RE.match(k) else "crate",
                    "xy": [round(v[0], 2), round(v[1], 2)], **({"stacked": True} if self.obstacles.stacked(k) else {})}
                   for k, v in obstacles.items() if k in movable
                   and abs(v[0]) <= 4.2 and abs(v[1]) <= 4.2]            # parked spares are off-map
        if self.mode != "oracle":
            listed = {d["id"] for d in dynamic}
            for t in self.world.ws.crates():
                # every observed crate is listed (so ids in images, JSON and candidates agree); ones last seen off
                # the floor are marked as not occupying the drive space
                if t.track_id not in listed and t.loc_status != "not_confirmed":
                    xy = self._observe_xy(float(t.pose[0]), float(t.pose[1]))
                    dynamic.append({"id": t.track_id, "kind": "crate", "xy": [round(xy[0], 2), round(xy[1], 2)]})
            for d in dynamic:
                ti = self.world.ws.tracks.get(d["id"])
                if ti is not None:
                    ok, why = ti.pushable()
                    d.update(visibility="visible" if ti.visible else "not_in_current_view",
                             last_seen_s_ago=round(float(self.data.time) - ti.last_seen_t, 1),
                             height_m=round(float(ti.pose[2]), 2), support=ti.support, motion=ti.motion,
                             rest_pose=ti.pose_class, occupies_floor=ti.support != "elevated",
                             pushable=ok, **({"not_pushable_because": why} if why else {}))

        extra = {}
        if self.mode != "oracle":
            extra["perception"] = {
                "mode": self.mode, "objects_listed": "only objects the robot's camera (or near-field sensor) has observed",
                "positions": "last observed; may be out of date for objects not in the current view",
                "unknown_space": self.obstacles.UNKNOWN_SPACE_POLICY}
        return {
            **extra,
            "t": round(float(self.data.time), 1),
            "robot": {"xy": robot_xy, "yaw_deg": yaw, "holding": w.holding,
                      "docked_at": w.docked_at,
                      "bins_on_robot": ["red", "green", "blue"]},
            "map": {"bounds": [-4.0, -4.0, 4.0, 4.0], "zones": self._static["zones"],
                    "fixed_obstacles": self._static["furniture"], "regions": self._static["regions"],
                    "note": "fixed_obstacles are known from the map; movable obstacles are in 'obstacles'"},
            "obstacles": dynamic,
            "objects": objects,
            "recent_feedback": feedback or [],
        }
