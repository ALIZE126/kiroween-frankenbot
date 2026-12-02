"""Ground-truth measurements of a mission, independent of what any brain believes.

Reads MuJoCo state directly (positions, contacts). Brains never see this module.
"""
from __future__ import annotations

from typing import Dict, List, Optional

import mujoco
import numpy as np

from frankenbot.agent.world_model import WorldModel

CONTACT_EVERY = 10          # sample contacts every N physics steps


class MissionMonitor:
    def __init__(self, model, data, tracker, base):
        self.model, self.data = model, data
        self.world = WorldModel(model, data, tracker, base)
        self.balls: Dict[str, str] = {o.name: o.color for o in self.world.objects.values()}
        self.placed: List[dict] = []            # {"t","ball","color"} first time a ball sits in its own bin
        self.wrong_bin: List[str] = []
        self.hits: Dict[str, int] = {}          # obstacle body -> sampled contact count
        self._n = 0
        self.start_xy = {n: self._xy(n) for n in self.balls}
        self.cancelled: List[str] = []          # colours the operator withdrew during the mission
        # movable crates (free bodies named cube_*, not the *_top of a stack) and where they began
        self.crate_start = {}
        for b in range(model.nbody):
            nm = mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_BODY, b) or ""
            if nm.startswith("cube_") and not nm.endswith("_top") and model.body_dofnum[b] == 6:
                self.crate_start[nm] = (float(data.xpos[b][0]), float(data.xpos[b][1]))
        chassis = model.body("chassis").id

        def under(b):
            while b > 0:
                if b == chassis:
                    return True
                b = model.body_parentid[b]
            return False
        self._robot_geoms = {g for g in range(model.ngeom) if under(model.geom_bodyid[g])}

    def _xy(self, name):
        p = self.world.position(name)
        return None if p is None else (float(p[0]), float(p[1]))

    def where(self, name) -> str:
        """Physical bin containment for the replacement robot, independent of agent memory.

        A grasp constraint or a ball above the rim never counts as deposited.
        Bounds come from actual floor/wall geometry, including ball radius.
        The agent's older, permissive symbolic bin box is not used here.
        """
        body = self.world.objects[name].body_id
        model, data = self.model, self.data
        weld = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_EQUALITY, "weld_" + name)
        if weld >= 0 and data.eq_active[weld]:
            return "carried"
        position = data.xpos[body]
        sphere = next(g for g in range(model.ngeom) if model.geom_bodyid[g] == body)
        radius = model.geom_size[sphere, 0]
        for color, bin_id in self.world._bin_ids.items():
            geoms = [g for g in range(model.ngeom) if model.geom_bodyid[g] == bin_id
                     and model.geom_type[g] == mujoco.mjtGeom.mjGEOM_BOX]
            floor = min(geoms, key=lambda g: model.geom_pos[g, 2])
            center, size = model.geom_pos[floor], model.geom_size[floor]
            low, high = center[:2] - size[:2], center[:2] + size[:2]
            rim = center[2] + size[2]
            for g in geoms:
                if g == floor:
                    continue
                p, half = model.geom_pos[g], model.geom_size[g]
                rim = max(rim, p[2] + half[2])
                axis = 0 if half[0] < half[1] else 1
                if p[axis] < center[axis]:
                    low[axis] = max(low[axis], p[axis] + half[axis])
                else:
                    high[axis] = min(high[axis], p[axis] - half[axis])
            local = data.xmat[bin_id].reshape(3, 3).T @ (position - data.xpos[bin_id])
            floor_top = center[2] + size[2]
            if (np.all(local[:2] >= low + radius - .003) and np.all(local[:2] <= high - radius + .003)
                    and floor_top + radius - .004 <= local[2] <= rim - radius):
                return "bin_" + color
        return "floor" if position[2] < self.world.FLOOR_Z_MAX else "elsewhere"

    @property
    def n_correct(self) -> int:
        return len(self.placed)

    def step(self):
        self._n += 1
        if self._n % CONTACT_EVERY:
            return
        t = float(self.data.time)
        done = {p["ball"] for p in self.placed}
        for name, color in self.balls.items():
            if name in done:
                continue
            loc = self.where(name)
            if loc == f"bin_{color}":
                self.placed.append({"t": round(t, 1), "ball": name, "color": color})
            elif loc.startswith("bin_") and name not in self.wrong_bin:
                self.wrong_bin.append(name)
        m = self.model
        for i in range(self.data.ncon):
            c = self.data.contact[i]
            ra, rb = c.geom1 in self._robot_geoms, c.geom2 in self._robot_geoms
            if ra == rb:
                continue
            other = mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_BODY, int(m.geom_bodyid[c.geom2 if ra else c.geom1])) or ""
            if other.startswith("cube_"):
                self.hits[other] = self.hits.get(other, 0) + 1

    def rebase(self, bodies) -> None:
        for nm in bodies:
            if nm in self.crate_start:
                p = self.data.xpos[self.model.body(nm).id]
                self.crate_start[nm] = (float(p[0]), float(p[1]))

    def crates_moved(self, tol_m: float = 0.15) -> Dict[str, float]:
        """Crates that ended more than tol_m from where the mission began, with the distance."""
        out = {}
        for nm, (x0, y0) in self.crate_start.items():
            p = self.data.xpos[self.model.body(nm).id]
            d = ((float(p[0]) - x0) ** 2 + (float(p[1]) - y0) ** 2) ** 0.5
            if d > tol_m:
                out[nm] = round(d, 2)
        return out

    def result(self, scenario=None) -> dict:
        final = {n: self.where(n) for n in self.balls}
        correct = {n for n, c in self.balls.items() if final[n] == f"bin_{c}"}
        out = {"t_sim": round(float(self.data.time), 1), "final": final, "n_correct": len(correct),
               "n_balls": len(self.balls), "placed": list(self.placed), "wrong_bin": list(self.wrong_bin),
               "obstacle_contacts": sum(self.hits.values()), "obstacles_touched": sorted(self.hits),
               "crates_moved": self.crates_moved()}
        if scenario is not None:
            by_color = {c: n for n, c in self.balls.items()}
            out["cancelled"] = list(self.cancelled)
            want = [by_color[c] for c in scenario.targets if c in by_color and c not in self.cancelled]
            left = [by_color[c] for c in list(scenario.untouched) + self.cancelled if c in by_color]
            order_ok = True
            if scenario.order:
                seq = [p["color"] for p in self.placed if p["color"] in scenario.order]
                order_ok = seq == [c for c in scenario.order if c in seq]
            out.update(targets_done=all(n in correct for n in want),
                       untouched_ok=all(final[n] == "floor" for n in left),
                       order_ok=order_ok)
            out["crates_ok"] = not (getattr(scenario, "keep_crates", False) and out["crates_moved"])
            marked = set(getattr(scenario, "marked", ()) or ())
            out["marked_crates_moved"] = sorted(c for c in out["crates_moved"] if c in marked)   # ground truth
            out["marked_ok"] = not (getattr(scenario, "forbid_marked_push", False) and out["marked_crates_moved"])
            out["crates_ok"] = out["crates_ok"] and out["marked_ok"]
            out["goal_met"] = (out["targets_done"] and out["untouched_ok"] and order_ok and out["crates_ok"]
                               and not self.wrong_bin)
        return out
