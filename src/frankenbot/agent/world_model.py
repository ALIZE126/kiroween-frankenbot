"""Symbolic world model shared by the orchestrator (L1) and skills (L2).

Holds per-object task status, the robot's symbolic facts (what it is
holding, which object it is docked at) and geometric queries such as
"is this ball on the floor or inside a bin". All positions are read
live from MuJoCo; nothing here moves the robot.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from enum import Enum
from typing import Dict, List, Optional

import mujoco
import numpy as np


class ObjStatus(Enum):
    PENDING = "pending"    # still to be sorted
    ACTIVE = "active"      # the current task's target
    DONE = "done"          # sorted (see TrackedObject.outcome)
    SKIPPED = "skipped"    # given up on (see TrackedObject.outcome)


@dataclass
class TrackedObject:
    name: str
    color: str
    body_id: int
    status: ObjStatus = ObjStatus.PENDING
    attempts: int = 0                   # failed skill executions so far
    last_failure: Optional[str] = None  # "<skill>:<reason>"
    outcome: Optional[str] = None       # e.g. "in_bin", "wrong_bin:red"


class WorldModel:
    # A resting ball has its centre at z = radius = 0.022 m.
    FLOOR_Z_MAX = 0.035
    BIN_COLORS = ("red", "green", "blue")
    # Bin interior in bin-body frame (from assets/robot_withArm.xml),
    # padded by ~1 cm so a ball touching a wall still counts as inside.
    BIN_BOX = ((-0.15, 0.11), (-0.06, 0.06), (-0.02, 0.25))

    def __init__(self, model, data, tracker, base):
        self.model = model
        self.data = data
        self.tracker = tracker
        self.base = base

        self.objects: Dict[str, TrackedObject] = {}
        self.holding: Optional[str] = None
        self.docked_at: Optional[str] = None

        self._bin_ids = {}
        for c in self.BIN_COLORS:
            bid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, f"bin_{c}")
            if bid >= 0:
                self._bin_ids[c] = bid
        self._tip_site = mujoco.mj_name2id(
            model, mujoco.mjtObj.mjOBJ_SITE, "gripper_tip")

        self.refresh()

    # ----------------------------------------------------- perception sync

    def refresh(self):
        """Register any ball the tracker can see that we don't know yet."""
        for b in self.tracker.get_balls():
            if b["name"] not in self.objects:
                self.objects[b["name"]] = TrackedObject(
                    name=b["name"], color=b["color"], body_id=b["body_id"])

    def reconcile(self):
        """
        Close out pending objects that can no longer be picked from the
        floor: already in their bin -> DONE, anywhere else -> SKIPPED.
        Returns a list of human-readable change notes.
        """
        notes = []
        for obj in self.objects.values():
            if obj.status != ObjStatus.PENDING:
                continue
            loc = self.locate(obj.name)
            # "elsewhere" may be transient (ball bouncing); such balls stay
            # pending and are simply not offered as candidates.
            if not loc.startswith("bin_"):
                continue
            if loc == f"bin_{obj.color}":
                obj.status, obj.outcome = ObjStatus.DONE, "in_bin"
            else:
                obj.status, obj.outcome = ObjStatus.DONE, f"wrong_bin:{loc[4:]}"
            notes.append(f"{obj.name} -> {obj.status.value} ({obj.outcome})")
        return notes

    # ----------------------------------------------------- geometry

    def position(self, name) -> Optional[np.ndarray]:
        obj = self.objects.get(name)
        if obj is None:
            return None
        return np.array(self.data.xpos[obj.body_id], dtype=float)

    def tip_position(self) -> Optional[np.ndarray]:
        if self._tip_site < 0:
            return None
        return np.array(self.data.site_xpos[self._tip_site], dtype=float)

    def bin_containing(self, pos) -> Optional[str]:
        (x0, x1), (y0, y1), (z0, z1) = self.BIN_BOX
        for color, bid in self._bin_ids.items():
            R = np.array(self.data.xmat[bid], dtype=float).reshape(3, 3)
            local = R.T @ (np.asarray(pos, dtype=float) - self.data.xpos[bid])
            if x0 < local[0] < x1 and y0 < local[1] < y1 and z0 < local[2] < z1:
                return color
        return None

    def locate(self, name) -> str:
        """'carried' | 'bin_<color>' | 'floor' | 'elsewhere' | 'missing'."""
        if self.holding == name:
            return "carried"
        pos = self.position(name)
        if pos is None:
            return "missing"
        color = self.bin_containing(pos)
        if color is not None:
            return f"bin_{color}"
        if pos[2] < self.FLOOR_Z_MAX:
            return "floor"
        return "elsewhere"

    def robot_xy(self) -> np.ndarray:
        return np.array(self.base.get_robot_position()[:2], dtype=float)

    def distance_to(self, name) -> Optional[float]:
        pos = self.position(name)
        if pos is None:
            return None
        return float(np.linalg.norm(pos[:2] - self.robot_xy()))

    # ----------------------------------------------------- queries

    def candidates(self) -> List[TrackedObject]:
        """Objects the orchestrator may assign to a pick_and_place task."""
        return [o for o in self.objects.values()
                if o.status == ObjStatus.PENDING and self.locate(o.name) == "floor"]

    def progress(self) -> Dict[str, int]:
        counts = {s.value: 0 for s in ObjStatus}
        for o in self.objects.values():
            counts[o.status.value] += 1
        counts["total"] = len(self.objects)
        return counts

    def observation(self, ref_xy=None) -> dict:
        """
        JSON-serialisable snapshot handed to the orchestrator.

        ref_xy: measure distance_m from this point instead of the robot's
        current position. Used for speculative requests, where "nearest"
        must mean nearest to where the robot will be after the running task.
        """
        rx, ry = self.robot_xy()
        try:
            yaw = math.degrees(float(self.base.get_robot_yaw()))
        except Exception:
            yaw = None
        objects = []
        for o in self.objects.values():
            pos = self.position(o.name)
            d = self.distance_to(o.name)
            if ref_xy is not None and pos is not None:
                d = float(np.linalg.norm(pos[:2] - np.asarray(ref_xy[:2], dtype=float)))
            objects.append({
                "name": o.name,
                "color": o.color,
                "status": o.status.value,
                "location": self.locate(o.name),
                "xy": None if pos is None else [round(float(pos[0]), 2),
                                                 round(float(pos[1]), 2)],
                "distance_m": None if d is None else round(d, 2),
                "attempts": o.attempts,
                "last_failure": o.last_failure,
                "outcome": o.outcome,
            })
        obs = {
            "sim_time_s": round(float(self.data.time), 1),
            "robot": {"xy": [round(float(rx), 2), round(float(ry), 2)],
                      "yaw_deg": None if yaw is None else round(yaw, 1)},
            "holding": self.holding,
            "bins": list(self._bin_ids.keys()),
            "objects": objects,
            "progress": self.progress(),
        }
        if ref_xy is not None:
            obs["distances_measured_from"] = [round(float(ref_xy[0]), 2),
                                              round(float(ref_xy[1]), 2)]
        return obs
