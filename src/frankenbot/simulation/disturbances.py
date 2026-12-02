"""Environment disturbances for robustness tests (interface only).

Nothing in the agent calls this module. It exists so later experiments can
perturb a running scene without touching the scene generator:

    target moved      move_body("ball_01_red", (x, y))
    path blocked      block_path(0, (x, y))       needs build_xml(..., n_blockers>=1)
                      clear_path(0)
    grasp fails       drop_held_object(arm)

All functions edit simulation state in place and return what they did, so a
test can log it. They never create or delete bodies; a blocker is a spare
crate parked outside the room that is moved into the aisle (the planner
sees it from the next plan on, because it reads live cube_* positions).
"""

from __future__ import annotations

from typing import Optional, Tuple

import mujoco
import numpy as np

PARK_X = 5.6


class SceneDisturbances:
    def __init__(self, model, data):
        self.model, self.data = model, data
        self.blockers = [mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_BODY, b)
                         for b in range(model.nbody)
                         if (mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_BODY, b) or "").startswith("cube_blocker_")]
        self.log: list = []

    # ---- helpers
    def _free_qpos(self, body_name: str) -> Tuple[int, int]:
        bid = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_BODY, body_name)
        if bid < 0:
            raise KeyError(f"no body named {body_name!r}")
        jadr = self.model.body_jntadr[bid]
        if jadr < 0 or self.model.jnt_type[jadr] != mujoco.mjtJoint.mjJNT_FREE:
            raise ValueError(f"{body_name!r} is not a free body (static furniture cannot be moved)")
        return self.model.jnt_qposadr[jadr], self.model.jnt_dofadr[jadr]

    def _rest_height(self, body_name: str) -> float:
        """Centre height at which the body's collision box sits on the floor."""
        bid = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_BODY, body_name)
        gids = [g for g in range(self.model.ngeom) if self.model.geom_bodyid[g] == bid
                and self.model.geom_contype[g] != 0]
        return float(self.model.geom_size[gids[0]][2]) + 0.001 if gids else 0.2

    # ---- target moved
    def move_body(self, body_name: str, xy: Tuple[float, float], z: Optional[float] = None,
                  yaw: Optional[float] = None) -> dict:
        """Teleport a free body (e.g. a ball) to a new floor position."""
        q, dof = self._free_qpos(body_name)
        old = np.array(self.data.qpos[q:q + 3])
        self.data.qpos[q] = xy[0]
        self.data.qpos[q + 1] = xy[1]
        if z is not None:
            self.data.qpos[q + 2] = z
        if yaw is not None:
            self.data.qpos[q + 3:q + 7] = [np.cos(yaw / 2), 0.0, 0.0, np.sin(yaw / 2)]
        self.data.qvel[dof:dof + 6] = 0.0
        mujoco.mj_forward(self.model, self.data)
        rec = {"action": "move_body", "body": body_name, "from": old[:2].round(3).tolist(),
               "to": [round(xy[0], 3), round(xy[1], 3)], "t": round(float(self.data.time), 2)}
        self.log.append(rec)
        return rec

    # ---- path blocked
    def block_path(self, index: int, xy: Tuple[float, float], yaw: float = 0.0) -> dict:
        if index >= len(self.blockers):
            raise IndexError(f"scene has {len(self.blockers)} blocker(s); build it with n_blockers>{index}")
        rec = self.move_body(self.blockers[index], xy, z=self._rest_height(self.blockers[index]), yaw=yaw)
        rec["action"] = "block_path"
        return rec

    def clear_path(self, index: int) -> dict:
        rec = self.move_body(self.blockers[index], (PARK_X, -3.0 + index), z=self._rest_height(self.blockers[index]))
        rec["action"] = "clear_path"
        return rec

    # ---- grasp failure
    def drop_held_object(self, arm) -> dict:
        """Release whatever the gripper holds, as if the grasp had slipped."""
        arm.detach_all_balls()
        rec = {"action": "drop_held_object", "t": round(float(self.data.time), 2)}
        self.log.append(rec)
        return rec


# ---- crate falling off a shelf -------------------------------------------------------------------
# The rack's collision is one solid 0.4 m box per module (simulation/lab_scene.py), so a crate cannot rest
# on a shelf board physically. ShelfDrop therefore holds the crate kinematically on the board (its collision
# with the racks switched off, so it does not fight the rack box), slides it out over the open long side
# at a slow, constant speed, and releases it once it is completely outside the rack footprint. From there
# on it is ordinary physics: free fall, landing, sliding to rest. No teleport after the release.
SHELF_HOLD_BIT = 2          # while held: collide only with geoms whose conaffinity has this bit (the floor)


class ShelfDrop:
    HOLD, SLIDE, FALL, LANDED = "hold", "slide", "fall", "landed"

    def __init__(self, model, data, body: str, shelf_xy, shelf_z: float, direction, out_dist: float,
                 speed: float = 0.35):
        self.model, self.data, self.body = model, data, body
        self.bid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, body)
        jadr = model.body_jntadr[self.bid]
        self.q, self.dof = model.jnt_qposadr[jadr], model.jnt_dofadr[jadr]
        self.geoms = [g for g in range(model.ngeom) if model.geom_bodyid[g] == self.bid
                      and (model.geom_contype[g] or model.geom_conaffinity[g])]
        self.bits = {g: (int(model.geom_contype[g]), int(model.geom_conaffinity[g])) for g in self.geoms}
        hz = float(model.geom_size[self.geoms[0]][2]) if self.geoms else 0.2
        self.start = np.array([shelf_xy[0], shelf_xy[1], shelf_z + hz + 0.002], dtype=float)
        d = np.array([direction[0], direction[1], 0.0], dtype=float)
        self.dir = d / np.linalg.norm(d)
        self.out_dist, self.speed = float(out_dist), float(speed)
        self.s = 0.0
        self.phase = self.HOLD
        self.t_release = None
        self._still_since = None
        self.landed_xy = None

    # collision switches
    def _hold_bits(self):
        floor = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_GEOM, "floor")
        if floor >= 0:
            self.model.geom_conaffinity[floor] |= SHELF_HOLD_BIT
        for g in self.geoms:
            self.model.geom_contype[g], self.model.geom_conaffinity[g] = SHELF_HOLD_BIT, SHELF_HOLD_BIT

    def _restore_bits(self):
        for g, (ct, ca) in self.bits.items():
            self.model.geom_contype[g], self.model.geom_conaffinity[g] = ct, ca

    def _write(self, pos, vel):
        self.data.qpos[self.q:self.q + 3] = pos
        self.data.qpos[self.q + 3:self.q + 7] = [1.0, 0.0, 0.0, 0.0]
        self.data.qvel[self.dof:self.dof + 6] = 0.0
        self.data.qvel[self.dof:self.dof + 3] = vel

    def place(self):
        """Put the crate on the shelf board (call once, before the simulation runs)."""
        self._hold_bits()
        self._write(self.start, np.zeros(3))
        mujoco.mj_forward(self.model, self.data)

    def release_estimate(self):
        """Where the crate centre will be (x, y) when it leaves the shelf, plus the fall drift: an estimate
        for checking a drop before it happens. The real landing is measured afterwards."""
        hz = float(self.model.geom_size[self.geoms[0]][2]) if self.geoms else 0.2
        t = float(np.sqrt(2 * max(0.0, self.start[2] - hz) / 9.81))      # bottom face height -> fall time
        p = self.start + self.dir * (self.out_dist + self.speed * t)
        return float(p[0]), float(p[1])

    def begin(self):
        if self.phase == self.HOLD:
            self.phase = self.SLIDE

    def step(self):
        """Call once before every mj_step. Returns 'released' / 'landed' on the step that happens."""
        dt = float(self.model.opt.timestep)
        if self.phase == self.HOLD:
            self._write(self.start, np.zeros(3))
            return None
        if self.phase == self.SLIDE:
            self.s += self.speed * dt
            self._write(self.start + self.dir * self.s, self.dir * self.speed)
            if self.s >= self.out_dist:
                self._restore_bits()
                self.phase, self.t_release = self.FALL, float(self.data.time)
                return "released"
            return None
        if self.phase == self.FALL:
            v = float(np.linalg.norm(self.data.qvel[self.dof:self.dof + 6]))
            if v < 0.02 and float(self.data.time) - self.t_release > 0.3:
                self._still_since = self._still_since if self._still_since is not None else float(self.data.time)
                if float(self.data.time) - self._still_since > 0.3:
                    self.phase = self.LANDED
                    p = self.data.xpos[self.bid]
                    self.landed_xy = (round(float(p[0]), 3), round(float(p[1]), 3))
                    return "landed"
            else:
                self._still_since = None
        return None

    def upright(self) -> float:
        """z component of the crate's up axis (1 = upright)."""
        return float(self.data.xmat[self.bid][8])


# ---- fragile-shelf rig: crates pushed off a real shelf board by a visible pusher ----------------------
# simulation/lab_scene.RIG_SLOTS builds the boards, plates and actuators. This driver only commands the
# pushers' position actuators (a ramped set-point: limited stroke, speed and actuator force) and records
# what happened for offline evaluation. It never writes a crate's qpos/qvel, never changes collision bits and
# never touches a crate after it leaves the board: tipping, falling, landing and coming to rest are MuJoCo's.
class PusherRig:
    EXTEND, HOLD, RETRACT, IDLE = "extend", "hold", "retract", "idle"

    def __init__(self, model, data, plan: dict, hold_s: float = 0.4, retract_speed: float = 0.25):
        """plan: {rack group: {"speed": m/s, "delay": s after begin()}}."""
        from frankenbot.simulation import lab_scene
        self.model, self.data = model, data
        self.hold_s, self.retract_speed = float(hold_s), float(retract_speed)
        self.floor = {g for g in range(model.ngeom) if model.geom_bodyid[g] == 0}
        self.units = {}
        for group, slot in lab_scene.RIG_SLOTS.items():
            tag = group[-2:]
            act = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_ACTUATOR, f"rig_pusher_{tag}_act")
            if act < 0:
                raise KeyError(f"model has no rig actuator for {group} (build it with rig='fragile_shelf')")
            crate = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, slot["crate"])
            module = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, slot["module"])
            plate = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, f"rig_pusher_{tag}_plate")
            board = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, f"{slot['module']}_col")
            p = dict(plan.get(group) or {})
            self.units[group] = {"tag": tag, "act": act, "crate": slot["crate"], "bid": crate, "module": module,
                                 "plate": plate, "board": board, "speed": float(p.get("speed", 0.5)),
                                 "delay": float(p.get("delay", 0.0)), "phase": self.IDLE, "t0": None, "set": 0.0,
                                 "seen": set(), "still_since": None, "max_tilt": 0.0}
            self.data.ctrl[act] = 0.0
        self.t_begin = None
        self.log: list = []          # offline environment record (never read by the robot)

    def begin(self):
        if self.t_begin is None:
            self.t_begin = float(self.data.time)
            self._rec("rig_triggered", None, plan={g: {"speed": u["speed"], "delay": u["delay"]} for g, u in self.units.items()})

    def _rec(self, event, unit, **kw):
        import time as _time
        rec = {"t": round(float(self.data.time), 3), "mono": round(_time.monotonic(), 3), "event": event}
        if unit is not None:
            p, R = self.data.xpos[unit["bid"]], self.data.xmat[unit["bid"]]
            rec.update(crate=unit["crate"], xyz=[round(float(v), 3) for v in p], up_z=round(float(R[8]), 3))
        rec.update(kw)
        self.log.append(rec)
        return rec

    def _contacts(self, unit):
        out = set()
        for i in range(self.data.ncon):
            c = self.data.contact[i]
            g1, g2 = int(c.geom1), int(c.geom2)
            b1, b2 = int(self.model.geom_bodyid[g1]), int(self.model.geom_bodyid[g2])
            if unit["bid"] not in (b1, b2):
                continue
            other_g, other_b = (g2, b2) if b1 == unit["bid"] else (g1, b1)
            if other_g == unit["plate"]:
                out.add("plate")
            elif other_b == unit["module"]:
                out.add("board")
            elif other_g in self.floor:
                out.add("floor")
            else:
                out.add("other:" + (mujoco.mj_id2name(self.model, mujoco.mjtObj.mjOBJ_BODY, other_b) or str(other_b)))
        return out

    def step(self) -> list:
        """Call once before every mj_step. Returns the environment records made in this step."""
        n0 = len(self.log)
        now = float(self.data.time)
        dt = float(self.model.opt.timestep)
        for g, u in self.units.items():
            # ---- actuator command
            if self.t_begin is not None and u["phase"] == self.IDLE and u["t0"] is None \
                    and now - self.t_begin >= u["delay"]:
                u["phase"], u["t0"] = self.EXTEND, now
                self._rec("pusher_start", u, group=g, speed_mps=u["speed"])
            if u["phase"] == self.EXTEND:
                u["set"] = min(float(self._stroke()), u["set"] + u["speed"] * dt)
                if u["set"] >= self._stroke() - 1e-9:
                    u["phase"], u["t_hold"] = self.HOLD, now
            elif u["phase"] == self.HOLD and now - u["t_hold"] >= self.hold_s:
                u["phase"] = self.RETRACT
            elif u["phase"] == self.RETRACT:
                u["set"] = max(0.0, u["set"] - self.retract_speed * dt)
                if u["set"] <= 0.0:
                    u["phase"] = "done"
                    self._rec("pusher_retracted", u, group=g)
            self.data.ctrl[u["act"]] = u["set"]
            # ---- offline record of what the crate did (contact-based)
            if u["t0"] is None:
                continue
            c = self._contacts(u)
            u["max_tilt"] = max(u["max_tilt"], 1.0 - float(self.data.xmat[u["bid"]][8]))
            if "plate" in c and "contact" not in u["seen"]:
                u["seen"].add("contact")
                self._rec("plate_contact", u, group=g)
            if "contact" in u["seen"] and "left_board" not in u["seen"]:
                # off the board: no contact with board or plate for 0.1 s (single-step contact flicker while
                # sliding does not count)
                if "board" in c or "plate" in c:
                    u["free_since"] = None
                else:
                    u["free_since"] = u.get("free_since") or now
                    if now - u["free_since"] >= 0.1:
                        u["seen"].add("left_board")
                        self._rec("left_board", u, group=g, contact_lost_t=round(u["free_since"], 3))
            if "left_board" in u["seen"] and "floor" in c and "floor" not in u["seen"]:
                u["seen"].add("floor")
                self._rec("floor_contact", u, group=g)
            if "floor" in u["seen"] and "settled" not in u["seen"]:
                v = float(np.linalg.norm(self.data.cvel[u["bid"]]))
                if v < 0.02:
                    u["still_since"] = u["still_since"] if u["still_since"] is not None else now
                    if now - u["still_since"] >= 0.5:
                        u["seen"].add("settled")
                        self._rec("settled", u, group=g, max_tilt=round(u["max_tilt"], 3),
                                  touching=sorted(c))
                else:
                    u["still_since"] = None
        return self.log[n0:]

    @staticmethod
    def _stroke():
        from frankenbot.simulation import lab_scene
        return lab_scene.RIG_STROKE

    def settled(self) -> bool:
        return all("settled" in u["seen"] for u in self.units.values())

    def summary(self) -> dict:
        out = {}
        for g, u in self.units.items():
            p, R = self.data.xpos[u["bid"]], self.data.xmat[u["bid"]]
            out[u["crate"]] = {"group": g, "xyz": [round(float(v), 3) for v in p], "up_z": round(float(R[8]), 3),
                               "events": sorted(u["seen"]), "max_tilt": round(u["max_tilt"], 3)}
        return out


def settle_drops(model, data, drops, max_s: float = 6.0):
    """Run `drops` (ShelfDrop) to rest with plain physics stepping (no robot brain). For layout checks and
    static renders; a live scenario drives the same objects from its event loop instead."""
    for d in drops:
        d.begin()
    t_end = float(data.time) + max_s
    while float(data.time) < t_end and not all(d.phase == ShelfDrop.LANDED for d in drops):
        for d in drops:
            d.step()
        mujoco.mj_step(model, data)
    return [(d.body, d.landed_xy, round(d.upright(), 3)) for d in drops]
