"""Perception backends and the robot-side views decision code reads (both modes).

perception_mode = oracle       every external object, live (the original behaviour); for A/B regression and
                               as a diagnostic upper bound
perception_mode = ideal-local  only what the robot's own front camera can see, plus three narrow declared
                               sensors. Simulation-assisted: for an object that IS visible, the backend reports
                               its ideal position and keeps the instance association. This is not RGB-D
                               detection or localisation; IdealLocalBackend is the one place to replace by a
                               real detector + depth back-projection later (same Observation output).

Declared sensors in ideal-local (coverage, output, source):
  camera (vlm_front)  objects whose segmentation pixels in the robot camera reach a minimum count and that
                      are within MAX_RANGE_M; position = ideal pose of that visible object. Occlusion, field
                      of view and image size come from the render itself.
  near_field          objects within NEAR_FIELD_M of the chassis centre, at control rate (stands in for a
                      short-range depth/proximity sensor around the gripper); pose of tracked objects only,
                      never creates a track and never reports anything farther away.
  grasp               the robot's own weld/finger state: holding which track (WorldModel.holding).
  bin                 for each bin on the robot, which tracked ball lies inside it.
Robot pose, joint state, camera calibration and the static map (walls, racks, benches, region anchors) are
assumed known. MuJoCo keeps using true state to step the physics.
"""

from __future__ import annotations

import math
from typing import Dict, List, Optional, Set, Tuple

import mujoco
import numpy as np

from frankenbot.agent.world_state import Detection, Observation, WorldState

MODES = ("oracle", "ideal-local")
SENSOR_CAMERA = "vlm_front"
SENSOR_W, SENSOR_H = 640, 360
MAX_RANGE_M = 5.0
BALL_MIN_PX = 6
CRATE_MIN_PX = 60
NEAR_FIELD_M = 0.9
SENSE_PERIOD_S = 0.5
BALL_R = 0.022


class PerceptionError(RuntimeError):
    pass


def rest_info(R, half) -> Tuple[tuple, float, str]:
    """(up-vector of the body axes, vertical half extent, pose class) of a box with half sizes `half` and
    rotation R (3x3). pose class: upright (body z up), face_down (a cube resting on another face; same
    footprint and height as upright), on_side (a non-cube box on another face), tilted (no face down)."""
    R = np.asarray(R, dtype=float).reshape(3, 3)
    h = np.asarray(half, dtype=float)
    up = tuple(round(float(v), 3) for v in R[2])
    ext = float(np.sum(np.abs(R[2]) * h))
    k = int(np.argmax(np.abs(R[2])))
    if abs(R[2, k]) < 0.95:
        return up, ext, "tilted"
    if k == 2 and R[2, 2] > 0:
        return up, ext, "upright"
    cube = float(h.max() - h.min()) <= 0.05 * float(h.max())
    return up, ext, "face_down" if cube else "on_side"


def collision_half(model, body_id) -> Optional[np.ndarray]:
    for g in range(model.ngeom):
        if model.geom_bodyid[g] == body_id and model.geom_contype[g] and model.geom_type[g] == mujoco.mjtGeom.mjGEOM_BOX:
            return np.array(model.geom_size[g], dtype=float)
    return None


def _name(m, kind, i):
    return mujoco.mj_id2name(m, kind, i) or ""


def _static_ids(model) -> Set[str]:
    out = set()
    for b in range(model.nbody):
        nm = _name(model, mujoco.mjtObj.mjOBJ_BODY, b)
        if nm.startswith("cube_") and not nm.endswith("_top") and model.body_dofnum[b] == 0:
            out.add(nm)
    return out


# =====================================================================
# obstacle sources (what A*, docking, reachability and push candidates see)
# =====================================================================

class OracleObstacles:
    """Every cube_* obstacle, live (the original get_cube_obstacles behaviour)."""
    mode = "oracle"

    def __init__(self, model, data):
        self.model, self.data = model, data
        self.static = _static_ids(model)
        self._ids = [b for b in range(model.nbody)
                     if _name(model, mujoco.mjtObj.mjOBJ_BODY, b).lower().startswith("cube_")
                     and not _name(model, mujoco.mjtObj.mjOBJ_BODY, b).lower().endswith("_top")]
        names = {_name(model, mujoco.mjtObj.mjOBJ_BODY, b) for b in range(model.nbody)}
        self._stacked = {n for n in names if n + "_top" in names}

    def positions(self) -> Dict[str, np.ndarray]:
        return {_name(self.model, mujoco.mjtObj.mjOBJ_BODY, b): np.array(self.data.xpos[b], dtype=float)
                for b in self._ids}

    def movable(self) -> List[str]:
        return [k for k in self.positions() if k not in self.static]

    def stacked(self, cid) -> bool:
        return cid in self._stacked

    def pose(self, cid) -> Tuple[Optional[np.ndarray], Optional[np.ndarray]]:
        try:
            b = self.model.body(cid).id
        except KeyError:
            return None, None
        return self.data.xpos[b], self.data.xmat[b]

    def crate(self, cid) -> Optional[dict]:
        import re
        if not re.match(r"^cube_(\d+|blocker_\d+)$", cid):
            return None
        try:
            b = self.model.body(cid).id
        except KeyError:
            return None
        if self.model.body_jntadr[b] < 0:
            return None
        out = {"stacked": self.stacked(cid)}
        half = collision_half(self.model, b)
        if half is not None:
            up, ext, pose = rest_info(self.data.xmat[b], half)
            bottom = float(self.data.xpos[b][2]) - ext
            speed = float(np.linalg.norm(self.data.cvel[b]))
            why = ("" if bottom <= 0.04 and pose in ("upright", "face_down") and speed < 0.05 else
                   "support_elevated" if bottom > 0.04 else f"pose_{pose}" if pose not in ("upright", "face_down")
                   else "motion_moving")
            out.update(pushable=not why, not_pushable_because=why, pose_class=pose)
        return out


class LocalObstacles:
    """Static map (exact, assumed known) + crates the robot has observed (last observed pose). Crates whose
    old position was re-observed empty are dropped from the layer. Unobserved space is treated as free
    (optimistic unknown-space policy); NavigateTo's path monitor and the camera correct it on the way."""
    mode = "ideal-local"
    UNKNOWN_SPACE_POLICY = "optimistic: unobserved floor is assumed free; new obstacles invalidate the path"

    def __init__(self, model, data, ws: WorldState, sensors: "LocalSensors"):
        self.model, self.data, self.ws, self.sensors = model, data, ws, sensors
        self.static = _static_ids(model)
        self._static_xy = {n: np.array(data.xpos[model.body(n).id], dtype=float) for n in self.static}

    def positions(self) -> Dict[str, np.ndarray]:
        """Ground occupancy: crates last observed resting on (or moving along) the floor. A crate observed
        up on a shelf is not a floor obstacle; while it is seen moving it is reported by risks() instead."""
        out = dict(self._static_xy)
        for t in self.ws.crates():
            if t.loc_status != "not_confirmed" and t.support != "elevated":
                out[t.track_id] = np.array(t.pose, dtype=float)
        return out

    def movable(self) -> List[str]:
        return [t.track_id for t in self.ws.crates() if t.loc_status != "not_confirmed" and t.support != "elevated"]

    RISK_RECENT_S = 3.0

    def risks(self, now: float) -> List[dict]:
        """Observed crates whose state can still change the drive space: seen moving (at any height), or seen
        up on a shelf / mid-air without evidence yet that they are at rest. Last observed values only."""
        out = []
        for t in self.ws.crates():
            if t.loc_status == "not_confirmed" or now - t.last_seen_t > self.RISK_RECENT_S:
                continue
            if t.motion == "moving" or (t.motion == "unknown" and t.support == "elevated"):
                out.append({"track_id": t.track_id, "xy": [round(float(t.pose[0]), 2), round(float(t.pose[1]), 2)],
                            "z": round(float(t.pose[2]), 2), "support": t.support, "motion": t.motion,
                            "last_seen_t": round(t.last_seen_t, 2), "last_frame": t.last_frame,
                            "visible": t.visible, "source": t.observation_source})
        return out

    def is_moving(self, cid) -> bool:
        """Seen moving in its latest samples (recently). An obstacle seen once is avoided as it is; whether it
        is at rest only matters for pushing it (Track.pushable)."""
        t = self.ws.tracks.get(cid)
        return bool(t is not None and t.motion == "moving" and float(self.data.time) - t.last_seen_t <= self.RISK_RECENT_S)

    def stacked(self, cid) -> bool:
        t = self.ws.tracks.get(cid)
        return bool(t and t.stacked)

    def pose(self, cid):
        t = self.ws.tracks.get(cid)
        if t is None:
            return None, None
        self.sensors.near_field_update(cid)
        up = np.zeros(9)
        up[8] = t.up_z
        if t.samples:
            up[6:9] = t.samples[-1]["up"]          # last observed up-vector row R[2, :]
        return np.array(t.pose, dtype=float), up

    def crate(self, cid) -> Optional[dict]:
        t = self.ws.tracks.get(cid)
        if t is None or t.category != "crate" or t.loc_status == "not_confirmed":
            return None
        ok, why = t.pushable()
        return {"stacked": t.stacked, "pushable": ok, "not_pushable_because": why, "pose_class": t.pose_class,
                "motion": t.motion, "support": t.support}


# =====================================================================
# the ideal-local camera backend + declared sensors
# =====================================================================

class LocalSensors:
    """Owns the segmentation renderer of the robot camera and the declared near-field / bin sensors.
    Must be used from the simulation thread (GL context, live mjData)."""

    def __init__(self, model, data, base, ws: WorldState, log=None):
        if mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_CAMERA, SENSOR_CAMERA) < 0:
            raise PerceptionError(f"camera {SENSOR_CAMERA!r} not in the model")
        self.model, self.data, self.base, self.ws, self.log = model, data, base, ws, log
        self._renderer = None
        self._n = 0
        self.failures = 0
        self.last_error: Optional[str] = None
        self._last_t = -1e9
        self._cam = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_CAMERA, SENSOR_CAMERA)
        self._f = (SENSOR_H / 2) / math.tan(math.radians(float(model.cam_fovy[self._cam])) / 2)
        self._bodies: Dict[str, Tuple[str, Optional[str], List[int]]] = {}   # handle -> (category, color, geoms)
        self._tops: Dict[str, List[int]] = {}
        self._half: Dict[str, Optional[np.ndarray]] = {}
        for b in range(model.nbody):
            nm = _name(model, mujoco.mjtObj.mjOBJ_BODY, b)
            geoms = [g for g in range(model.ngeom) if model.geom_bodyid[g] == b]
            if nm.startswith("ball_"):
                color = next((c for c in ("red", "green", "blue") if nm.endswith(c)), None)
                self._bodies[nm] = ("ball", color, geoms)
            elif nm.startswith("cube_") and model.body_dofnum[b] == 6:
                if nm.endswith("_top"):
                    self._tops[nm[:-4]] = geoms
                else:
                    self._bodies[nm] = ("crate", None, geoms)
                    self._half[nm] = collision_half(model, b)
        floor_bodies = {0} | {b for b in range(model.nbody) if _name(model, mujoco.mjtObj.mjOBJ_BODY, b) == "decor_floor"}
        self._ground = {g for g in range(model.ngeom) if model.geom_bodyid[g] in floor_bodies
                        and (model.geom_type[g] == mujoco.mjtGeom.mjGEOM_PLANE
                             or (float(data.geom_xpos[g][2]) + float(model.geom_size[g][2]) < 0.012))}
        self._chassis = model.body("chassis").id

    # ---------------------------------------------------------------- camera
    def _render(self):
        if self._renderer is None:
            self._renderer = mujoco.Renderer(self.model, SENSOR_H, SENSOR_W)
            self._renderer.enable_segmentation_rendering()
        self._renderer.update_scene(self.data, camera=SENSOR_CAMERA)
        seg = self._renderer.render()
        return np.where(seg[..., 1] == int(mujoco.mjtObj.mjOBJ_GEOM), seg[..., 0], -1)

    def due(self, now: float) -> bool:
        return now - self._last_t >= SENSE_PERIOD_S

    def sense(self, reason: str = "periodic", frame_id: Optional[str] = None, geom_ids=None,
              f_px: Optional[float] = None) -> Observation:
        """One camera observation -> WorldState. `geom_ids` lets the VLM camera hand in its own segmentation
        of the same frame (then its resolution and focal length are used)."""
        now = float(self.data.time)
        self._last_t = now
        try:
            gid = self._render() if geom_ids is None else geom_ids
        except Exception as e:
            self.failures += 1
            self.last_error = f"{type(e).__name__}: {e}"
            raise PerceptionError(f"camera render failed: {self.last_error}") from None
        H, W = gid.shape
        f = self._f if f_px is None else f_px
        self._n += 1
        fid = frame_id or f"s{self._n:05d}"
        counts = np.bincount(gid[gid >= 0].ravel(), minlength=self.model.ngeom)
        cpos = np.array(self.data.cam_xpos[self._cam], dtype=float)
        R = np.array(self.data.cam_xmat[self._cam], dtype=float).reshape(3, 3)
        dets = []
        for h, (cat, color, geoms) in self._bodies.items():
            px = int(sum(counts[g] for g in geoms if g < len(counts)))
            if px <= 0:
                continue
            b = self.model.body(h).id
            p = np.array(self.data.xpos[b], dtype=float)
            dist = float(np.linalg.norm(p - cpos))
            if px < (BALL_MIN_PX if cat == "ball" else CRATE_MIN_PX) * (f / self._f) ** 2 or dist > MAX_RANGE_M:
                continue
            top = self._tops.get(h)
            stacked = bool(top) and int(sum(counts[g] for g in top if g < len(counts))) >= CRATE_MIN_PX // 2
            det = Detection(h, cat, color, p, float(self.data.xmat[b][8]), px, round(dist, 2), stacked)
            if cat == "crate":
                det.up, det.bottom_z, det.pose_class = self._rest(h, b)
            dets.append(det)
        seen = {d.handle for d in dets}
        absent = []
        for tid, tr in self.ws.tracks.items():
            h = self.ws.handle(tid)
            if h in seen or tr.location != "floor":
                continue
            if tr.category == "crate" and tr.support != "floor":
                # an empty floor patch under an old shelf position says nothing about the shelf: no negative
                # evidence for crates last seen off the floor
                continue
            if self._checkable(tr, gid, cpos, R, f, W, H):
                absent.append(h)
        x, y = self.base.get_robot_position()[:2]
        obs = Observation(fid, now, SENSOR_CAMERA, (float(x), float(y), float(self.base.get_robot_yaw())),
                          dets, absent, reason)
        self.ws.ingest(obs)
        return obs

    def _checkable(self, tr, gid, cpos, R, f, W, H) -> bool:
        """Could the camera have seen this object at its last known position in this frame? In the image
        (with margin), in range for its size, and the floor at that spot is what the camera sees there."""
        ground_pt = np.array([tr.pose[0], tr.pose[1], BALL_R if tr.category == "ball" else 0.01])
        rel = R.T @ (ground_pt - cpos)
        if rel[2] >= -0.05:
            return False
        u = W / 2 + f * rel[0] / -rel[2]
        v = H / 2 - f * rel[1] / -rel[2]
        if not (12 <= u < W - 12 and 12 <= v < H - 12):
            return False
        d = float(np.linalg.norm(ground_pt - cpos))
        if tr.category == "ball":
            expected = math.pi * (f * BALL_R / d) ** 2
            if expected < 2 * BALL_MIN_PX * (f / self._f) ** 2:
                return False
        elif d > MAX_RANGE_M - 1.0:
            return False
        patch = gid[int(v) - 2:int(v) + 3, int(u) - 2:int(u) + 3].ravel()
        return bool(len(patch)) and all(int(g) in self._ground for g in patch)

    def _rest(self, h, b):
        half = self._half.get(h)
        if half is None:
            return None, None, ""
        up, ext, pose = rest_info(self.data.xmat[b], half)
        return up, round(float(self.data.xpos[b][2]) - ext, 3), pose

    # ---------------------------------------------------------------- near field
    def _robot_xy(self):
        return np.array(self.data.xpos[self._chassis][:2], dtype=float)

    def near_field_update(self, tid: str) -> bool:
        """If the tracked object is within NEAR_FIELD_M of the chassis, refresh its pose. True if it was."""
        h = self.ws.handle(tid)
        if h is None:
            return False
        b = self.model.body(h).id
        p = np.array(self.data.xpos[b], dtype=float)
        if float(np.linalg.norm(p[:2] - self._robot_xy())) > NEAR_FIELD_M:
            return False
        up, bottom, pose = self._rest(h, b) if h in self._half else (None, None, "")
        self.ws.near_field(h, p, float(self.data.xmat[b][8]), float(self.data.time), up=up, bottom_z=bottom,
                           pose_class=pose)
        return True

    def near_field_check(self, tid: str) -> Optional[bool]:
        """Near-field presence at the last known position: True present, False the spot is within range and
        empty, None the spot is out of near-field range (no information)."""
        tr = self.ws.tracks.get(tid)
        if tr is None:
            return None
        if self.near_field_update(tid):
            return True
        if float(np.linalg.norm(tr.pose[:2] - self._robot_xy())) <= NEAR_FIELD_M - 0.2:
            self.ws.near_field_absent(tid, float(self.data.time))
            return False
        return None

    def close(self):
        if self._renderer is not None:
            try:
                self._renderer.close()
            except Exception:
                pass
            self._renderer = None


# =====================================================================
# the robot-side world model that skills and the executive read (ideal-local)
# =====================================================================

class LocalObject:
    def __init__(self, name, color):
        self.name, self.color = name, color


class LocalWorldModel:
    """Same interface the skills use on agent.world_model.WorldModel, backed by the WorldState."""

    def __init__(self, model, data, base, ws: WorldState, sensors: LocalSensors, oracle_world):
        self.model, self.data, self.base, self.ws, self.sensors = model, data, base, ws, sensors
        self._geo = oracle_world                     # only for the bin-volume geometry and the gripper tip
        self.holding: Optional[str] = None
        self.docked_at: Optional[str] = None

    @property
    def objects(self) -> Dict[str, LocalObject]:
        return {t.track_id: LocalObject(t.track_id, t.color) for t in self.ws.balls()}

    def refresh(self):
        pass

    def handle(self, tid):
        return self.ws.handle(tid)

    def position(self, tid) -> Optional[np.ndarray]:
        tr = self.ws.tracks.get(tid)
        if tr is None:
            return None
        self.sensors.near_field_update(tid)
        return np.array(tr.pose, dtype=float)

    def confirm_present(self, tid) -> Optional[bool]:
        return self.sensors.near_field_check(tid)

    def track_info(self, tid) -> Optional[dict]:
        tr = self.ws.tracks.get(tid)
        return None if tr is None else tr.public(float(self.data.time))

    def tip_position(self):
        return self._geo.tip_position()

    def _bin_sensor(self, tid) -> Optional[str]:
        h = self.ws.handle(tid)
        if h is None:
            return None
        p = np.array(self.data.xpos[self.model.body(h).id], dtype=float)
        c = self._geo.bin_containing(p)
        if c is not None:
            self.ws.set_location(tid, f"bin_{c}", float(self.data.time), "bin_sensor")
        return c

    def locate(self, tid) -> str:
        if self.holding == tid:
            self.ws.set_location(tid, "held", float(self.data.time), "grasp_sensor")
            return "carried"
        tr = self.ws.tracks.get(tid)
        if tr is None:
            return "missing"
        c = self._bin_sensor(tid)
        if c is not None:
            return f"bin_{c}"
        if tr.location in ("held",):
            # released, not in a bin: the robot does not know where it fell until it looks
            return "elsewhere"
        return "floor"

    def robot_xy(self):
        return np.array(self.base.get_robot_position()[:2], dtype=float)

    def distance_to(self, tid) -> Optional[float]:
        p = self.position(tid)
        return None if p is None else float(np.linalg.norm(p[:2] - self.robot_xy()))
