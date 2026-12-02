"""Robot-known world state for perception_mode = ideal-local.

Pure bookkeeping: what the robot has observed about external objects, from which frame, when, and whether
that knowledge can still support an action. Nothing here reads MuJoCo; the only inputs are Observation
records produced by a perception backend (agent/local_perception.py) and the declared near-field sensor.

Per track, visibility and localisation validity are kept apart:
  visible              seen in the most recent camera frame
  not_in_current_view  not seen in the most recent frame; the old record is kept as is
  loc_status
    ok                 position supported by a recent observation
    stale              last seen more than STALE_S ago: fine for driving towards, re-checked before acting
    not_confirmed      the old position was inside the camera's effective view, unoccluded, in range, for
                       CONFIRM_FRAMES consecutive frames, and the object was not there (or the near-field
                       sensor found nothing at it from close by). The position is not deleted, only marked.
    ambiguous          reserved: identity is sim-assisted in this backend, so it is never set here

Positions never change unless an observation changes them. An object moved while unseen keeps its old
pose, old last_seen and old version until the robot looks again.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, List, Optional

import numpy as np

STALE_S = 60.0
CONFIRM_FRAMES = 3
EVIDENCE_KEEP = 6
# crate motion evidence: a "sample" is an observation from a different frame (camera) or a near-field reading,
# at least MOTION_SAMPLE_S after the previous sample. Re-reading the same record is never a sample.
MOTION_SAMPLE_S = 0.2
MOVED_M = 0.03                 # sample-to-sample displacement that counts as moving
TILT_CHANGE = 0.05             # change of the up-vector between samples that counts as moving
STABLE_SAMPLES = 3             # this many consecutive agreeing samples ...
STABLE_SPAN_S = 0.8            # ... spanning at least this long -> stable
FLOOR_BOTTOM_M = 0.04          # lowest point of the object at most this high -> it rests on the floor


@dataclass
class Track:
    track_id: str
    category: str                          # ball | crate
    color: Optional[str]                   # balls only; attribute source below
    pose: np.ndarray                       # last observed position, world frame (m)
    up_z: float = 1.0                      # z of the object's up axis at that observation (crates)
    first_seen_t: float = 0.0
    last_seen_t: float = 0.0
    last_frame: str = ""
    observation_source: str = "camera"     # camera | near_field | bin_sensor
    identity_source: str = "sim_assisted"
    attribute_source: str = "sim_assisted"
    visible: bool = False
    loc_status: str = "ok"
    location: str = "floor"                # floor | held | bin_<color>
    miss_frames: int = 0
    version: int = 0                       # +1 per position update
    stacked: bool = False
    evidence: List[str] = field(default_factory=list)
    # ---- crates only: height / rest pose / motion, from observations alone
    bottom_z: Optional[float] = None       # lowest point at the last observation (m above the floor)
    support: str = "unknown"               # floor | elevated | unknown
    pose_class: str = "unknown"            # upright | face_down (cube on another face) | on_side | tilted
    motion: str = "unknown"                # unknown (no two samples yet) | moving | stable
    motion_since: float = 0.0
    samples: List[Dict] = field(default_factory=list)   # last motion samples {t, frame, xyz, up, source}

    def public(self, now: float) -> Dict:
        return {"track_id": self.track_id, "category": self.category, "color": self.color,
                "xy": [round(float(self.pose[0]), 2), round(float(self.pose[1]), 2)],
                "frame": "world", "visibility": "visible" if self.visible else "not_in_current_view",
                "loc_status": self.loc_status, "location": self.location,
                "last_seen_s_ago": round(now - self.last_seen_t, 1), "last_frame": self.last_frame,
                "observation_source": self.observation_source, "identity_source": self.identity_source,
                "version": self.version,
                **({"z": round(float(self.pose[2]), 2), "bottom_z": None if self.bottom_z is None else round(self.bottom_z, 2),
                    "support": self.support, "pose_class": self.pose_class, "motion": self.motion,
                    "motion_samples": len(self.samples), "pushable": self.pushable()[0],
                    "not_pushable_because": self.pushable()[1]} if self.category == "crate" else {})}

    def pushable(self):
        """(ok, reason) for push_object, from observed state only."""
        if self.category != "crate":
            return False, "not a crate"
        if self.loc_status == "not_confirmed":
            return False, "not_confirmed: not where it was last seen"
        if self.support != "floor":
            return False, f"support_{self.support}: not observed resting on the floor"
        if self.motion != "stable":
            return False, f"motion_{self.motion}: no fresh evidence that it has come to rest"
        if self.pose_class not in ("upright", "face_down"):
            return False, f"pose_{self.pose_class}: push_object supports a crate resting flat (cube crates on any face)"
        return True, ""

    def motion_update(self, now: float, frame: str, pose, up, source: str, bottom_z, pose_class):
        """One observation of a crate's pose. Only a new frame / new near-field reading at least MOTION_SAMPLE_S
        after the last sample is evidence; equal poses from such samples build up to 'stable'."""
        if bottom_z is not None:
            self.bottom_z = float(bottom_z)
            self.support = "floor" if bottom_z <= FLOOR_BOTTOM_M else "elevated"
        if pose_class:
            self.pose_class = pose_class
        last = self.samples[-1] if self.samples else None
        if last is not None and (last["frame"] == frame or now - last["t"] < MOTION_SAMPLE_S):
            return
        up = np.asarray(up if up is not None else [0.0, 0.0, 1.0], dtype=float)
        smp = {"t": round(now, 3), "frame": frame, "xyz": [float(v) for v in pose], "up": [float(v) for v in up],
               "source": source}
        if last is None:
            self.motion, self.motion_since = "unknown", now
        else:
            dp = float(np.linalg.norm(np.asarray(smp["xyz"]) - np.asarray(last["xyz"])))
            du = float(np.linalg.norm(up - np.asarray(last["up"])))
            if dp > MOVED_M or du > TILT_CHANGE:
                if self.motion != "moving":
                    self.motion, self.motion_since = "moving", now
                self.samples = []
            else:
                run = [smp] + list(reversed(self.samples))
                agree = 1
                for a, b in zip(run, run[1:]):
                    if float(np.linalg.norm(np.asarray(a["xyz"]) - np.asarray(b["xyz"]))) > MOVED_M:
                        break
                    agree += 1
                span = smp["t"] - run[min(agree, len(run)) - 1]["t"]
                if agree >= STABLE_SAMPLES and span >= STABLE_SPAN_S and self.motion != "stable":
                    self.motion, self.motion_since = "stable", now
        self.samples = (self.samples + [smp])[-6:]


@dataclass
class Detection:
    handle: str                            # backend-internal instance handle (never leaves the backend/actuation)
    category: str
    color: Optional[str]
    pose: np.ndarray
    up_z: float = 1.0
    pixels: int = 0
    distance_m: float = 0.0
    stacked: bool = False
    up: Optional[tuple] = None             # crates: world up-vector of the body frame's columns (R[2, :])
    bottom_z: Optional[float] = None       # crates: lowest point of the collision box
    pose_class: str = ""                   # crates: upright | face_down | on_side | tilted


@dataclass
class Observation:
    frame_id: str
    sim_time: float
    camera: str
    robot_pose: tuple                      # (x, y, yaw) from the robot's own state
    detections: List[Detection]
    checked_absent: List[str]              # handles of known tracks whose old position was checkable and empty
    reason: str = "periodic"


class WorldState:
    PREFIX = {"ball": "b", "crate": "c"}

    def __init__(self):
        self.tracks: Dict[str, Track] = {}
        self._by_handle: Dict[str, str] = {}       # handle -> track id (sim-assisted association)
        self._handle_of: Dict[str, str] = {}       # track id -> handle (actuation only)
        self._n = {"ball": 0, "crate": 0}
        self.events: List[Dict] = []               # drained by the executive
        self.frames: List[Dict] = []               # recent frame summaries
        self.version = 0                           # +1 per change that matters to decisions

    # ---------------------------------------------------------------- ids and handles
    def track_of(self, handle: str) -> Optional[str]:
        return self._by_handle.get(handle)

    def handle(self, track_id: str) -> Optional[str]:
        """Instance handle for actuation (weld) and for the declared sensors. Planning code must not use it."""
        return self._handle_of.get(track_id)

    def _new(self, det: Detection, now: float, frame: str, source: str) -> Track:
        self._n[det.category] += 1
        tid = f"{self.PREFIX[det.category]}{self._n[det.category]:02d}"
        tr = Track(tid, det.category, det.color, np.array(det.pose, dtype=float), det.up_z, now, now, frame,
                   source, visible=(source == "camera"), stacked=det.stacked)
        tr.evidence.append(frame)
        if det.category == "crate":
            tr.motion_update(now, frame, det.pose, det.up, source, det.bottom_z, det.pose_class)
        self.tracks[tid] = tr
        self._by_handle[det.handle] = tid
        self._handle_of[tid] = det.handle
        self.version += 1
        self.events.append({"type": "first_observed", "track_id": tid, "category": det.category,
                            "color": det.color, "t": round(now, 2), "frame": frame, "source": source})
        return tr

    # ---------------------------------------------------------------- updates
    def ingest(self, obs: Observation) -> List[str]:
        """A camera frame. Returns the track ids seen in it."""
        seen = []
        now = obs.sim_time
        for det in obs.detections:
            tid = self._by_handle.get(det.handle)
            if tid is None:
                tr = self._new(det, now, obs.frame_id, "camera")
            else:
                tr = self.tracks[tid]
                self._update_pose(tr, det.pose, det.up_z, now, obs.frame_id, "camera")
                tr.stacked = det.stacked
                if tr.category == "crate":
                    tr.motion_update(now, obs.frame_id, det.pose, det.up, "camera", det.bottom_z, det.pose_class)
            tr.visible = True
            tr.miss_frames = 0
            seen.append(tr.track_id)
        absent = {self._by_handle[h] for h in obs.checked_absent if h in self._by_handle}
        for tid, tr in self.tracks.items():
            if tid in seen:
                continue
            tr.visible = False
            if tid in absent and tr.location == "floor":
                tr.miss_frames += 1
                if tr.miss_frames >= CONFIRM_FRAMES and tr.loc_status != "not_confirmed":
                    self._not_confirmed(tr, now, obs.frame_id, f"old position in view for {tr.miss_frames} frames, "
                                                                f"object not there")
            elif tid not in absent:
                tr.miss_frames = 0                  # window must be consecutive
            if tr.loc_status == "ok" and now - tr.last_seen_t > STALE_S:
                tr.loc_status = "stale"
        self.frames.append({"frame_id": obs.frame_id, "t": round(now, 2), "reason": obs.reason,
                            "robot_pose": [round(float(v), 2) for v in obs.robot_pose], "seen": list(seen),
                            "checked_absent": sorted(absent)})
        self.frames = self.frames[-60:]
        return seen

    def near_field(self, handle: str, pose, up_z: float, now: float, up=None, bottom_z=None,
                   pose_class: str = "") -> Optional[str]:
        """Declared near-field sensor reading for one object within its range (pose and rest attitude only;
        no velocity, no contact)."""
        tid = self._by_handle.get(handle)
        if tid is None:
            return None                              # near-field never creates tracks of unseen objects
        tr = self.tracks[tid]
        self._update_pose(tr, pose, up_z, now, "near_field", "near_field")
        if tr.category == "crate":
            tr.motion_update(now, f"nf@{now:.2f}", pose, up, "near_field", bottom_z, pose_class)
        tr.miss_frames = 0
        return tid

    def near_field_absent(self, tid: str, now: float):
        tr = self.tracks.get(tid)
        if tr is not None and tr.location == "floor" and tr.loc_status != "not_confirmed":
            self._not_confirmed(tr, now, "near_field", "near-field sensor finds nothing at the last position")

    def set_location(self, tid: str, location: str, now: float, source: str):
        tr = self.tracks.get(tid)
        if tr is None or tr.location == location:
            return
        tr.location = location
        tr.observation_source = source
        tr.last_seen_t = now
        tr.loc_status = "ok"
        self.version += 1

    def _update_pose(self, tr: Track, pose, up_z, now, frame, source):
        pose = np.array(pose, dtype=float)
        moved = float(np.linalg.norm(pose[:2] - tr.pose[:2]))
        was = tr.loc_status
        tr.pose, tr.up_z, tr.last_seen_t, tr.last_frame, tr.observation_source = pose, up_z, now, frame, source
        if frame not in tr.evidence:
            tr.evidence = (tr.evidence + [frame])[-EVIDENCE_KEEP:]
        if moved > 0.02:
            tr.version += 1
            self.version += 1
        if source == "camera" and tr.location not in ("floor", "held") and pose[2] < 0.035:
            tr.location = "floor"          # seen lying on the floor again (e.g. after a missed drop)
        tr.loc_status = "ok"
        if was == "not_confirmed":
            self.version += 1
            self.events.append({"type": "relocated", "track_id": tr.track_id, "t": round(now, 2), "frame": frame,
                                "xy": [round(float(pose[0]), 2), round(float(pose[1]), 2)], "moved_m": round(moved, 2)})

    def _not_confirmed(self, tr: Track, now, frame, why):
        tr.loc_status = "not_confirmed"
        self.version += 1
        self.events.append({"type": "not_confirmed", "track_id": tr.track_id, "t": round(now, 2), "frame": frame,
                            "xy": [round(float(tr.pose[0]), 2), round(float(tr.pose[1]), 2)], "why": why})

    def drain(self) -> List[Dict]:
        ev, self.events = self.events, []
        return ev

    # ---------------------------------------------------------------- queries
    def balls(self) -> List[Track]:
        return [t for t in self.tracks.values() if t.category == "ball"]

    def crates(self) -> List[Track]:
        return [t for t in self.tracks.values() if t.category == "crate"]

    def public(self, now: float) -> List[Dict]:
        return [t.public(now) for t in self.tracks.values()]
