"""Presentation-only cameras; never used as the robot's perception input.

The rack opening is seen from the east so neither row of shelves hides the
falling crates. Free cameras follow live body positions, without moving any
camera, body, or geometry in the physics model.
"""
from __future__ import annotations

from collections.abc import Sequence

import mujoco
import numpy as np


AISLE_MOUTH = (-1.8, 2.9)


def camera_for(model: mujoco.MjModel, data: mujoco.MjData, *,
               mode: str = "auto", focus: Sequence[float] | None = None) -> mujoco.MjvCamera | str:
    """Return an audience camera for a 16:9 presentation renderer.

    ``auto`` frames the chassis and ``focus`` (world xy or xyz); by default it
    frames the falling-crate aisle. ``grip`` shows the robot and a nearby pick
    target closely. ``arena``/``overview`` select the authored whole-room view.
    Calls are stateless, so separate sessions cannot affect one another.
    """
    if mode in {"arena", "overview"}:
        return "overview"
    if mode not in {"auto", "grip"}:
        raise ValueError(f"unknown camera mode {mode!r}; expected auto, grip, arena or overview")

    robot = np.asarray(data.xpos[model.body("chassis").id], dtype=float)
    target = np.asarray(AISLE_MOUTH if focus is None else focus, dtype=float)
    if target.ndim != 1 or target.size not in (2, 3) or not np.isfinite(target).all():
        raise ValueError("camera focus must contain finite world xy or xyz coordinates")

    camera = mujoco.MjvCamera()
    camera.type = mujoco.mjtCamera.mjCAMERA_FREE
    camera.azimuth = 180.0
    camera.elevation = -48.0
    separation = float(np.linalg.norm(target[:2] - robot[:2]))
    if mode == "grip":
        # Only a local target belongs in a close view. A distant navigation
        # goal must not pull the gripper out of its own picture.
        local = target[:2] if focus is not None and separation < 1.0 else robot[:2]
        camera.lookat[:2] = .55 * robot[:2] + .45 * local
        camera.lookat[2] = .37
        camera.distance = 1.95
        camera.azimuth = 150.0
        camera.elevation = -55.0
    else:
        camera.lookat[:2] = .55 * robot[:2] + .45 * target[:2]
        # Looking a little toward the approaching robot leaves headroom for
        # the arm and keeps its chassis clear of the lower edge of the frame.
        camera.lookat[0] += .12
        camera.lookat[2] = .46
        camera.distance = 3.1 + .48 * separation
    return camera


def annotate_scene(scene: mujoco.MjvScene,
                   annotations: Sequence[tuple[str, Sequence[float], Sequence[float]]]) -> int:
    """Add audience labels after ``update_scene`` and before ``render``.

    Each entry is ``(label, observed_world_xyz, rgba)``. The caller supplies
    observed positions; this helper has no access to hidden world state.
    Small raised pins distinguish these overlays from physical objects.
    Labels disappear on the next ``update_scene`` unless supplied again.
    Returns the number added, stopping safely at the scene's geometry limit.
    """
    added = 0
    for label, xyz, rgba in annotations:
        if scene.ngeom >= scene.maxgeom:
            break
        pos = np.asarray(xyz, dtype=float).copy()
        color = np.asarray(rgba, dtype=np.float32)
        if pos.shape != (3,) or color.shape != (4,) or not np.isfinite(pos).all() or not np.isfinite(color).all():
            raise ValueError("audience annotations require finite xyz and rgba values")
        pos[2] += .12
        geom = scene.geoms[scene.ngeom]
        mujoco.mjv_initGeom(geom, mujoco.mjtGeom.mjGEOM_SPHERE,
                           np.full(3, .015), pos, np.eye(3).ravel(), color)
        geom.category = mujoco.mjtCatBit.mjCAT_DECOR
        geom.label = str(label).encode("utf-8")[:99].decode("utf-8", errors="ignore")
        scene.ngeom += 1
        added += 1
    return added
