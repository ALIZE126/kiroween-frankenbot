"""Docking-pose selection and obstacle extraction shared by the legacy
state machine and the agent's navigate_to skill."""

from __future__ import annotations

import math

import mujoco
import numpy as np

# Distance from the ball at which the chassis parks so the gripper tip
# lands on the ball in the hover/grasp poses.
DOCK_DISTANCE = 0.353


def get_cube_obstacles(model, data):
    """World positions of every obstacle cube (excluding *_top visuals)."""
    obstacles = []
    for body_id in range(model.nbody):
        name = mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_BODY, body_id)
        if name is None:
            continue
        name_lower = name.lower()
        if name_lower.startswith("cube_") and not name_lower.endswith("_top"):
            obstacles.append(np.array(data.xpos[body_id], dtype=float))
    return obstacles


def compute_docking_point(planner, obstacles, robot_pos, ball_pos,
                          dock_distance=DOCK_DISTANCE, log_tag="[dock]"):
    """
    Pick a dock pose around the ball that the planner can reach.

    Samples 8 candidate poses on a circle of radius dock_distance around
    the ball, ordered natural side first (between robot and ball), then
    ±45°, ±90°, ±135°, 180°.

    Pass 1 takes the first candidate whose endpoint is outside obstacle
    inflation AND whose straight line from the robot is clear.
    Pass 2 relaxes to "endpoint clear" (A* will route around).
    If every angle is blocked the natural pose is returned so the
    planner's no-path fallback keeps the robot still.
    """
    robot_xy = np.array(robot_pos[:2], dtype=float)
    ball_xy = np.array(ball_pos[:2], dtype=float)

    direction = ball_xy - robot_xy
    if np.linalg.norm(direction) < 1e-6:
        natural_angle = 0.0
    else:
        natural_angle = math.atan2(-direction[1], -direction[0])

    offsets_deg = [0, +45, -45, +90, -90, +135, -135, 180]
    candidates = []
    for off_deg in offsets_deg:
        ang = natural_angle + math.radians(off_deg)
        cand_xy = np.array([
            ball_xy[0] + dock_distance * math.cos(ang),
            ball_xy[1] + dock_distance * math.sin(ang),
        ])
        candidates.append((ang, cand_xy))

    chosen_angle = None
    chosen_xy = None
    for ang, cand_xy in candidates:
        if planner.is_occupied(cand_xy, obstacles):
            continue
        if not planner.straight_line_clear(robot_xy, cand_xy, obstacles):
            continue
        chosen_angle, chosen_xy = ang, cand_xy
        break

    if chosen_xy is None:
        for ang, cand_xy in candidates:
            if planner.is_occupied(cand_xy, obstacles):
                continue
            chosen_angle, chosen_xy = ang, cand_xy
            print(f"{log_tag} no straight-line dock — picked endpoint-clear "
                  f"angle (planner will route around)")
            break

    if chosen_xy is None:
        chosen_angle = natural_angle
        chosen_xy = np.array([
            ball_xy[0] + dock_distance * math.cos(natural_angle),
            ball_xy[1] + dock_distance * math.sin(natural_angle),
        ])
        print(f"{log_tag} WARNING: ball appears surrounded — every dock angle blocked")

    off_natural_deg = math.degrees(math.atan2(
        math.sin(chosen_angle - natural_angle),
        math.cos(chosen_angle - natural_angle),
    ))
    print(f"{log_tag} ball position     = {ball_xy}")
    print(f"{log_tag} docking position  = {chosen_xy}")
    print(f"{log_tag} dock distance     = {dock_distance}")
    if abs(off_natural_deg) > 1.0:
        print(f"{log_tag} dock angle off natural by {off_natural_deg:+.0f}° "
              f"(natural side blocked, picked clear angle)")

    return np.array([chosen_xy[0], chosen_xy[1], ball_pos[2]])
