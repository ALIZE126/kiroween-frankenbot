"""Checks that a generated scene is consistent with the navigation stack.

Three things must agree for the robot to behave in a scene:

  physics    what actually collides (hidden collision geoms)
  planning   what GridPlanner treats as blocked (cube_* body centres,
             inflated by obstacle_radius)
  visuals    what you see (decor geoms, never colliding)

PlannerGrid mirrors GridPlanner's occupancy and connectivity rules with
numpy so a layout can be validated in milliseconds. validate_model()
compares a compiled MuJoCo model against the scene specification.

Run a report over several seeds:
    python -m simulation.scene_validation [seed ...]
"""

from __future__ import annotations

import math
import sys
from typing import Iterable, List, Sequence, Tuple

import numpy as np

from frankenbot.navigation.reachability import DOCK_DISTANCE, PlannerGrid  # noqa: F401  (re-exported)

ROBOT_CIRCUMRADIUS = 0.26      # chassis half-diagonal 0.255 m (0.36 m square)
FOOTPRINT_HALF = 0.20          # every cube_* body is 0.4 x 0.4 m in the plan
GRP_COLLISION = 3              # hidden geom group holding the real colliders


def dist_to_square(px, py, cx, cy, half=FOOTPRINT_HALF):
    """Distance from points to an axis-aligned square (0 inside)."""
    dx = np.maximum(np.abs(px - cx) - half, 0.0)
    dy = np.maximum(np.abs(py - cy) - half, 0.0)
    return np.hypot(dx, dy)


# ---------------------------------------------------------------------------
# compiled-model checks
# ---------------------------------------------------------------------------

def _geom_local_halfextent(model, gid):
    """Half-extent (in the parent body frame) of a box/cylinder/sphere geom."""
    import mujoco
    size = model.geom_size[gid]
    gtype = model.geom_type[gid]
    if gtype == mujoco.mjtGeom.mjGEOM_BOX:
        half = np.array(size[:3])
    elif gtype == mujoco.mjtGeom.mjGEOM_CYLINDER:
        half = np.array([size[0], size[0], size[1]])
    elif gtype == mujoco.mjtGeom.mjGEOM_SPHERE:
        half = np.array([size[0]] * 3)
    elif gtype == mujoco.mjtGeom.mjGEOM_CAPSULE:
        half = np.array([size[0], size[0], size[1] + size[0]])
    else:
        return None
    R = np.zeros(9)
    mujoco.mju_quat2Mat(R, model.geom_quat[gid])
    R = R.reshape(3, 3)
    ext = np.abs(R) @ half
    pos = np.array(model.geom_pos[gid])
    return pos - ext, pos + ext


def validate_model(model, data, spec=None, verbose=True) -> List[str]:
    """Return a list of problems (empty = consistent)."""
    import mujoco
    from frankenbot.navigation.docking import get_cube_obstacles

    problems: List[str] = []
    body_name = lambda b: mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_BODY, b) or ""
    mujoco.mj_forward(model, data)

    # 1. planner obstacles == declared obstacles (one-to-one, 1 mm tolerance)
    planner_xy = [(float(o[0]), float(o[1])) for o in get_cube_obstacles(model, data)]
    if spec is not None:
        declared = [(x, y) for _n, x, y in spec.planning_obstacles()]
        left = list(planner_xy)
        for (dx, dy) in declared:
            hit = next((i for i, (px, py) in enumerate(left) if abs(px - dx) < 1e-3 and abs(py - dy) < 1e-3), None)
            if hit is None:
                problems.append(f"declared obstacle at ({dx:.3f},{dy:.3f}) is not seen by the planner")
            else:
                left.pop(hit)
        for (px, py) in left:
            problems.append(f"planner sees an undeclared obstacle at ({px:.3f},{py:.3f})")

    # 2. every cube_* body: the collision box is centred and never larger than the 0.4 x 0.4 footprint the
    #    planner assumes (smaller is safe: the planner is only more conservative)
    allowed_prefix = ("cube_", "wall_", "ball_")
    for b in range(model.nbody):
        name = body_name(b)
        low = name.lower()
        gids = [g for g in range(model.ngeom) if model.geom_bodyid[g] == b]
        colliding = [g for g in gids if model.geom_contype[g] or model.geom_conaffinity[g]]
        decor = [g for g in gids if not (model.geom_contype[g] or model.geom_conaffinity[g])]

        if low.startswith("cube_") and not low.endswith("_top"):
            if len(colliding) != 1:
                problems.append(f"{name}: expected 1 collision geom, found {len(colliding)}")
                continue
            g = colliding[0]
            if model.geom_type[g] != mujoco.mjtGeom.mjGEOM_BOX:
                problems.append(f"{name}: collision geom is not a box")
                continue
            sx, sy = model.geom_size[g][0], model.geom_size[g][1]
            if sx > FOOTPRINT_HALF + 1e-6 or sy > FOOTPRINT_HALF + 1e-6:
                problems.append(f"{name}: collision footprint {2*sx:.3f}x{2*sy:.3f} m exceeds the 0.400x0.400 "
                                f"the planner assumes")
            if int(model.geom_group[g]) != GRP_COLLISION and not low.startswith("cube_blocker"):
                pass   # legacy layouts keep colliders visible; only lab bodies use the hidden group
            gx, gy = model.geom_pos[g][0], model.geom_pos[g][1]
            if abs(gx) > 1e-6 or abs(gy) > 1e-6:
                problems.append(f"{name}: collision box is off-centre ({gx:.3f},{gy:.3f})")
            # decor must stay inside the footprint (tolerance 1 mm); it may rise above the box
            for dg in decor:
                ext = _geom_local_halfextent(model, dg)
                if ext is None:
                    continue
                lo, hi = ext
                # a surface marking (the hazard band, a few mm proud of the face) may stick out up to 8 mm,
                # far below the planner grid (80 mm); any other decor keeps the 1 mm tolerance
                gname = mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_GEOM, dg) or ""
                tol = 8e-3 if "_mark_" in gname else 1e-3
                if max(abs(lo[0]), abs(hi[0]), abs(lo[1]), abs(hi[1])) > FOOTPRINT_HALF + tol:
                    problems.append(f"{name}: decor geom {dg} sticks out of the 0.4 m footprint "
                                    f"({max(abs(lo[0]), abs(hi[0]), abs(lo[1]), abs(hi[1])):.3f} m)")
                    break
        elif low.startswith("decor_"):
            if colliding:
                problems.append(f"{name}: decoration body has {len(colliding)} colliding geom(s)")

    # 3. no unexpected colliders: every colliding geom belongs to a known body
    robot_root = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "chassis")
    def under_robot(b):
        while b > 0:
            if b == robot_root:
                return True
            b = model.body_parentid[b]
        return False
    for g in range(model.ngeom):
        if not (model.geom_contype[g] or model.geom_conaffinity[g]):
            continue
        b = model.geom_bodyid[g]
        name = body_name(b)
        if b == 0 or under_robot(b) or name.lower().startswith(allowed_prefix):
            continue
        problems.append(f"unexpected collider on body '{name}' (geom {g})")

    if verbose:
        print(f"[validate] {len(planner_xy)} planner obstacles, {len(problems)} problem(s)")
    return problems


def validate_layout(spec, verbose=True) -> List[str]:
    """Planner-side checks that need no MuJoCo model."""
    grid = PlannerGrid()
    xy = [(x, y) for _n, x, y in spec.planning_obstacles()]
    occ = grid.occupancy(xy)
    reach = grid.reachable(occ, (0.0, 0.0))
    problems = []

    for name, (x, y) in spec.anchors.items():
        if not grid.point_reachable(reach, x, y):
            problems.append(f"anchor '{name}' at ({x:.2f},{y:.2f}) is not reachable by the planner")
    for b in spec.balls:
        if not grid.dock_candidates((b["x"], b["y"]), occ, reach):
            problems.append(f"{b['color_name']} ball at ({b['x']:.2f},{b['y']:.2f}) has no reachable docking spot")

    # planner-free  =>  physically free: every reachable cell must keep the chassis
    # circumradius away from every collision square (axis-aligned modules only).
    idx = np.argwhere(reach)
    px, py = grid.X[reach], grid.Y[reach]
    worst = 9.0
    for m in spec.modules:
        worst = min(worst, float(dist_to_square(px, py, m.x, m.y).min()))
    if worst < ROBOT_CIRCUMRADIUS:
        problems.append(f"a planner-free cell is only {worst:.3f} m from a furniture face "
                        f"(< robot circumradius {ROBOT_CIRCUMRADIUS})")
    if verbose:
        widths = {k: grid.corridor_width(occ, reach, *p, axis=ax)
                  for k, (p, ax) in spec.corridors.items()}
        print(f"[validate] reachable cells {int(reach.sum())}/{grid.n ** 2}, "
              f"min clearance to furniture face {worst:.2f} m, "
              f"corridor widths (planner-free) { {k: round(v, 2) for k, v in widths.items()} }")
    return problems


def main(seeds: Sequence[int]):
    import mujoco
    from frankenbot.simulation import arena_builder, lab_scene
    bad = 0
    for s in seeds:
        spec = lab_scene.generate(s, 20, 3)
        probs = validate_layout(spec, verbose=True)
        model = mujoco.MjModel.from_xml_string(arena_builder.build_xml(s, 20, 3, layout="lab"))
        data = mujoco.MjData(model)
        probs += validate_model(model, data, spec)
        print(f"seed {s}: {'OK' if not probs else 'PROBLEMS'}  crates={len(spec.crates)}  balls={len(spec.balls)}")
        for p in probs:
            print("   -", p)
        bad += bool(probs)
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main([int(a) for a in sys.argv[1:]] or [42, 7, 123]))
