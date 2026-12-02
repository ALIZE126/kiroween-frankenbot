"""Reachability analysis on the planner's own grid.

PlannerGrid mirrors GridPlanner's occupancy rule (cells closer than
obstacle_radius to a cube_* body centre are blocked), its 8-connectivity
and its bounds, but with numpy so a question like "can the robot dock
next to this ball?" costs milliseconds instead of a full A* run.

Used by the scene validator, by the simulated perception (what the
high-level agent is told about reachability) and by the skill layer
(choosing a dock that can actually be reached, diagnosing what blocks one).
The A* planner itself is not touched.
"""

from __future__ import annotations

import heapq
import math
from collections import deque
from typing import Dict, Iterable, List, Optional, Sequence, Tuple

import numpy as np

DOCK_DISTANCE = 0.353          # same value navigation.docking uses


class PlannerGrid:
    """Vectorised copy of GridPlanner's grid, occupancy test and 8-connectivity."""

    def __init__(self):
        from frankenbot.navigation.grid_planner import GridPlanner
        gp = GridPlanner()
        self.res = gp.grid_resolution
        self.wmin = gp.world_min
        self.wmax = gp.world_max
        self.radius = gp.obstacle_radius
        self.n = int(round((self.wmax - self.wmin) / self.res)) + 1
        axis = self.wmin + self.res * np.arange(self.n)
        self.X, self.Y = np.meshgrid(axis, axis, indexing="ij")     # [gx, gy]

    # ---- grid helpers
    def cell(self, x, y):
        return (int(round((x - self.wmin) / self.res)),
                int(round((y - self.wmin) / self.res)))

    def in_bounds(self, c):
        return 0 <= c[0] < self.n and 0 <= c[1] < self.n

    def occupancy(self, xy: Iterable[Tuple[float, float]]) -> np.ndarray:
        occ = np.zeros((self.n, self.n), dtype=bool)
        r2 = self.radius ** 2
        for x, y in xy:
            occ |= (self.X - x) ** 2 + (self.Y - y) ** 2 < r2
        return occ

    def add_obstacle(self, occ: np.ndarray, x, y) -> np.ndarray:
        return occ | ((self.X - x) ** 2 + (self.Y - y) ** 2 < self.radius ** 2)

    # ---- connectivity
    def reachable(self, occ: np.ndarray, start_xy=(0.0, 0.0)) -> np.ndarray:
        """Cells A* could reach from start (it never checks the start cell)."""
        seen = np.zeros_like(occ)
        s = self.cell(*start_xy)
        if not self.in_bounds(s):
            return seen
        seen[s] = True
        q = deque([s])
        n = self.n
        while q:
            cx, cy = q.popleft()
            for dx in (-1, 0, 1):
                for dy in (-1, 0, 1):
                    if dx == 0 and dy == 0:
                        continue
                    nx, ny = cx + dx, cy + dy
                    if 0 <= nx < n and 0 <= ny < n and not seen[nx, ny] and not occ[nx, ny]:
                        seen[nx, ny] = True
                        q.append((nx, ny))
        return seen

    def distance_field(self, occ: np.ndarray, start_xy) -> np.ndarray:
        """Shortest grid path length (m) from start to every free cell; inf if unreachable."""
        n = self.n
        dist = np.full((n, n), np.inf)
        s = self.cell(*start_xy)
        if not self.in_bounds(s):
            return dist
        dist[s] = 0.0
        heap = [(0.0, s)]
        steps = [(dx, dy, self.res * math.hypot(dx, dy))
                 for dx in (-1, 0, 1) for dy in (-1, 0, 1) if dx or dy]
        while heap:
            d, (cx, cy) = heapq.heappop(heap)
            if d > dist[cx, cy]:
                continue
            for dx, dy, w in steps:
                nx, ny = cx + dx, cy + dy
                if 0 <= nx < n and 0 <= ny < n and not occ[nx, ny]:
                    nd = d + w
                    if nd < dist[nx, ny]:
                        dist[nx, ny] = nd
                        heapq.heappush(heap, (nd, (nx, ny)))
        return dist

    def point_reachable(self, reach: np.ndarray, x, y) -> bool:
        c = self.cell(x, y)
        return self.in_bounds(c) and bool(reach[c])

    # ---- docking
    def dock_ring(self, ball_xy, n_angles=16) -> List[Tuple[float, float]]:
        out = []
        for k in range(n_angles):
            a = 2.0 * math.pi * k / n_angles
            out.append((ball_xy[0] + DOCK_DISTANCE * math.cos(a),
                        ball_xy[1] + DOCK_DISTANCE * math.sin(a)))
        return out

    def dock_candidates(self, ball_xy, occ, reach, n_angles=16) -> List[Tuple[float, float]]:
        """Free, reachable parking spots on the docking ring around a ball."""
        out = []
        for p in self.dock_ring(ball_xy, n_angles):
            c = self.cell(*p)
            if self.in_bounds(c) and not occ[c] and reach[c]:
                out.append(p)
        return out

    def best_dock(self, ball_xy, occ, dist, exclude: Sequence[Tuple[float, float]] = (),
                  n_angles=16) -> Optional[Tuple[Tuple[float, float], float]]:
        """The reachable dock with the shortest path, as ((x, y), path_length_m)."""
        best = None
        for p in self.dock_ring(ball_xy, n_angles):
            if any(math.hypot(p[0] - e[0], p[1] - e[1]) < 0.15 for e in exclude):
                continue
            c = self.cell(*p)
            if not self.in_bounds(c) or occ[c]:
                continue
            d = dist[c]
            if np.isfinite(d) and (best is None or d < best[1]):
                best = (p, float(d))
        return best

    def blockers_of(self, obstacles: Dict[str, Tuple[float, float]], movable: Iterable[str],
                    start_xy, ball_xy) -> List[str]:
        """Movable obstacles whose removal (one at a time) makes the ball dockable."""
        out = []
        for oid in movable:
            rest = [(x, y) for k, (x, y) in obstacles.items() if k != oid]
            occ = self.occupancy(rest)
            reach = self.reachable(occ, start_xy)
            if self.dock_candidates(ball_xy, occ, reach):
                out.append(oid)
        return out

    def corridor_width(self, occ: np.ndarray, reach: np.ndarray, x0, y0, axis: str, span: float = 4.0):
        """Free width (m) of the reachable cells crossing (x0, y0) along `axis` ('x' or 'y')."""
        c = self.cell(x0, y0)
        if not self.in_bounds(c):
            return 0.0
        line = (reach[:, c[1]] if axis == "x" else reach[c[0], :])
        idx = c[0] if axis == "x" else c[1]
        if not line[idx]:
            return 0.0
        lo = hi = idx
        while lo - 1 >= 0 and line[lo - 1]:
            lo -= 1
        while hi + 1 < len(line) and line[hi + 1]:
            hi += 1
        return (hi - lo + 1) * self.res
