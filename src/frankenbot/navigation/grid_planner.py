"""Independent A* adapter; existing user-owned reachability uses this grid contract."""
import heapq
import itertools
import math
import threading
import numpy as np


class GridPlanner:
    def __init__(self, grid_resolution=.08, obstacle_radius=.55, world_min=-3.8, world_max=3.8):
        self.grid_resolution, self.obstacle_radius = grid_resolution, obstacle_radius
        self.world_min, self.world_max = world_min, world_max
        self.last_plan = None
        self._pending, self._ready, self._result = False, False, None
        self._lock = threading.Lock()

    def is_occupied(self, point, obstacles):
        point = np.asarray(point)[:2]
        if np.any(point < self.world_min) or np.any(point > self.world_max):
            return True
        return any(np.linalg.norm(point - np.asarray(o)[:2]) < self.obstacle_radius for o in obstacles)

    def straight_line_clear(self, start, goal, obstacles):
        a, b = np.asarray(start)[:2], np.asarray(goal)[:2]
        for fraction in np.linspace(0, 1, max(2, int(np.linalg.norm(b - a) / .025) + 2)):
            if self.is_occupied(a + fraction * (b - a), obstacles):
                return False
        return True

    def plan_path(self, robot_pos, target_pos, obstacles):
        a, b = np.array(robot_pos[:2]), np.array(target_pos[:2])
        r, lo, hi = self.grid_resolution, self.world_min, self.world_max
        n = round((hi - lo) / r) + 1
        to_cell = lambda p: tuple(np.rint((p - lo) / r).astype(int))
        to_xy = lambda cell: lo + r * np.array(cell)
        start, goal = to_cell(a), to_cell(b)
        axis = lo + np.arange(n) * r
        xx, yy = np.meshgrid(axis, axis, indexing="ij")
        occupied = np.zeros((n, n), dtype=bool)
        for obstacle in obstacles:
            occupied |= (xx - obstacle[0]) ** 2 + (yy - obstacle[1]) ** 2 < self.obstacle_radius ** 2
        path = []
        if not self.is_occupied(b, obstacles) and all(0 <= c < n for c in start + goal):
            if self.straight_line_clear(a, b, obstacles):
                path = [a.tolist(), b.tolist()]
            else:
                counter = itertools.count()
                heap, distance, previous = [(0, next(counter), start)], {start: 0}, {}
                while heap:
                    _, _, cell = heapq.heappop(heap)
                    if cell == goal:
                        cells = [goal]
                        while cells[-1] != start:
                            cells.append(previous[cells[-1]])
                        raw = [a.tolist()] + [to_xy(c).tolist() for c in reversed(cells)] + [b.tolist()]
                        path = [raw[0]]
                        index = 0
                        while index < len(raw) - 1:
                            end = len(raw) - 1
                            while end > index + 1 and not self.straight_line_clear(raw[index], raw[end], obstacles):
                                end -= 1
                            path.append(raw[end])
                            index = end
                        break
                    for dx, dy in itertools.product((-1, 0, 1), repeat=2):
                        if not (dx or dy):
                            continue
                        nxt = cell[0] + dx, cell[1] + dy
                        if not all(0 <= c < n for c in nxt) or occupied[nxt]:
                            continue
                        if dx and dy and (occupied[cell[0] + dx, cell[1]] or occupied[cell[0], cell[1] + dy]):
                            continue
                        cost = distance[cell] + math.hypot(dx, dy)
                        if cost < distance.get(nxt, math.inf):
                            distance[nxt], previous[nxt] = cost, cell
                            heuristic = math.hypot(nxt[0] - goal[0], nxt[1] - goal[1])
                            heapq.heappush(heap, (cost + heuristic, next(counter), nxt))
        self.last_plan = {"success": bool(path), "waypoints": path, "start": a.tolist(), "goal": b.tolist(),
                          "obstacles": [np.asarray(o)[:2].tolist() for o in obstacles],
                          "obstacle_radius": self.obstacle_radius}
        return path

    def start_async_plan(self, robot_pos, target_pos, obstacles):
        with self._lock:
            if self._pending:
                return False
            self._pending, self._ready = True, False
        args = np.array(robot_pos), np.array(target_pos), [np.array(o) for o in obstacles]

        def work():
            try:
                result = self.plan_path(*args)
            except Exception:
                self.last_plan = {"success": False, "waypoints": []}
                result = []
            with self._lock:
                self._result, self._ready, self._pending = result, True, False

        threading.Thread(target=work, daemon=True).start()
        return True

    def is_planning(self):
        with self._lock:
            return self._pending

    def is_plan_ready(self):
        with self._lock:
            return self._ready

    def consume_plan_result(self):
        with self._lock:
            result = self._result
            self._result, self._ready = None, False
            return result
