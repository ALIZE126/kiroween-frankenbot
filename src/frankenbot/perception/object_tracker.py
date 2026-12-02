"""Explicit simulation-ground-truth adapter; not a vision detector."""
import numpy as np


class ObjectTracker:
    def __init__(self, model, data):
        self.model, self.data = model, data
        self._balls = [(i, model.body(i).name) for i in range(model.nbody)
                       if model.body(i).name.startswith("ball_")]

    def get_balls(self, excluded_names=None):
        excluded = excluded_names or set()
        return [{"name": name, "body_id": index, "color": name.rsplit("_", 1)[-1],
                 "position": np.array(self.data.xpos[index], copy=True)}
                for index, name in self._balls if name not in excluded]

    def get_nearest_ball(self, robot_pos, excluded_names=None):
        return min(self.get_balls(excluded_names),
                   key=lambda ball: np.linalg.norm(ball["position"][:2] - robot_pos[:2]), default=None)
