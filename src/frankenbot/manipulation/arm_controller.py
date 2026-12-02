"""Cartesian arm adapter with actuator motion and checked constraint attachment."""
import mujoco
import numpy as np


class ArmController:
    def __init__(self, model, data):
        self.model, self.data = model, data
        self._axes = [model.actuator(n + "_target").id for n in ("arm_x", "arm_y", "arm_z")]
        self._fingers = [model.actuator(n + "_target").id for n in ("finger_left", "finger_right")]
        self._wrist = model.body("gripper_base").id
        self._tip = model.site("gripper_tip").id

    def _pose(self, x, y, height):
        self.data.ctrl[self._axes] = [x, y, height - .62]

    def home(self):
        self._pose(.12, 0, .55)

    home_pose = home

    def hover_pick_pose(self):
        self._pose(.352, 0, .15)

    def reach_pick_pose(self):
        self._pose(.352, 0, .084)

    def lift_pose(self):
        self._pose(.352, 0, .55)

    def drop_pose(self, color):
        self._pose(-.10, {"red": -.14, "green": 0, "blue": .14}[color], .45)

    def open_gripper(self):
        self.data.ctrl[self._fingers] = .025

    def close_gripper(self):
        self.data.ctrl[self._fingers] = 0

    def close_all_bin_doors(self):
        """Bins in this independently authored model have fixed open rims."""

    def attach_ball(self, name):
        ball = self.model.body(name).id
        if np.linalg.norm(self.data.xpos[ball] - self.data.site_xpos[self._tip]) > .09:
            return False
        inverse_position, inverse_rotation = np.empty(3), np.empty(4)
        relative_position, relative_rotation = np.empty(3), np.empty(4)
        mujoco.mju_negPose(inverse_position, inverse_rotation, self.data.xpos[self._wrist], self.data.xquat[self._wrist])
        mujoco.mju_mulPose(relative_position, relative_rotation, inverse_position, inverse_rotation,
                           self.data.xpos[ball], self.data.xquat[ball])
        equality = self.model.equality("weld_" + name).id
        self.model.eq_data[equality, :3] = 0
        self.model.eq_data[equality, 3:6] = relative_position
        self.model.eq_data[equality, 6:10] = relative_rotation
        self.data.eq_active[equality] = 1
        return True

    def detach_ball(self, name):
        self.data.eq_active[self.model.equality("weld_" + name).id] = 0
        return True
