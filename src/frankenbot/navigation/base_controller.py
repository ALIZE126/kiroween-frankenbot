"""Planar velocity-actuated base. No wheel or drivetrain dynamics are claimed."""
import math
import numpy as np


class BaseController:
    def __init__(self, model, data, **_):
        self.model, self.data = model, data
        self.chassis_body_id = model.body("chassis").id
        self._act = [model.actuator(name).id for name in ("drive_x", "drive_y", "drive_yaw")]

    def get_robot_position(self):
        return self.data.xpos[self.chassis_body_id].copy()

    def get_robot_yaw(self):
        rotation = self.data.xmat[self.chassis_body_id].reshape(3, 3)
        return math.atan2(rotation[1, 0], rotation[0, 0])

    @staticmethod
    def wrap_angle(angle):
        return math.atan2(math.sin(angle), math.cos(angle))

    def _command(self, x, y, yaw=0):
        self.data.ctrl[self._act] = np.clip([x, y, yaw], [-.6, -.6, -1.5], [.6, .6, 1.5])

    def _body_command(self, forward, left, yaw=0):
        a = self.get_robot_yaw()
        self._command(math.cos(a) * forward - math.sin(a) * left,
                      math.sin(a) * forward + math.cos(a) * left, yaw)

    def _set_wheels(self, fl, fr, rl, rr):
        """Compatibility input mixer for existing skills; it commands planar velocities."""
        self._body_command(.15 * (fl + fr + rl + rr) / 4,
                           .15 * (fl - fr - rl + rr) / 4,
                           .6 * (fl - fr + rl - rr) / 4)

    def stop(self):
        self._command(0, 0, 0)

    def forward(self, speed=1):
        self._body_command(.12 * speed, 0)

    def backward(self, speed=1):
        self.forward(-speed)

    def rotate_left(self, speed=1):
        self._command(0, 0, .6 * speed)

    def rotate_right(self, speed=1):
        self.rotate_left(-speed)

    def too_close_to_ball(self, ball, min_safe_distance=.3):
        return np.linalg.norm(np.asarray(ball)[:2] - self.get_robot_position()[:2]) < min_safe_distance

    def escape_from_ball(self, ball):
        delta = self.get_robot_position()[:2] - np.asarray(ball)[:2]
        velocity = .15 * delta / max(float(np.linalg.norm(delta)), .001)
        self._command(*velocity)

    def rotate_to_face_position(self, point, yaw_tolerance=.08, **_):
        delta = np.asarray(point)[:2] - self.get_robot_position()[:2]
        error = self.wrap_angle(math.atan2(delta[1], delta[0]) - self.get_robot_yaw())
        self._command(0, 0, 2 * error)
        if abs(error) <= yaw_tolerance:
            self.stop()
            return True
        return False

    def move_toward_position_simple(self, point, pos_tolerance=.08, **_):
        delta = np.asarray(point)[:2] - self.get_robot_position()[:2]
        distance = float(np.linalg.norm(delta))
        if distance <= min(pos_tolerance, .025):
            self.stop()
            return True
        speed = min(.45, 2 * distance)
        yaw_error = self.wrap_angle(math.atan2(delta[1], delta[0]) - self.get_robot_yaw())
        self._command(*(delta * speed / distance), 2 * yaw_error)
        return False
