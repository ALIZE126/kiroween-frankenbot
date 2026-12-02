"""Single-owner simulation loop; HTTP readers only see published snapshots."""
import time
from dataclasses import replace

import mujoco

from .agent.config import load_config_file
from .agent.factory import make_brain_factory
from .agent.vision import encode_png
from .experiments.scenarios import SCENARIOS
from .manipulation.arm_controller import ArmController
from .navigation.base_controller import BaseController
from .perception.object_tracker import ObjectTracker
from .simulation.arena_builder import build_xml


class SimulationSession:
    def __init__(self, *, scenario="plain", backend="rule", log_dir="logs", render=True,
                 config=None, vision=False, perception_mode="oracle", instruction=None,
                 targets=None, leave=None, order=None):
        self.renderer = None
        self.brain = None
        self.scene_png = None
        self._snapshot = None
        self._closed = False
        self._ticks = 0
        self.stop_reason = None
        self._render_enabled = render
        self.backend = backend
        original = SCENARIOS[scenario]
        if instruction and targets is None:
            raise ValueError("custom instructions require explicit evaluation targets (--targets)")
        expected = tuple(original.targets if targets is None else targets)
        untouched = tuple(original.untouched if leave is None else leave)
        sequence = tuple(original.order if order is None else order)
        if (not expected or any(c not in {"red", "green", "blue"} for c in expected + untouched + sequence)
                or set(expected) & set(untouched) or not set(sequence).issubset(expected)
                or len(set(sequence)) != len(sequence)):
            raise ValueError("targets/leave/order must be consistent red, green or blue colors")
        self.scenario = replace(original, instruction=instruction or original.instruction,
                                targets=expected, untouched=untouched, order=sequence)
        self.model = mujoco.MjModel.from_xml_string(build_xml(original.seed, original.n_cubes, original.n_balls,
                                                            n_blockers=original.n_blockers, rig=original.rig))
        self.data = mujoco.MjData(self.model)
        mujoco.mj_forward(self.model, self.data)
        self.base = BaseController(self.model, self.data)
        self.arm = ArmController(self.model, self.data)
        self.arm.home()
        self.arm.open_gripper()
        # Settle the robot/props before creating a task's observations.
        for _ in range(300):
            mujoco.mj_step(self.model, self.data)
        self.tracker = ObjectTracker(self.model, self.data)
        try:
            factory = make_brain_factory(brain="planner", orchestrator=backend,
                                         file_values=load_config_file(config, required=config is not None),
                                         scenario=self.scenario, decision_log_dir=str(log_dir),
                                         interactive=True, scripted_operator=False, planner_vision=vision,
                                         perception_mode=perception_mode)
            self.brain = factory(self.model, self.data, self.tracker, self.base, self.arm)
            if render:
                self.renderer = mujoco.Renderer(self.model, height=540, width=960)
            self.publish()
        except BaseException:
            self.close()
            raise

    @property
    def complete(self):
        return self.brain.is_complete or self.brain.mission_closed is not None

    def step(self):
        self.brain.step()
        mujoco.mj_step(self.model, self.data)
        self._ticks += 1
        if self._ticks % 100 == 0:
            self.publish()
            time.sleep(0)  # give asynchronous route/LLM workers a turn in accelerated verification

    def publish(self):
        snap = self.brain.get_viz_snapshot()
        snap["runtime"] = {"backend": self.backend, "robot": "planar-cartesian",
                           "rendered_scene": bool(self.renderer), "complete": bool(self.complete),
                           "status": self.stop_reason or ("complete" if self.complete else "running"),
                           "perception_mode": self.brain.perception_mode}
        if self.renderer:
            self.renderer.update_scene(self.data, camera="overview")
            self.scene_png = encode_png(self.renderer.render())
        self._snapshot = snap

    def snapshot(self):
        return self._snapshot

    def result(self):
        result = self.brain.ctx.monitor.result(self.scenario)
        result.update(scenario=self.scenario.name, backend=self.backend, robot="planar-cartesian",
                      brain_says_complete=bool(self.complete),
                      termination=self.stop_reason or ("complete" if self.complete else "running"),
                      evaluation={"targets": list(self.scenario.targets), "leave": list(self.scenario.untouched),
                                  "order": list(self.scenario.order), "source": "explicit scenario benchmark"},
                      evidence="MuJoCo body positions and bin geometry, independently of agent claims")
        return result

    def close(self):
        if self._closed:
            return
        self._closed = True
        try:
            if self.brain is not None:
                self.brain.close()
        finally:
            if self.renderer is not None:
                self.renderer.close()

    def __enter__(self):
        return self

    def __exit__(self, *_):
        self.close()
