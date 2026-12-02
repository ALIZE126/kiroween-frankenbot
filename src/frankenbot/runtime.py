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
                 targets=None, leave=None, order=None, service=None, wait_for_start=False, playback_speed=1.0):
        self.renderer = None
        self.brain = None
        self.scene_png = None
        self._snapshot = None
        self._recovery_decision = None
        self._closed = False
        self._ticks = 0
        self.stop_reason = None
        self.started = not wait_for_start
        self.playback_speed = playback_speed
        self.paused = False
        self.camera_mode = "auto"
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
                                         file_values=(load_config_file(config, required=config is not None, service=service)
                                                      if backend == "llm" or config else {}),
                                         scenario=self.scenario, decision_log_dir=str(log_dir),
                                         interactive=True, scripted_operator=False, planner_vision=vision,
                                         wait_for_instruction=wait_for_start,
                                         perception_mode=perception_mode)
            settings = factory.settings
            self.service = {"name": settings["service_name"], "provider": settings["llm_provider"],
                            "model": settings["llm_model"] if backend == "llm" else None,
                            "vision": bool(vision), "camera": settings["planner_camera"]}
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
        if self.paused or not self.started:
            return
        self.brain.step()
        mujoco.mj_step(self.model, self.data)
        self._ticks += 1
        if self._ticks % 100 == 0:
            self.publish()
            time.sleep(0)  # give asynchronous route/LLM workers a turn in accelerated verification

    def start_mission(self):
        if self.started:
            return
        self.started = True
        self.brain.say(self.scenario.instruction)
        self.publish()

    def set_paused(self, paused):
        self.paused = paused
        self.publish()

    def publish(self):
        snap = self.brain.get_viz_snapshot()
        snap["runtime"] = {"backend": self.backend, "robot": "planar-cartesian",
                           "rendered_scene": bool(self.renderer), "complete": bool(self.complete),
                           "status": self.stop_reason or ("complete" if self.complete else "paused" if self.paused else "ready" if not self.started else "running"),
                           "perception_mode": self.brain.perception_mode, "service": self.service,
                           "started": self.started, "paused": self.paused,
                           "expected_targets": list(self.scenario.targets), "instruction": self.scenario.instruction,
                           "playback_speed": self.playback_speed}
        snap["runtime"]["camera_mode"] = self.camera_mode
        decisions = self.brain.log.by_kind("decision")
        snap["model_exchange"] = ({k: decisions[-1].get(k) for k in
                                   ("request_id", "call", "llm_output", "parsed", "validation", "source", "ok", "latency_s", "frames")}
                                  if decisions else None)
        current_frames = snap.get("agent", {}).get("vision", {}).get("frames", [])
        frame_id = current_frames[0]["frame_id"] if current_frames else None
        owners = [meta for meta in self.brain.requests_meta.values()
                  if any(f.get("frame_id") == frame_id for f in meta.get("input_frames", []))] if frame_id else []
        owner = max(owners, key=lambda m: m["request_id"]) if owners else None
        snap["input_request"] = ({"request_id": owner["request_id"], "frame_id": frame_id,
                                  "call": owner["call"], "status": owner["status"]} if owner else None)
        snap["physical"] = self.result()
        accepted = self.brain.accepted_decision
        if accepted and accepted.get("push") and (snap.get("presentation") or {}).get("decision"):
            self._recovery_decision = dict(snap["presentation"]["decision"])
        snap["recovery_decision"] = self._recovery_decision
        if self.scenario.name == "fragile_recovery":
            drop = next((e for e in self.brain.fired if e["event"] == "fragile_crates_pushed_off_shelf"), None)
            replans = [m for m in self.brain.requests_meta.values() if m["call"] == "escalation"]
            pushes = [d for d in self.brain.log.by_kind("dispatch_check")
                      if str(d.get("call", "")).startswith("push_object(") and d["result"] == "passed"]
            snap["challenge"] = {"drop_observed": drop is not None, "replan_requested": bool(replans),
                                 "push_dispatched": bool(pushes), "goal_verified": snap["physical"]["goal_met"]}
        if self.renderer:
            from .simulation.cinematography import camera_for
            from .simulation.cinematography import annotate_scene
            # Presentation tracking is separate from the robot's camera/perception.
            focus = None
            if self.scenario.rig != "fragile_shelf":
                run = self.brain.running
                if run and run.args.get("object_id"):
                    target = run.args["object_id"]
                    focus = self.brain.world.position(target)
                if focus is None:
                    focus = self.base.get_robot_position()
            run = self.brain.running
            close = bool(run and run.skill in ("pick_object", "place_in_bin")) or (self.complete and self.scenario.name == "fragile_recovery")
            mode = "grip" if self.camera_mode == "auto" and close else self.camera_mode
            self.renderer.update_scene(self.data, camera=camera_for(self.model, self.data, mode=mode, focus=focus))
            if self.brain.ws is not None:
                annotations = []
                for tid, track in self.brain.ws.tracks.items():
                    handle = self.brain.ws.handle(tid)
                    if handle and (track.color == "green" or handle.startswith("cube_blocker_")):
                        if track.color == "green" and self.brain.ctx.monitor.where(handle) != "floor":
                            continue  # leave a held/deposited ball unobscured in the close view
                        label = "GREEN / " + tid if track.color == "green" else tid
                        color = (.2, 1, .5, 1) if track.color == "green" else (1, .85, .45, 1)
                        annotations.append((label, self.data.body(handle).xpos, color))
                annotate_scene(self.renderer.scene, annotations)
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
            try:
                if self.renderer is not None:
                    self.renderer.close()
            finally:
                from .experiments.scenarios import release_rig
                release_rig(self.model)

    def __enter__(self):
        return self

    def __exit__(self, *_):
        self.close()
