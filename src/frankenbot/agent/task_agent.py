"""TaskAgent: the executive that joins the High-Level Agent to the Skill-Level Agent.

  instruction -> [LLM plan] -> subtask queue -> [skill agent runs one subtask]
                      ^                               |
                      |   escalation / completion     v
                      +---- [LLM decision] <---- SkillReport / world change

State machine (the simulation never waits on the network):

  IDLE        no instruction yet
  PLANNING    waiting for the LLM's plan            (robot stopped)
  EXECUTING   running the next ready subtask
  RECOVERING  waiting for the LLM's decision about a problem
  WAITING     waiting for the operator (ask_operator)
  COMPLETE

Same brain interface as the other agents: step(), is_complete, state_name,
finished_balls, get_viz_snapshot(), close().
"""

from __future__ import annotations

import math
import os
import queue
import time
from collections import deque
from enum import Enum
from typing import Deque, Dict, List, Optional

from frankenbot.agent import task_plan as tp
from frankenbot.agent.decision_log import DecisionLog
from frankenbot.agent.perception import SimulatedPerception
from frankenbot.agent.skill_agent import SkillAgent
from frankenbot.agent.skill_interface import SymbolicFacts, SkillCall, SkillReport
from frankenbot.agent.skills import SkillContext
from frankenbot.agent.task_planner import PlannerResult
from frankenbot.agent.task_spec import TaskSpec
from frankenbot.agent import task_spec as tsp
from frankenbot.agent.world_model import ObjStatus, WorldModel
from frankenbot.navigation.grid_planner import GridPlanner

DEFAULT_INSTRUCTION = "Sort every ball into the bin of its colour."


class Mode(Enum):
    IDLE = "IDLE"
    PLANNING = "PLANNING"
    EXECUTING = "EXECUTING"
    RECOVERING = "RECOVERING"
    WAITING = "WAITING"
    COMPLETE = "COMPLETE"


class TaskAgent:
    MONITOR_PERIOD_S = 1.0
    MOVED_ESCALATE_M = 0.45       # a pending step's ball moved this far since it was planned
    MAX_ESCALATIONS_PER_STEP = 4  # then the executive stops asking and asks the operator
    MAX_REPLANS = 12              # hard cap on LLM calls per mission (runaway guard)

    def __init__(self, model, data, tracker, base, arm, *, planner, instruction: Optional[str] = None,
                 log: Optional[DecisionLog] = None, seed: int = 0, noise_sigma: float = 0.0,
                 inbox: Optional["queue.Queue"] = None, wait_for_instruction: bool = False,
                 interactive: bool = False, camera=None, perception_mode: str = "oracle", prelude=None,
                 search_budget: int = 4):
        from frankenbot.agent.local_perception import (MODES, LocalObstacles, LocalSensors, LocalWorldModel, OracleObstacles,
                                            PerceptionError)
        if perception_mode not in MODES:
            raise ValueError(f"perception_mode must be one of {MODES}, got {perception_mode!r}")
        self.model, self.data, self.base, self.arm = model, data, base, arm
        self.planner_gp = GridPlanner()
        self.perception_mode = perception_mode
        oracle_world = WorldModel(model, data, tracker, base)
        self.ws = None
        self.sensors = None
        if perception_mode == "ideal-local":
            from frankenbot.agent.world_state import WorldState
            self.ws = WorldState()
            self.sensors = LocalSensors(model, data, base, self.ws)     # raises PerceptionError: no silent oracle
            self.world = LocalWorldModel(model, data, base, self.ws, self.sensors, oracle_world)
            obstacles = LocalObstacles(model, data, self.ws, self.sensors)
        else:
            self.world = oracle_world                                   # robot-side state, never shown to the LLM
            obstacles = OracleObstacles(model, data)
        self.ctx = SkillContext(model, data, base, arm, self.planner_gp, self.world, obstacles, self.sensors)
        self.perception = SimulatedPerception(model, data, self.world, base, seed=seed, noise_sigma=noise_sigma,
                                              obstacles=obstacles, mode=perception_mode)
        self.skills = SkillAgent(self.ctx, self.perception.regions())
        self.planner = planner
        self.log = log or DecisionLog(directory=None)
        self.inbox = inbox if inbox is not None else queue.Queue()

        self.instruction = instruction
        self.plan = tp.TaskPlan()
        self.archive: List[tp.Subtask] = []             # steps of earlier instructions
        self.interactive = interactive                  # after a mission: wait for the next instruction
        self.mode = Mode.IDLE
        self.running: Optional[tp.Subtask] = None
        self.feedback: Deque[dict] = deque(maxlen=4)
        self.reports: Deque[SkillReport] = deque(maxlen=40)
        self.events: Deque[dict] = deque(maxlen=60)
        self.question: Optional[str] = None
        self.reply = ""
        self.stats = {"planner_calls": 0, "llm_calls": 0, "llm_wait_s": 0.0, "fallbacks": 0, "escalations": 0,
                      "local_recoveries": 0, "replans": 0, "rejected_answers": 0, "operator_msgs": 0,
                      "images_sent": 0, "vision_errors": 0, "stale_dropped": 0, "guard_blocks": 0,
                      "api_s": 0.0}

        self._req: Optional[dict] = None               # the one planner request in flight
        self._pending_instruction: Optional[str] = None
        self._escal_count: Dict[str, int] = {}
        self._last_monitor = -1.0
        self._planned_pos: Dict[str, List[float]] = {}  # object id -> position when last planned
        self._queued_event: Optional[dict] = None
        self._flagged: set = set()                      # objects already reported unreachable
        self._known_blocked: set = set()                # unreachable at planning time (the plan accounts for them)
        self._last_decision_seq = 0
        # ---- versions, task spec, verification, vision (this iteration)
        self.task_version = 0                    # +1 per instruction; an answer for an older one is dropped
        self._state_version = 0                  # +1 per observation snapshot
        self.spec: Optional[TaskSpec] = None
        self.bindings: Dict[str, dict] = {}      # crate/ball -> latest VLM visual binding
        self.ops: List[dict] = []                # every skill call that operated an object, at dispatch
        self.verified_in_bin: Dict[str, float] = {}
        self.placed_ok: List[str] = []
        self.verification: Optional[dict] = None
        self._verify_escalated = False
        self.model_reply = ""                    # the model's own words, debug only
        self.evidence: Deque[dict] = deque(maxlen=40)   # new evidence -> layer -> handling -> result
        self.camera = camera                     # VLMCamera or None (vision off)
        self.vision = {"mode": "on" if camera is not None else "off", "status": "idle" if camera is not None else "off",
                       "last": None, "error": None}
        self._last_frames: List = []             # FrameSnapshots of the last request that carried images
        self.frames_dir = (self.log.path[:-6] + "_frames") if (camera is not None and self.log.path) else None
        self._obj_cache: List[dict] = []
        self._obj_cache_t = -1.0
        self._trail: List[tuple] = []
        self._last_trail = -1.0
        self._decision_seq = 0
        # ---- ideal-local search / composite bookkeeping
        self.search_budget = int(search_budget)
        self.scans: List[dict] = []                 # every scan dispatched: where, when, result
        self._ws_flagged: set = set()               # (event type, track) already escalated
        self._sense_failures = 0
        self._last_mode = None
        self._last_request_reason = ""
        self._prelude_instruction = None
        self.pause_now: Optional[dict] = None     # current pause interval (see _track_pause)
        # ---- presentation / provenance (agent/presentation.py reads these; nothing decides on them)
        self.requests_meta: Dict[int, dict] = {}   # request id -> lifecycle (pending/answered/failed/stale...)
        self.accepted_decision: Optional[dict] = None   # latest planner answer that was validated and applied
        self.last_unaccepted: Optional[dict] = None     # latest answer that was not applied, and why
        self.last_guard: Optional[dict] = None          # latest dispatch check (passed / blocked)
        self.snapshot_errors = 0
        self.accepted_visual: Optional[dict] = None   # latest accepted answer that carried a visual judgement
        self.mission_closed: Optional[dict] = None   # set when a mission ends (verified or not), per task version
        from frankenbot.agent.presentation import PresentationAdapter
        run_id = (os.path.basename(self.log.path)[:-6] if getattr(self.log, "path", None)
                  else time.strftime("run-%Y%m%d-%H%M%S"))
        self.presenter = PresentationAdapter(run_id)
        self.presentation_info: Dict = {}            # goal/constraint wording, scenario, scripted operator flag
        self._last_presentation: Optional[dict] = None
        self._pause_key = None
        self._composite_attempts: Dict[str, int] = {}
        if camera is not None and self.ws is not None:
            camera.observer = self._camera_observer
            camera.focus_handle = self.ws.handle
        self.log.add("perception", mode=perception_mode, assumptions=self.perception_assumptions())

        self.arm.home()
        self.arm.open_gripper()
        self.arm.close_all_bin_doors()
        print(f"[task-agent] planner={planner.name} perception={perception_mode} instruction={instruction!r}")
        if self.sensors is not None:
            self._sense("start")
        if prelude:
            # scenario-defined observation tour before the task (C2): ordinary skill calls, real observations
            self.plan = tp.TaskPlan(steps=[tp.Subtask(id=f"pre{i + 1}", skill=c["skill"], args=dict(c["args"]),
                                                      depends_on=[f"pre{i}"] if i else [], why="scenario prelude")
                                           for i, c in enumerate(prelude)])
            self._prelude_instruction = instruction or DEFAULT_INSTRUCTION
            self.mode = Mode.EXECUTING
            self._event("info", f"prelude: {[st.describe() for st in self.plan.steps]}, then the instruction")
        elif instruction:
            self._begin_planning(instruction)
        elif not wait_for_instruction:
            self._begin_planning(DEFAULT_INSTRUCTION)
        else:
            self._event("info", "waiting for an instruction (type one in the dashboard)")

    # ======================================================== brain interface
    @property
    def is_complete(self) -> bool:
        return self.mode == Mode.COMPLETE

    @property
    def state_name(self) -> str:
        if self.mode == Mode.EXECUTING and self.running is not None:
            return f"{self.running.skill.upper()} {self.running.describe().split('(')[1].rstrip(')')} [{self.running.id}]"
        return self.mode.value

    @property
    def finished_balls(self):
        return {o.name for o in self.world.objects.values() if self.world.locate(o.name).startswith("bin_")}

    def close(self):
        if hasattr(self.planner, "close"):
            self.planner.close()
        self.skills.cancel()
        if self.camera is not None:
            self.camera.close()

    # ======================================================== events / log helpers
    def _event(self, kind: str, text: str):
        self.events.append({"t": round(float(self.data.time), 1), "kind": kind, "text": text})
        print(f"[task-agent] t={self.data.time:6.1f}s {kind}: {text}")

    def _observe(self) -> dict:
        self._state_version += 1
        return self.perception.observe([r.summary() for r in self.feedback])

    # ======================================================== ideal-local perception
    def perception_assumptions(self) -> dict:
        if self.perception_mode == "oracle":
            return {"mode": "oracle", "external_objects": "all, live from the simulator (diagnostic upper bound)"}
        from frankenbot.agent import local_perception as lp
        return {"mode": "ideal-local",
                "camera": f"{lp.SENSOR_CAMERA} {lp.SENSOR_W}x{lp.SENSOR_H} every {lp.SENSE_PERIOD_S}s "
                          f"(segmentation visibility, >= {lp.BALL_MIN_PX} px balls / {lp.CRATE_MIN_PX} px crates, "
                          f"<= {lp.MAX_RANGE_M} m); ideal pose of visible objects",
                "near_field": f"tracked objects within {lp.NEAR_FIELD_M} m of the chassis",
                "grasp_sensor": "own weld / finger contact state", "bin_sensor": "tracked balls inside the robot's bins",
                "identity_source": "sim_assisted", "robot_state": "ideal self pose, joints, camera calibration",
                "static_map": "walls, racks, benches, cabinets, region anchors known",
                "unknown_space": lp.LocalObstacles.UNKNOWN_SPACE_POLICY,
                "not": "not RGB-D detection or localisation"}

    def _camera_observer(self, geom_ids, f_px, frame_id):
        """The VLM camera frame is also an observation: same pixels, same moment."""
        obs = self.sensors.sense("vlm_frame", frame_id=frame_id, geom_ids=geom_ids, f_px=f_px)
        return {d.handle: self.ws.track_of(d.handle) for d in obs.detections}

    def _sense(self, reason: str):
        from frankenbot.agent.local_perception import PerceptionError
        try:
            self.sensors.sense(reason)
            self._sense_failures = 0
        except PerceptionError as e:
            self._sense_failures += 1
            self._event("fail", f"local perception: {e}")
            if self._sense_failures >= 3 and self.mode not in (Mode.WAITING, Mode.COMPLETE):
                # never fall back to the oracle: stop and say so
                self._ask_operator(f"Local perception is not working ({e}). I stopped.")

    def _ws_events(self):
        """WorldState events -> log, and -> the planner when they matter to the task (merged per track)."""
        if self.ws is None:
            return
        for ev in self.ws.drain():
            self.log.add("observation", **ev)
            self._event("info", f"observation: {ev['type']} {ev['track_id']}"
                        + (f" ({ev.get('color')} {ev.get('category')})" if ev["type"] == "first_observed" else "")
                        + (f" at {ev.get('xy')}" if ev.get("xy") else ""))
            if self.mode not in (Mode.EXECUTING, Mode.RECOVERING) or self.spec is None or self._prelude_instruction:
                continue
            tid = ev["track_id"]
            tr = self.ws.tracks.get(tid)
            running_obj = self.running.args.get("object_id") if self.running is not None else None
            if ev["type"] == "first_observed" and tr is not None and tr.category == "ball":
                for g in self.spec.unbound():
                    if g["color"] == tr.color and (tid, g["goal_id"]) not in self._ws_flagged:
                        self._ws_flagged.add((tid, g["goal_id"]))
                        self._escalate({"type": "target_observed", "goal_id": g["goal_id"], "object_id": tid,
                                        "detail": f"a {tr.color} ball was observed (frame {ev.get('frame')}); "
                                                  f"bind it to {g['goal_id']} if it is the goal"})
                        break
            elif ev["type"] == "not_confirmed" and tid != running_obj:
                uses = [st.id for st in self.plan.steps if st.status in (tp.PENDING, tp.RUNNING)
                        and st.args.get("object_id") == tid]
                key = ("not_confirmed", tid, tr.version if tr else 0)
                if uses and key not in self._ws_flagged:
                    self._ws_flagged.add(key)
                    self._escalate({"type": "target_not_confirmed", "object_id": tid, "last_xy": ev.get("xy"),
                                    "detail": ev.get("why"), "pending_steps_using_it": uses})
            elif ev["type"] == "relocated":
                goal_tracks = set(self.spec.goals) | {g.get("bound") for g in self.spec.semantic}
                uses = [st.id for st in self.plan.steps if st.status == tp.PENDING and st.args.get("object_id") == tid]
                key = ("relocated", tid, tr.version if tr else 0)
                if tid in goal_tracks and not uses and key not in self._ws_flagged:
                    self._ws_flagged.add(key)
                    stopped = self._stop_search_step(f"goal {tid} observed again at {ev.get('xy')}")
                    self._escalate({"type": "target_relocated", "object_id": tid, "xy": ev.get("xy"),
                                    "detail": "the goal object was observed again at a new position",
                                    **({"stopped_search_step": stopped} if stopped else {})})

    def _abandon_if_overdue(self) -> Optional[PlannerResult]:
        """The HTTP client's timeout is per socket operation, so a stalled connection can outlast it (one request
        hung 2067 s with timeout=180 s). After the longest legitimate wait (all repair attempts at full timeout,
        plus margin, wall clock) the request is given up and handled like any planner failure; a late answer
        for it is never read."""
        client = getattr(self.planner, "client", None)
        t_out = getattr(client, "timeout_s", None)
        if not t_out:
            return None
        limit = float(t_out) * (getattr(self.planner, "MAX_REPAIRS", 2) + 1) + 30.0
        waited = time.time() - self._req["t0"]
        if waited < limit:
            return None
        self.log.add("request_abandoned", request_id=self._req["id"], call=self._req["kind"], waited_wall_s=round(waited, 1),
                     limit_s=round(limit, 1), t_sim=round(float(self.data.time), 2), mono=round(time.monotonic(), 3))
        self._event("fail", f"planner request #{self._req['id']} gave no answer in {waited:.0f} s (wall); abandoned")
        return PlannerResult(kind=self._req["kind"], ok=False, request_id=self._req["id"], source="fallback",
                             error=f"no answer within {limit:.0f} s (wall clock); request abandoned")

    def _stop_search_step(self, why: str) -> Optional[str]:
        """The goal was found again while a search step (navigate_to_region / scan, not part of a composite) was
        running: the search has done its job, so stop it here instead of driving on to the observation point
        while the planner decides. Returns the stopped step id."""
        st = self.running
        if st is None or st.parent or st.skill not in ("navigate_to_region", "scan"):
            return None
        self.skills.cancel()
        self.base.stop()
        st.status, st.note = tp.CANCELLED, f"search stopped: {why}"
        self.running = None
        self._cancel_blocked()
        self._event("info", f"stopped {st.id} {st.describe()}: {why}")
        self.log.add("search_stopped", step=st.id, call=st.describe(), why=why, t_sim=round(float(self.data.time), 2),
                     mono=round(time.monotonic(), 3))
        return st.id

    # ---- why the robot is not moving (logged as start/end intervals; Mode semantics unchanged)
    def _pause_now(self) -> Optional[dict]:
        if self.mode == Mode.COMPLETE:
            return None
        busy = self.running is not None and self.skills.busy
        if self.mode == Mode.WAITING:
            return {"reason": "waiting_for_operator", "question": (self.question or "")[:160]}
        if self._req is not None and not busy:
            return {"reason": "waiting_for_planner", "request_id": self._req["id"], "call": self._req["kind"],
                    "request_reason": self._last_request_reason, "since_t": round(self._req["sim_t0"], 2)}
        if not busy:
            return None
        prim = self.skills.current
        p = getattr(prim, "pause", None)
        if not p:
            return None
        p = dict(p)
        rec = (self.skills.report.local_recoveries[-1] if self.skills.report and self.skills.report.local_recoveries
               else None)
        if p["reason"] == "route_planning" and rec is not None:
            p = {"reason": "local_rediagnosis", "after": rec.get("reason"), "action": rec.get("action")}
        p["layer"] = "skill"
        return p

    def _track_pause(self, now: float):
        p = self._pause_now()
        key = None if p is None else (p["reason"], tuple(p.get("objects") or ()), p.get("request_id"))
        if key == self._pause_key:
            if p is not None:
                self.pause_now = {**self.pause_now, **p}
            return
        wall, mono = round(time.time(), 3), round(time.monotonic(), 3)
        if self._pause_key is not None and self.pause_now is not None:
            st = self.pause_now
            self.log.add("pause", phase="end", reason=st["reason"], t_sim=round(now, 2), wall=wall, mono=mono,
                         started_t_sim=st["t_start"], duration_s=round(now - st["t_start"], 2), step=st.get("step"),
                         objects=st.get("objects"), request_id=st.get("request_id"))
        self._pause_key = key
        if p is None:
            self.pause_now = None
            return
        ev = p.get("evidence") or []
        self.pause_now = {**p, "t_start": round(now, 2), "step": None if self.running is None else self.running.id,
                          "skill": None if self.running is None else self.running.describe()}
        self.log.add("pause", phase="start", t_sim=round(now, 2), wall=wall, mono=mono,
                     skill=self.pause_now["skill"], step=self.pause_now["step"], mode=self.mode.value,
                     reason=p["reason"], objects=p.get("objects"), request_id=p.get("request_id"),
                     call=p.get("call"), path_hit=p.get("path_hit"), detail={k: v for k, v in p.items()
                                                                            if k in ("after", "action", "question",
                                                                                     "request_reason")},
                     observations=[{k: e.get(k) for k in ("track_id", "motion", "support", "z", "last_frame",
                                                           "last_seen_t", "visible", "source", "route_distance_m")}
                                   for e in ev],
                     world_version=None if self.ws is None else self.ws.version)

    def _effective_bindings(self) -> Dict[str, dict]:
        """Bindings as the checks may use them. ideal-local: a judgement made on a frame taken before the crate
        last moved (its track's position version changed since) is stale: it was made on a different view of a
        different physical state (e.g. a crate seen small, up on a shelf), so for push checks it counts as
        'unknown' until the model looks again. The original record is kept (and shown) with its frame."""
        out = {}
        for oid, b in self.bindings.items():
            tr = self.ws.tracks.get(oid) if self.ws is not None else None
            if tr is not None and "track_version" in b and tr.version != b["track_version"]:
                out[oid] = {**b, "marker": "unknown", "stale": True, "stale_marker": b["marker"]}
            else:
                out[oid] = dict(b)
        return out

    def search_status(self) -> dict:
        regions = self.perception.regions()
        return {"observation_points": sorted(regions), "scans_used": len(self.scans), "scan_budget": self.search_budget,
                "scans": [{"at": sc["at"], "region": sc.get("region"), "result": sc.get("result"),
                           "found": sc.get("found", [])} for sc in self.scans[-6:]]}

    def _evidence(self, evidence: str, layer: str, handling: str, result: str = "", steps=()):
        rec = {"t": round(float(self.data.time), 1), "evidence": evidence, "layer": layer,
               "handling": handling, "result": result, "steps": list(steps)}
        self.evidence.append(rec)
        self.log.add("evidence", **rec)
        return rec

    # ---- push candidates for the request
    def _push_context(self, obs: dict, event: Optional[dict]):
        """(PushWorld, target ball, candidates) for crates that block a ball the task still needs."""
        from frankenbot.agent import push_candidates as pc
        goals = list(self.spec.goals) if self.spec is not None else [o["id"] for o in obs["objects"]]
        floor = {o["id"]: o for o in obs["objects"] if o.get("location") == "floor"}
        target = None
        ev_obj = (event or {}).get("object_id") or ((event or {}).get("report") or {}).get("observed_outcome", {}).get("object")
        if ev_obj in floor and not floor[ev_obj].get("reachable"):
            target = ev_obj
        blocked = [b for b in goals if b in floor and not floor[b].get("reachable")]
        if target is None and blocked:
            target = blocked[0]
        crates = []
        for b in ([target] if target else []) + blocked:
            for c in floor.get(b, {}).get("blocked_by") or []:
                if c not in crates:
                    crates.append(c)
        if not crates:
            return None, None, []
        stacked = [o["id"] for o in obs["obstacles"] if o.get("stacked")]
        unpushable = {o["id"]: o.get("not_pushable_because") or "not pushable" for o in obs["obstacles"]
                      if o.get("pushable") is False}
        # the obstacle positions of THIS observation (same snapshot as the JSON and the images)
        world = pc.PushWorld(dict(self.perception.last_obstacles), self.perception._static["ids"], stacked,
                             {k: tuple(v["xy"]) for k, v in floor.items()}, obs["robot"]["xy"],
                             goal_balls=[g for g in goals if g in floor], unpushable=unpushable)
        return world, target, pc.generate(world, crates[:4], target)

    def _capture(self, kind: str, focus=(), state_version: Optional[int] = None):
        """Frames for a request. A requested visual decision requires a real camera frame."""
        if self.camera is None or kind not in ("plan", "escalation"):
            return [], None
        from frankenbot.agent.planner_vision import VisionError
        try:
            snaps = self.camera.capture(self._state_version if state_version is None else state_version,
                                        self.task_version, focus=focus)
        except VisionError as e:
            self.stats["vision_errors"] += 1
            self.vision.update(status="unavailable", error=str(e))
            self._event("fail", f"camera unavailable for {kind}: {e}")
            return [], str(e)
        if self.frames_dir:
            import os
            os.makedirs(self.frames_dir, exist_ok=True)
            for snap in snaps:
                with open(os.path.join(self.frames_dir, f"{snap.frame_id}.png"), "wb") as f:
                    f.write(snap.png)
        return snaps, None

    def _facts_from(self, obs: dict) -> SymbolicFacts:
        objs = {o["id"]: o for o in obs["objects"]}
        crates = {o["id"]: o for o in obs["obstacles"]}      # everything listed there can be pushed
        return SymbolicFacts(obs["robot"]["holding"], obs["robot"]["docked_at"], objs, obs["map"]["regions"], crates)

    def _input_summary(self, obs: dict, extra: dict) -> dict:
        floor = [o["id"] for o in obs["objects"] if o["location"] == "floor"]
        return {"t": obs["t"], "robot_xy": obs["robot"]["xy"], "holding": obs["robot"]["holding"],
                "objects_on_floor": floor, "unreachable": [o["id"] for o in obs["objects"]
                                                          if o["location"] == "floor" and not o.get("reachable")],
                "dynamic_obstacles": len(obs["obstacles"]), "plan": [f"{s.id}:{s.status}" for s in self.plan.steps],
                **extra}

    # ======================================================== LLM requests
    def _request(self, kind: str, event: Optional[dict] = None, urgent: bool = True):
        if self._req is not None:
            # one request at a time: remember the newest event for when it returns
            self._queued_event = {"kind": kind, "event": event, "urgent": urgent}
            return
        if self.stats["planner_calls"] >= self.MAX_REPLANS * 2:
            self._ask_operator("I have asked the planner many times; please check what is going on.")
            return
        rep = (event or {}).get("report") or {}
        focus = list((event or {}).get("blocked_by") or (rep.get("observed_outcome") or {}).get("blocked_by") or [])
        # One frozen snapshot per request, all on this (simulation) thread and at this sim step: first the
        # camera frame (in ideal-local it is also an observation and may create tracks), then the JSON
        # observation, facts, known ids and push candidates from the state that includes that frame.
        frames, vision_error = self._capture(kind, focus, state_version=self._state_version + 1)
        if self.camera is not None and kind in ("plan", "escalation") and not frames:
            self._ask_operator(f"VLM camera unavailable: {vision_error or 'no frame captured'}. Restore the camera and reset the run.")
            return
        obs = self._observe()
        state_version = self._state_version
        payload = {"instruction": self.instruction, "observation": obs, "plan": self.plan.brief(),
                   "plan_reply": self.model_reply}
        if self.spec is not None and kind != "plan":
            payload["task_spec"] = self.spec.as_dict()
        if self.bindings:
            payload["visual_bindings_so_far"] = {k: {"warning_marker": v["marker"], "frame_id": v["frame_id"],
                                                     **({"taken_before_it_moved": True} if v.get("stale") else {})}
                                                 for k, v in self._effective_bindings().items()}
        if event is not None:
            payload["event"] = event
        if self.perception_mode != "oracle":
            payload["search"] = self.search_status()
        if self.camera is not None:
            payload["image_frames"] = ([{"frame_id": f.frame_id, "camera": f.camera, "sim_t": round(f.sim_time, 1),
                                         "labelled_objects": list(f.labels)} for f in frames]
                                       if frames else {"images": "none", "reason": vision_error or f"no image for '{kind}' calls"})
        world, target, cands = (None, None, [])
        if kind in ("plan", "escalation"):
            world, target, cands = self._push_context(obs, event)
            if cands:
                from frankenbot.agent import push_candidates as pc
                payload["push_candidates"] = {"for_ball": target, **pc.for_prompt(cands)}
        facts = self._facts_from(obs)
        if self.running is not None:
            # new steps start after the running one has finished: check them against that state
            facts.apply(self.running.skill, self.running.args)
        known = [o["id"] for o in obs["objects"]]
        import copy
        extras = {"spec": self.spec, "obs": obs, "bindings": self._effective_bindings(), "push_world": world,
                  "push_target": target, "existing_steps": copy.deepcopy(self.plan.steps),
                  "task_version": self.task_version, "vision_error": vision_error,
                  "frame_labels": {f.frame_id: list(f.labels) for f in frames}}
        rid = self.planner.submit(kind, payload, facts, known,
                                  [] if kind == "plan" else [s.id for s in self.plan.steps],
                                  frames=frames, extras=extras)
        self.stats["planner_calls"] += 1
        if self.planner.name == "llm":
            self.stats["llm_calls"] += 1
        self.stats["images_sent"] += len(frames)
        if frames:
            self._last_frames = frames
            self.vision.update(status="sent", last=frames[0].meta(), error=None)
        self.requests_meta[rid] = {"request_id": rid, "call": kind, "event_type": (event or {}).get("type"),
                                   "failure_reason": ((event or {}).get("report") or {}).get("failure_reason"),
                                   "status": "pending", "t_sim_start": round(float(self.data.time), 2),
                                   "wall_start": round(time.time(), 3), "mono_start": round(time.monotonic(), 3),
                                   "task_version": self.task_version, "state_version": state_version,
                                   "input_frames": [f.meta() for f in frames]}
        if len(self.requests_meta) > 40:
            self.requests_meta.pop(min(self.requests_meta))
        self._req = {"id": rid, "kind": kind, "event": event, "t0": time.time(), "sim_t0": float(self.data.time),
                     "obs": obs, "urgent": urgent, "summary": self._input_summary(obs, {"event": event}),
                     "task_version": self.task_version, "state_version": state_version,
                     "frames": [f.meta() for f in frames], "vision_error": vision_error,
                     "candidates": cands, "push_target": target}
        self.mode = Mode.PLANNING if kind == "plan" else Mode.RECOVERING
        self._last_request_reason = kind + (f":{event.get('type')}" if event else "")
        self.log.add("request", request_id=rid, call=kind, reason=self._last_request_reason,
                     t_sim=round(float(self.data.time), 2), mono=round(time.monotonic(), 3),
                     task_version=self.task_version, state_version=state_version,
                     world_version=None if self.ws is None else self.ws.version,
                     frames=[f.frame_id for f in frames])
        self._event("llm" if self.planner.name == "llm" else "planner",
                    f"asked the planner ({kind})" + (f": {event.get('type')}" if event else ""))

    def _begin_planning(self, instruction: str):
        self.instruction = instruction
        self.reply = ""
        self.model_reply = ""
        self.task_version += 1
        self.spec = None
        self.verification = None
        self._verify_escalated = False
        self._request("plan")

    # ======================================================== main loop
    def step(self):
        now = float(self.data.time)
        self._record_trail(now)
        self._drain_inbox()
        if self.sensors is not None and self.mode != Mode.COMPLETE and self.sensors.due(now):
            self._sense("periodic")
        self._ws_events()
        if self.mode != self._last_mode:
            self.log.add("mode", t_sim=round(now, 2), mono=round(time.monotonic(), 3),
                         from_mode=None if self._last_mode is None else self._last_mode.value, to_mode=self.mode.value,
                         reason=self._last_request_reason if self.mode in (Mode.PLANNING, Mode.RECOVERING)
                         else ("operator question" if self.mode == Mode.WAITING else ""))
            self._last_mode = self.mode

        if self.mode == Mode.COMPLETE:
            self.base.stop()
            return

        # ---- an LLM answer arrived?
        if self._req is not None:
            res = self.planner.poll(self._req["id"])
            if res is None:
                res = self._abandon_if_overdue()
            if res is not None:
                req, self._req = self._req, None
                self._on_result(req, res)

        if self.mode in (Mode.IDLE, Mode.PLANNING, Mode.WAITING, Mode.COMPLETE):
            self.base.stop()
            self._track_pause(now)
            return
        if self.mode == Mode.RECOVERING and (self.running is None or not self.skills.busy):
            self.base.stop()
            self._track_pause(now)
            return

        # ---- run the current subtask
        if self.running is not None:
            rep = self.skills.tick()
            if rep is not None:
                self._on_report(rep)
            if self._req is None:
                self._monitor(now)
            self._track_pause(now)
            return

        # ---- pick the next one
        if self.mode == Mode.EXECUTING:
            self._start_next()
            if self.running is None and self._req is None:
                self._monitor(now)

    # ======================================================== results
    def _req_done(self, req, status, **kw):
        m = self.requests_meta.get(req["id"])
        if m is not None:
            m.update(status=status, t_sim_end=round(float(self.data.time), 2), wall_end=round(time.time(), 3),
                     mono_end=round(time.monotonic(), 3), wall_elapsed_s=round(time.time() - req["t0"], 2), **kw)
        return m

    def _on_result(self, req: dict, res: PlannerResult):
        waited = float(self.data.time) - req["sim_t0"]
        self.stats["llm_wait_s"] += waited
        self.stats["api_s"] += res.latency_s
        if req.get("task_version") != self.task_version:
            # the answer is for an instruction that has since been replaced
            self.stats["stale_dropped"] += 1
            self.log.add("stale", call=req["kind"], request_task_version=req.get("task_version"),
                         task_version=self.task_version, t_sim=round(float(self.data.time), 2))
            self._event("info", f"dropped a late planner answer ({req['kind']}) for an earlier instruction")
            self._req_done(req, "stale_dropped", api_s=res.latency_s)
            self.last_unaccepted = {"request_id": req["id"], "call": req["kind"], "why": "stale_response",
                                    "t_sim": round(float(self.data.time), 2)}
            self._flush_queued()
            return
        if res.attempts > 1:
            self.stats["rejected_answers"] += res.attempts - 1
        if res.source == "fallback" or not res.ok:
            self.stats["fallbacks"] += 1
        self._decision_seq += 1
        rec = self.log.add(
            "decision", decision_seq=self._decision_seq, request_id=req["id"], call=req["kind"],
            t_sim=round(float(self.data.time), 2),
            event=req["event"], input=req["summary"], source=res.source, ok=res.ok,
            llm_output=res.raw, parsed={"decision": res.decision, "reply": res.reply, "reason": res.reason,
                                        "question": res.question, "step_id": res.step_id,
                                        "steps": [s.as_dict() for s in res.steps]},
            validation={"attempts": res.attempts, "repairs": res.repairs, "error": res.error},
            latency_s=res.latency_s, sim_wait_s=round(waited, 2), prompt_chars=res.prompt_chars,
            task_version=req.get("task_version"), state_version=req.get("state_version"),
            t_sim_request=round(req["sim_t0"], 2), wall_request=round(req["t0"], 2),
            frames=req.get("frames"), vision=res.vision, visual_observation=res.visual,
            task_spec=None if res.spec is None else res.spec.as_dict(), first_answer=res.first_answer,
            push_checks=res.push_checks,
            push_candidates=[{k: c[k] for k in ("candidate_id", "category", "excluded") if k in c}
                             | {"downsides": c.get("downsides", [])} for c in req.get("candidates") or []],
            push_target=req.get("push_target"))
        self._last_decision_seq = rec["seq"]
        if res.vision.get("images_sent"):
            ok = res.vision.get("accepted")
            self.vision.update(status="accepted" if ok else "rejected" if ok is False else "sent",
                               error=res.vision.get("error"))
            if ok is False:
                self.stats["vision_errors"] += 1
        if res.visual:
            from frankenbot.agent import task_spec as _ts
            labels = {f["frame_id"]: f.get("labelled_objects", []) for f in (req.get("frames") or [])}
            before = dict(self.bindings)
            self.bindings = _ts.merge_bindings(self.bindings, res.visual, labels, t=round(float(self.data.time), 1))
            if self.ws is not None:
                # remember which observed state of the crate the judgement was made on
                frame_t = {f["frame_id"]: f["sim_time"] for f in (req.get("frames") or [])}
                for oid, b in self.bindings.items():
                    tr = self.ws.tracks.get(oid)
                    if tr is not None and b is not before.get(oid):
                        b["track_version"] = tr.version
                        b["frame_t"] = frame_t.get(b["frame_id"], frame_t.get(str(b["frame_id"])[:-1]))
            self.vision["observation"] = res.visual

        if self.mode == Mode.WAITING and self.question:
            self._event("info", f"ignored a late planner answer ({req['kind']}): waiting for the operator")
            self._req_done(req, "ignored_waiting_for_operator", api_s=res.latency_s)
            self.last_unaccepted = {"request_id": req["id"], "call": req["kind"], "why": "waiting_for_operator",
                                    "t_sim": round(float(self.data.time), 2)}
            return
        if not res.ok:
            self._req_done(req, "failed", api_s=res.latency_s, error=(res.error or "")[:200])
            self.last_unaccepted = {"request_id": req["id"], "call": req["kind"], "why": "failed",
                                    "error": (res.error or "")[:200], "t_sim": round(float(self.data.time), 2)}
        else:
            self._req_done(req, "answered", api_s=res.latency_s, attempts=res.attempts)
            self._remember_accepted(req, res, rec)
        if not res.ok and req["kind"] == "completion":
            # the planner did not answer the final check: the verifier decides, not the empty queue
            self._event("fail", f"completion check failed: {res.error}")
            self._conclude("planner's final check unavailable")
            return
        if not res.ok:
            self._event("fail", f"planner failed: {res.error}")
            self._ask_operator(f"The planner could not give a valid answer ({res.error[:120]}). What should I do?")
            return
        self._apply(req, res)

    def _remember_accepted(self, req, res, rec):
        """The answer passed every validation and is applied now (it becomes the plan). Kept as its own record:
        its request, its input frames, its visual judgement; later frames never overwrite these."""
        steps = [s.as_dict() for s in res.steps]
        push = next((s for s in res.steps if s.skill == "push_object"), None)
        if res.visual and res.visual.get("frame_id") and any(o.get("warning_marker") in ("present", "absent")
                                                             for o in res.visual.get("objects") or []):
            self.accepted_visual = {"request_id": req["id"], "visual": res.visual, "t_sim": round(float(self.data.time), 2)}
        self.accepted_decision = {
            "decision_seq": self._decision_seq, "log_seq": rec["seq"], "request_id": req["id"], "call": req["kind"],
            "decision": res.decision, "event_type": (req.get("event") or {}).get("type"),
            "reason": (res.reason or "")[:300], "reply": (res.reply or "")[:300],
            "steps": [{"id": s["id"], "skill": s["skill"], "args": s["args"]} for s in steps],
            "step_ids": [s.id for s in res.steps],
            "push": None if push is None else {"step_id": push.id, **dict(push.args)},
            "visual": res.visual, "input_frames": list(req.get("frames") or []),
            "t_sim_request": round(req["sim_t0"], 2), "t_sim_accepted": round(float(self.data.time), 2),
            "api_s": res.latency_s, "attempts": res.attempts, "task_version": req.get("task_version"),
            "state_version": req.get("state_version")}

    def _apply(self, req: dict, res: PlannerResult):
        kind, d = req["kind"], res.decision
        if res.reply:
            self.model_reply = res.reply             # shown only as the model's unverified text
        self._event("decision", f"{kind} -> {d}" + (f": {res.reason}" if res.reason else ""))
        self.mode = Mode.EXECUTING
        if kind == "escalation":
            ev = req.get("event") or {}
            self._evidence(self._describe_event(ev), "high-level (VLM)" if self.planner.name == "llm" else "high-level (rule)",
                           d + (f": {res.reason}" if res.reason else ""), steps=[st.describe() for st in res.steps])

        if kind == "plan":
            self.spec = res.spec if res.spec is not None else TaskSpec.default(req["obs"])
            self.spec.version = self.task_version
        elif res.binds and self.spec is not None:
            for b in res.binds:
                tsp.apply_bind(self.spec, b["goal_id"], b["object_id"])
        binds = [dict(b, source="planner") for b in res.binds] + self._implied_binds(res.steps)
        for b in binds:
            self.log.add("bind", goal_id=b["goal_id"], object_id=b["object_id"], t_sim=round(float(self.data.time), 2),
                         call=kind, task_version=self.task_version, source=b["source"])
            self._event("info", f"goal {b['goal_id']} bound to {b['object_id']} ({b['source']})")
        if d == "ask_operator":
            self._ask_operator(res.question)
            return
        if kind == "plan":
            self.plan.cancel_pending("new instruction")
            self.archive.extend(self.plan.steps)
            self.plan = tp.TaskPlan(steps=list(res.steps), revision=self.plan.revision + 1)
            self.stats["replans"] += 1
            self._remember_positions(req["obs"])
            self.reply = tsp.plan_message(self.spec, res.steps, self.instruction)
            self._event("info", self.reply)
            if not res.steps and not self._unbound_goals_left():
                self._conclude("nothing was planned")
            self._flush_queued()
            return

        target = self.plan.get(res.step_id) or self._step_for_event(req.get("event"))
        if d == "continue":
            if target is not None and target.status == tp.FAILED:
                target.status = tp.SKIPPED
            self._remember_positions(req["obs"])
        elif d == "retry":
            if target is not None:
                target.status, target.attempts = tp.PENDING, target.attempts + 1
                target.note = "retry"
        elif d == "insert":
            anchor = target.id if target is not None else None
            if anchor is None:
                self.plan.steps.extend(res.steps)
            else:
                self.plan.insert_before(anchor, res.steps)
                target.status = tp.PENDING
            self.stats["replans"] += 1
            self._remember_positions(req["obs"])
        elif d == "replan":
            if target is not None and target.status == tp.FAILED:
                target.status, target.note = tp.SKIPPED, "replanned"
            self.plan.replace_pending(res.steps)
            self.stats["replans"] += 1
            self._remember_positions(req["obs"])
        elif d == "skip":
            if target is not None:
                target.status, target.note = tp.SKIPPED, "skipped by planner"
            self._cancel_blocked()
        elif d == "abort":
            self._conclude("aborted by planner")
            return
        elif d == "finish":
            self._conclude("planner says finished")
            return
        self._flush_queued()

    def _step_for_event(self, event):
        sid = (event or {}).get("step_id")
        return self.plan.get(sid) if sid else None

    def _flush_queued(self):
        q, self._queued_event = self._queued_event, None
        if q is None:
            return
        # a queued plan (new instruction typed while a request was out) is always sent
        if q["kind"] == "plan" or self.mode in (Mode.EXECUTING, Mode.RECOVERING):
            self._request(q["kind"], q["event"], q["urgent"])

    # ======================================================== execution
    def _cancel_blocked(self):
        """Cancel every pending step that can no longer start, transitively (a chain s2 <- s3 <- s4 is
        cancelled at once, not one escalation per link)."""
        while True:
            blocked = self.plan.blocked()
            if not blocked:
                return
            for s in blocked:
                s.status, s.note = tp.CANCELLED, "depends on a skipped/failed step"

    def _already_done(self, step) -> bool:
        """navigate / pick / place for a ball that is already verified in its own bin: there is nothing
        left to do for that subgoal. The step is closed without dispatching it (and recorded as such)."""
        oid = step.args.get("object_id")
        if step.skill not in ("navigate_to_object", "pick_object", "place_in_bin") or oid not in self.verified_in_bin:
            return False
        o = next((x for x in self._observe()["objects"] if x["id"] == oid), {})
        if not (o.get("location") == "in_bin" and o.get("bin_matches")):
            return False
        step.status, step.note = tp.DONE, "not executed: the ball is already verified in its bin"
        self._event("info", f"{step.id} {step.describe()} closed without running: {oid} already in its bin")
        self._evidence(f"{step.describe()} is redundant ({oid} verified in its bin)", "executive",
                       "closed the step without dispatching it", "")
        return True

    COMPOSITE_MAX_ATTEMPTS = 3
    COMPOSITE_CHILDREN = ("navigate_to_object", "pick_object", "place_in_bin")

    def _expand_composite(self, step) -> bool:
        """collect_object -> three ordinary child steps right after it (same dispatch path, same checks,
        same skills with their own local budgets). Returns True if children were added."""
        oid = step.args["object_id"]
        o = next((x for x in self._observe()["objects"] if x["id"] == oid), {})
        if o.get("location") == "in_bin" and o.get("bin_matches"):
            step.status, step.outcome, step.note = tp.DONE, "already_satisfied", "the ball is already in its bin"
            self._composite_log(step, "end", outcome="already_satisfied")
            return False
        if o.get("loc_status") == "not_confirmed":
            self._composite_fail(step, "target_not_confirmed", {"detail": "the last observed position was checked empty"})
            return False
        n = self._composite_attempts.get(step.id, 0)
        if n >= self.COMPOSITE_MAX_ATTEMPTS:
            self._composite_fail(step, "recovery_exhausted", {"detail": f"{n} attempts used"})
            return False
        n = self._composite_attempts[step.id] = n + 1
        step.attempts = n
        step.status, step.outcome = tp.RUNNING, ""
        kids, prev = [], None
        for k, skill in enumerate(self.COMPOSITE_CHILDREN):
            cid = f"{step.id}.{k + 1}" + (f"r{n - 1}" if n > 1 else "")
            kids.append(tp.Subtask(id=cid, skill=skill, args={"object_id": oid}, depends_on=[prev] if prev else [],
                                   why=f"part of {step.id} collect_object", parent=step.id))
            prev = cid
        i = self.plan.steps.index(step)
        self.plan.steps[i + 1:i + 1] = kids
        self.stats["composites"] = self.stats.get("composites", 0) + 1
        self._composite_log(step, "start", children=[c.id for c in kids], attempt=step.attempts)
        self._event("skill", f"start {step.id} collect_object({oid}) -> {', '.join(c.describe() for c in kids)}")
        return True

    def _composite_log(self, step, what, **kw):
        self.log.add("composite", step=step.id, what=what, object_id=step.args.get("object_id"),
                     t_sim=round(float(self.data.time), 2), mono=round(time.monotonic(), 3), **kw)

    def _composite_fail(self, parent, outcome, detail, child_report=None):
        parent.status, parent.outcome = tp.FAILED, outcome
        parent.note = outcome
        for st in self.plan.steps:
            if st.parent == parent.id and st.status == tp.PENDING:
                st.status, st.note = tp.CANCELLED, f"{parent.id} ended: {outcome}"
        self._composite_log(parent, "end", outcome=outcome, detail=detail)
        self._event("fail", f"{parent.id} collect_object({parent.args.get('object_id')}) -> {outcome}")
        rep = dict(child_report or {"call": parent.describe(), "id": parent.id, "status": "failed",
                                    "failure_reason": outcome, "observed_outcome": detail})
        n = self._composite_attempts.get(parent.id, 0)
        rep["composite"] = {"step": parent.id, "outcome": outcome, "attempt": n,
                            "attempts_left": max(0, self.COMPOSITE_MAX_ATTEMPTS - n)}
        self._escalate({"type": "skill_failed", "step_id": parent.id, "report": rep})

    @staticmethod
    def _composite_outcome(rep) -> str:
        r = (rep.failure_reason or "").split(":")[0]
        if r == "target_not_confirmed" or "target_not_confirmed" in (rep.failure_reason or ""):
            return "target_not_confirmed"
        if rep.failure_category == "route_blocked":
            return "blocked"
        if rep.failure_category == "task_constraint":
            return "constraint_conflict"
        if r == "cancelled":
            return "cancelled"
        if rep.skill == "place_in_bin" and r == "missed_bin_unreachable":
            return "unknown_outcome"              # released, but no sensor says where the ball is
        return "recovery_exhausted"

    def _goal_candidates(self) -> List[dict]:
        """Observed floor balls that match an unbound semantic goal (colour, not excluded, position not refuted)."""
        out = []
        if self.spec is None:
            return out
        objs = self._observe()["objects"]
        taken = set(self.spec.goals) | {g.get("bound") for g in self.spec.semantic}
        for g in self.spec.unbound():
            for o in objs:
                if (o.get("color") == g["color"] and o.get("location") == "floor" and o["id"] not in taken
                        and o.get("loc_status") != "not_confirmed" and o.get("color") not in self.spec.exclude_colors
                        and o["id"] not in self.spec.do_not_handle):
                    out.append({"goal_id": g["goal_id"], "object_id": o["id"], "xy": o.get("xy"),
                                "visibility": o.get("visibility"), "loc_status": o.get("loc_status")})
        return out

    def _implied_binds(self, steps) -> List[dict]:
        """A collect_object the planner chose for an observed ball that matches exactly one unbound goal (by
        colour) binds that goal: the planner picked the object; the executive only records the link."""
        out = []
        if self.spec is None:
            return out
        obs = self._observe()
        color = {o["id"]: o.get("color") for o in obs["objects"]}
        for st in steps:
            if st.skill != "collect_object":
                continue
            oid = st.args["object_id"]
            if oid in self.spec.goals or any(g.get("bound") == oid for g in self.spec.semantic):
                continue
            match = [g for g in self.spec.unbound() if g["color"] == color.get(oid)]
            if len(match) == 1 and not tsp.bind_errors(self.spec, match[0]["goal_id"], oid, obs):
                tsp.apply_bind(self.spec, match[0]["goal_id"], oid)
                out.append({"goal_id": match[0]["goal_id"], "object_id": oid, "source": "implied_by_collect_object"})
        return out

    def _unbound_goals_left(self) -> bool:
        return bool(self.spec is not None and self.spec.unbound())

    def _start_next(self):
        step = self.plan.next_ready()
        while step is not None:
            if self._already_done(step):
                step = self.plan.next_ready()
                continue
            if step.skill == "collect_object":
                self._expand_composite(step)         # children, already satisfied, or a structured failure
                if self.mode != Mode.EXECUTING:      # the failure was escalated
                    return
                step = self.plan.next_ready()
                continue
            break
        if step is None:
            blocked = self.plan.blocked()
            if blocked:
                self._escalate({"type": "plan_blocked",
                                "detail": "steps cannot start because a step they depend on failed or was skipped",
                                "blocked_steps": [s.id for s in blocked]})
            elif self.plan.is_finished() and self._prelude_instruction:
                instr, self._prelude_instruction = self._prelude_instruction, None
                self.archive.extend(self.plan.steps)
                self.plan = tp.TaskPlan()
                self.log.add("prelude", what="end", scans=list(self.scans))
                self.scans = []                       # the task's own search budget starts now
                self._event("info", "prelude finished; planning the instruction")
                self._begin_planning(instr)
            elif self.plan.is_finished() and self._unbound_goals_left():
                # the queue is empty but a goal is not tied to an observed object: not a completion
                cands = self._goal_candidates()
                if cands:
                    self._escalate({"type": "goal_unbound", "candidates": cands,
                                    "detail": "matching balls have been observed but the goal is not bound: bind one "
                                              "(\"bind\") and plan collect_object for it"})
                elif len(self.scans) >= self.search_budget:
                    self._event("info", "search budget used up with a goal still unlocated")
                    self._conclude("search budget exhausted")
                else:
                    self._escalate({"type": "goal_not_located",
                                    "goals": [dict(g) for g in self.spec.unbound()],
                                    "detail": "all planned steps ran but the goal has not been observed",
                                    "search": self.search_status()})
            elif self.plan.is_finished():
                self._request("completion", {"type": "all_steps_done"})
            else:
                # pending steps exist but none can start and none is blocked: they wait on each other
                self._escalate({"type": "plan_blocked", "detail": "circular dependency between pending steps",
                                "blocked_steps": [s.id for s in self.plan.remaining()]})
            return
        why_not = self._dispatch_check(step)
        self.last_guard = {"step_id": step.id, "call": step.describe(), "result": "blocked" if why_not else "passed",
                           "reason": why_not, "t_sim": round(float(self.data.time), 2),
                           "decision_seq": (self.accepted_decision or {}).get("decision_seq")
                           if step.id in (self.accepted_decision or {}).get("step_ids", []) or
                           (step.parent and step.parent in (self.accepted_decision or {}).get("step_ids", [])) else None}
        self.log.add("dispatch_check", **self.last_guard)
        if why_not is not None:
            self.stats["guard_blocks"] += 1
            step.status, step.note = tp.FAILED, f"blocked before dispatch: {why_not}"
            self._event("fail", f"{step.id} {step.describe()} not started: {why_not}")
            self._evidence(f"{step.describe()} would break a rule: {why_not}", "executive guard",
                           "refused to dispatch, escalated", "")
            report = {"call": step.describe(), "id": step.id, "status": "rejected",
                      "failure_reason": "constraint_guard", "failure_category": "task_constraint",
                      "observed_outcome": {"detail": why_not}}
            parent = self.plan.get(step.parent) if step.parent else None
            if parent is not None:
                self._composite_fail(parent, "constraint_conflict", {"detail": why_not}, report)
                return
            self._escalate({"type": "skill_failed", "step_id": step.id, "report": report})
            return
        call = SkillCall(step.id, step.skill, dict(step.args), subgoal=step.why or step.describe())
        step.status = tp.RUNNING
        step.attempts += 0
        self.running = step
        if "object_id" in step.args:
            self.ops.append({"t": round(float(self.data.time), 2), "skill": step.skill,
                             "object_id": step.args["object_id"], "step": step.id,
                             **({"args": dict(step.args)} if step.skill == "push_object" else {})})
        if step.skill == "scan":
            xy = self.base.get_robot_position()[:2]
            self.scans.append({"step": step.id, "t": round(float(self.data.time), 2),
                               "at": [round(float(xy[0]), 2), round(float(xy[1]), 2)],
                               "region": self._region_at(xy), "query": step.args.get("query")})
            self.log.add("scan", what="start", step=step.id, t_sim=round(float(self.data.time), 2),
                         mono=round(time.monotonic(), 3), at=self.scans[-1]["at"], query=step.args.get("query"))
        rep = self.skills.start(call)
        self._event("skill", f"start {step.id} {step.describe()}")
        if rep is not None:
            self._on_report(rep)

    def _region_at(self, xy) -> Optional[str]:
        best = None
        for name, (rx, ry) in self.perception.regions().items():
            d = math.hypot(xy[0] - rx, xy[1] - ry)
            if d < 0.6 and (best is None or d < best[1]):
                best = (name, d)
        return best[0] if best else None

    def _on_report(self, rep: SkillReport):
        step, self.running = self.running, None
        self.reports.append(rep)
        self.feedback.append(rep)
        self.stats["local_recoveries"] += len(rep.local_recoveries)
        self.log.add("skill", decision_seq=getattr(self, "_last_decision_seq", 0), step_id=rep.call_id,
                     report=rep.as_dict())
        for lr in rep.local_recoveries:
            self._evidence(f"{rep.skill}({', '.join(rep.args.values())}): {lr.get('reason')}", "skill (local)",
                           str(lr.get("action")), "succeeded" if rep.ok else f"then {rep.failure_reason}")
        if rep.ok and rep.skill == "place_in_bin":
            oid = rep.args["object_id"]
            o = next((x for x in self._observe()["objects"] if x["id"] == oid), {})
            if o.get("location") == "in_bin" and o.get("bin_matches"):
                self.placed_ok.append(oid)
                self.verified_in_bin.setdefault(oid, round(float(self.data.time), 2))
        if rep.ok and rep.skill == "push_object":
            obs = self._observe()
            effect = {o["id"]: o.get("reachable") for o in obs["objects"] if o.get("location") == "floor"}
            rep.observed_outcome["reachable_after"] = effect
            self._evidence(f"pushed {rep.args['object_id']} {rep.args['direction']} "
                           f"(moved {rep.observed_outcome.get('moved_m')} m)", "skill",
                           "push_object finished", f"reachable afterwards: {effect}")
        if rep.skill == "scan" and self.scans and self.scans[-1]["step"] == step.id:
            self.scans[-1].update(result=(rep.observed_outcome or {}).get("result", rep.failure_reason),
                                  found=(rep.observed_outcome or {}).get("found", []))
            self.log.add("scan", what="end", step=step.id, t_sim=round(float(self.data.time), 2),
                         mono=round(time.monotonic(), 3), status=rep.execution_status, outcome=rep.observed_outcome,
                         failure=rep.failure_reason)
        parent = self.plan.get(step.parent) if step.parent else None
        if rep.ok:
            step.status = tp.DONE
            step.note = ""
            self._event("skill", f"done  {step.id} {step.describe()} ({rep.sim_duration_s:.0f}s"
                        + (f", {len(rep.local_recoveries)} local recovery" if rep.local_recoveries else "") + ")")
            if parent is not None:
                self._composite_log(parent, "child", child=step.id, skill=step.skill, status="succeeded",
                                    local_recoveries=len(rep.local_recoveries))
                if step.skill == self.COMPOSITE_CHILDREN[-1]:
                    oid = parent.args["object_id"]
                    o = next((x for x in self._observe()["objects"] if x["id"] == oid), {})
                    if o.get("location") == "in_bin" and o.get("bin_matches"):
                        parent.status, parent.outcome, parent.note = tp.DONE, "verified_collected", ""
                        self._composite_log(parent, "end", outcome="verified_collected",
                                            evidence="bin sensor: the ball is inside its own colour's bin")
                        self._event("skill", f"done  {parent.id} collect_object({oid}) -> verified_collected")
                    else:
                        self._composite_fail(parent, "unknown_outcome",
                                             {"detail": "place reported done but the bin sensor does not confirm it",
                                              "location": o.get("location")})
                        return
            self._take_pending_instruction()
            return
        step.status = tp.FAILED
        step.note = rep.failure_reason or ""
        self._event("fail", f"{step.id} {step.describe()} -> {rep.failure_reason} {rep.observed_outcome or ''}")
        if self._prelude_instruction and step.id.startswith("pre"):
            step.status = tp.SKIPPED                 # a prelude step that fails is skipped, not escalated
            self._cancel_blocked()
            return
        if self._take_pending_instruction():
            return
        if parent is not None:
            self._composite_log(parent, "child", child=step.id, skill=step.skill, status="failed",
                                failure=rep.failure_reason, local_recoveries=len(rep.local_recoveries))
            self._composite_fail(parent, self._composite_outcome(rep), rep.observed_outcome, rep.summary())
            return
        self._escalate({"type": "skill_failed", "step_id": step.id, "report": rep.summary()})

    def _robot_in_inflation(self) -> bool:
        p = self.base.get_robot_position()
        g = self.perception.grid
        for x, y in self.perception.obstacle_positions().values():
            if (p[0] - x) ** 2 + (p[1] - y) ** 2 < g.radius ** 2:
                return True
        return False

    def _dispatch_check(self, step) -> Optional[str]:
        """Right before a step is handed to the skill layer: task constraints, and for a push, the
        candidate geometry against the current positions."""
        if step.skill == "scan" and len(self.scans) >= self.search_budget:
            return f"search budget exhausted ({len(self.scans)} of {self.search_budget} scans used)"
        if self.spec is not None:
            why = tsp.guard(self.spec, step, self._observe(), self.ops, self._effective_bindings(), self.verified_in_bin)
            if why:
                return why
        if step.skill == "push_object":
            from frankenbot.agent import push_candidates as pc
            obs = self._observe()
            floor = {o["id"]: tuple(o["xy"]) for o in obs["objects"] if o.get("location") == "floor"}
            stacked = [o["id"] for o in obs["obstacles"] if o.get("stacked")]
            goals = [g for g in (self.spec.goals if self.spec else floor) if g in floor]
            world = pc.PushWorld(self.perception.obstacle_positions(), self.perception._static["ids"], stacked,
                                 floor, obs["robot"]["xy"], goal_balls=goals)
            if step.args["object_id"] not in world.obstacles:
                return f"{step.args['object_id']} is not an obstacle"
            c = pc.evaluate(world, step.args["object_id"], step.args["direction"], float(step.args["distance_m"]))
            self.log.add("push_recheck", step=step.id, candidate=c["candidate_id"], category=c["category"],
                         excluded=c["excluded"], t_sim=round(float(self.data.time), 2))
            if c["category"] == "physically_infeasible":
                return "push no longer possible: " + ", ".join(c["excluded"])
        return None

    def _describe_event(self, ev: dict) -> str:
        t = ev.get("type")
        if t == "skill_failed":
            r = ev.get("report") or {}
            return f"{r.get('call')} failed: {r.get('failure_reason')} {r.get('observed_outcome', {}).get('blocked_by', '') or ''}".strip()
        if t == "world_changed":
            return f"{ev.get('object_id')} {ev.get('detail')}"
        return str(t)

    # ======================================================== conclusion (verified)
    def _verify(self) -> dict:
        obs = self._observe()
        spec = self.spec or TaskSpec.default(obs)
        v = tsp.verify(spec, obs, self.ops, self.bindings, self.verified_in_bin, self.placed_ok)
        self.verification = v
        return v

    def _conclude(self, why: str):
        """End of a mission: the verifier decides what is reported. If the goals are not met and the
        planner has not seen the verifier's evidence yet, it gets one chance to repair."""
        v = self._verify()
        self.log.add("verification", t_sim=round(float(self.data.time), 2), why=why, **v)
        if v["status"] == "incomplete" and not self._verify_escalated and self.planner.name == "llm" \
                and why == "planner says finished":
            self._verify_escalated = True
            self._event("info", "verifier: goals not met, asking the planner once more")
            self._request("escalation", {"type": "verification_failed", "verification": v})
            return
        self.reply = tsp.result_message(v, self.instruction)
        self._evidence(f"mission end ({why})", "executive verifier", v["status"], self.reply)
        self._finish_mission(f"{v['status']} ({why})")

    def _take_pending_instruction(self) -> bool:
        """A new instruction typed while a skill was running starts a fresh plan once it ends."""
        text, self._pending_instruction = self._pending_instruction, None
        if text is None:
            return False
        self.plan.cancel_pending("operator changed the task")
        for st in self.plan.steps:
            if st.skill == "collect_object" and st.status == tp.RUNNING:
                st.status, st.outcome = tp.CANCELLED, "cancelled"
                st.note = "cancelled by a new instruction" + (f" while holding {self.world.holding}"
                                                              if self.world.holding else "")
                self._composite_log(st, "end", outcome="cancelled", holding=self.world.holding)
        self._begin_planning(text)
        return True

    def _escalate(self, event: dict):
        sid = event.get("step_id") or f'{event.get("type")}:{event.get("object_id", "")}'
        self._escal_count[sid] = self._escal_count.get(sid, 0) + 1
        self.stats["escalations"] += 1
        if self._escal_count[sid] > self.MAX_ESCALATIONS_PER_STEP:
            self._ask_operator(f"I keep failing at {sid}. How should I continue?")
            return
        self._request("escalation", event)

    # ======================================================== monitoring
    def _remember_positions(self, obs: dict):
        self._planned_pos = {o["id"]: o["xy"] for o in obs["objects"] if o.get("xy")}
        # already unreachable when the planner last looked: it knew, so the monitor stays quiet about them
        self._known_blocked = {o["id"] for o in obs["objects"]
                               if o["location"] == "floor" and not o.get("reachable")}
        self._flagged -= self._known_blocked

    def _monitor(self, now: float):
        """Compare the world with what the current plan assumed. Each change is reported once:
        unreachable (pending step affected), reachable again, or moved far from where it was planned."""
        if now - self._last_monitor < self.MONITOR_PERIOD_S or self.mode != Mode.EXECUTING:
            return
        self._last_monitor = now
        if self.running is not None and self.running.skill == "push_object":
            return          # the chassis is touching a crate, so every route looks blocked from here
        pending_objs = {s.args.get("object_id") for s in self.plan.steps
                        if s.status == tp.PENDING and "object_id" in s.args}
        pending_objs.discard(None)
        if not pending_objs and not self._flagged:
            return
        obs = self._observe()
        if self._robot_in_inflation():
            # reachability is computed from the robot's cell; inside an obstacle's inflation every target
            # looks blocked. The running skill owns this situation (it backs off / re-plans); the monitor
            # waits instead of escalating the same local event to the planner.
            return
        running_obj = (self.running.args.get("object_id") if self.running else None)
        for o in obs["objects"]:
            oid = o["id"]
            if oid == running_obj or o["location"] != "floor":
                continue
            uses = [s.id for s in self.plan.steps if s.status == tp.PENDING and s.args.get("object_id") == oid]
            if oid in self._known_blocked:
                if o.get("reachable"):
                    self._known_blocked.discard(oid)       # the plan's own push/wait worked
                continue
            if not o.get("reachable"):
                if oid in pending_objs and oid not in self._flagged:
                    self._flagged.add(oid)
                    self._escalate({"type": "world_changed", "object_id": oid, "detail": "no longer reachable",
                                    "blocked_by": o.get("blocked_by", []), "pending_steps_using_it": uses})
                    return
                continue
            if oid in self._flagged:
                self._flagged.discard(oid)
                self._escalate({"type": "world_changed", "object_id": oid, "detail": "reachable again",
                                "pending_steps_using_it": uses})
                return
            before = self._planned_pos.get(oid)
            if oid in pending_objs and before is not None and o.get("xy") and \
                    ((o["xy"][0] - before[0]) ** 2 + (o["xy"][1] - before[1]) ** 2) ** 0.5 > self.MOVED_ESCALATE_M:
                self._planned_pos[oid] = o["xy"]
                self._escalate({"type": "world_changed", "object_id": oid,
                                "detail": f"moved from {before} to {o['xy']}", "pending_steps_using_it": uses})
                return

    # ======================================================== operator interaction
    def _ask_operator(self, question: str):
        self.question = question
        self.mode = Mode.WAITING
        if self.running is not None:
            if self.skills.busy:
                self.skills.cancel()
            self.running.status, self.running.note = tp.PENDING, "interrupted while waiting for the operator"
            self.running = None
        self.base.stop()
        self._event("ask", question)

    def say(self, text: str):
        """Operator input: a new instruction, or the answer to a question."""
        self.inbox.put(text)

    def _drain_inbox(self):
        try:
            while True:
                text = self.inbox.get_nowait().strip()
                if text:
                    self._on_operator(text)
        except queue.Empty:
            pass

    def _on_operator(self, text: str):
        self.stats["operator_msgs"] += 1
        self.log.add("operator", t_sim=round(float(self.data.time), 2), text=text, mode=self.mode.value)
        if self.mode == Mode.WAITING and self.question:
            self._event("operator", f"answer: {text}")
            q, self.question = self.question, None
            self.instruction = f"{self.instruction or ''}\nOperator answered '{q}' with: {text}".strip()
            self.mode = Mode.EXECUTING
            self._request("escalation", {"type": "operator_answer", "question": q, "answer": text})
            return
        self._event("operator", f"new instruction: {text}")
        if self.running is not None and self.skills.busy:
            # finish the current subtask first so the robot is never left half-way through a grasp
            self._pending_instruction = text
            self.plan.cancel_pending("operator changed the task")
            self._event("info", "will re-plan when the current subtask finishes")
            return
        self.plan.cancel_pending("operator changed the task")
        self._begin_planning(text)

    # ======================================================== completion
    def _finish_mission(self, why: str):
        self.mission_closed = {"why": why, "status": (self.verification or {}).get("status"),
                               "t_sim": round(float(self.data.time), 2), "task_version": self.task_version}
        self.log.add("mission_closed", **self.mission_closed)
        self.base.stop()
        self.arm.home()
        self._event("done", f"mission finished: {why}")
        if self.interactive:
            self.mode = Mode.IDLE
            self._event("info", "waiting for the next instruction")
        else:
            self.mode = Mode.COMPLETE

    # ======================================================== visualisation
    def _record_trail(self, now):
        if self._last_trail < 0 or now - self._last_trail >= 0.1:
            self._last_trail = now
            p = self.base.get_robot_position()
            self._trail.append((float(p[0]), float(p[1])))
            self._trail = self._trail[-2000:]

    def _objects_for_view(self) -> List[dict]:
        """What the agent currently believes about each object (cached: the view polls often)."""
        now = time.time()
        if now - self._obj_cache_t > 1.0:
            self._obj_cache_t = now
            self._obj_cache = [{"id": o["id"], "color": o["color"], "location": o["location"],
                                "reachable": o.get("reachable"), "xy": o.get("xy")}
                               for o in self._observe()["objects"]]
        return self._obj_cache

    def presentation_snapshot(self, playback_label: Optional[str] = None) -> dict:
        """One immutable presentation snapshot of this exact simulation step (simulation thread only). If it
        cannot be built, the previous one is returned marked stale, with the reason; never silently reused."""
        try:
            snap = self.presenter.build(self, self.presentation_info, playback_label)
            self._last_presentation = snap
            return snap
        except Exception as e:
            self.snapshot_errors += 1
            if self.snapshot_errors in (1, 10, 100, 1000):
                print(f"[presentation] snapshot failed at sim t={self.data.time:.2f}s: {type(e).__name__}: {e}")
            prev = dict(self._last_presentation or {"schema_version": "presentation-v1", "run_id": self.presenter.run_id})
            prev["telemetry"] = {"status": "stale", "reason": f"{type(e).__name__}: {e}"[:160],
                                 "stale_since_sim_s": (self._last_presentation or {}).get("sim_time_s"),
                                 "now_sim_s": round(float(self.data.time), 2)}
            return prev

    def get_viz_snapshot(self):
        p = self.base.get_robot_position()
        try:
            yaw = float(self.base.get_robot_yaw())
        except Exception:
            yaw = None
        target = None
        oid = self.running.args.get("object_id") if self.running is not None else None
        if oid is not None and oid in self.world.objects:
            # balls only: a push_object target is a crate, which is not in world.objects (in ideal-local its
            # position IS known, so the old code reached objects[crate] and raised KeyError on every frame of a
            # push; the viewer kept the last good snapshot, which froze the dashboard for the whole push)
            pos = self.world.position(oid)
            if pos is not None:
                target = {"name": oid, "color": self.world.objects[oid].color, "xy": (float(pos[0]), float(pos[1]))}
        decisions = [r for r in self.log.snapshot() if r["kind"] == "decision"]
        presentation = self.presentation_snapshot()
        return {
            "presentation": presentation,
            "plan": self.planner_gp.last_plan, "robot_xy": (float(p[0]), float(p[1])), "robot_yaw": yaw,
            "target_ball": target,
            "current_wp_index": 0, "trail": list(self._trail), "state_name": self.state_name,
            "frames": [(f"{f.frame_id} {f.camera} t={f.sim_time:.1f}s", f.png) for f in self._last_frames],
            "agent": {
                "kind": "planner", "mode": self.mode.value, "planner": self.planner.name,
                "sim_time": round(float(self.data.time), 1),
                "instruction": self.instruction, "reply": self.reply, "question": self.question,
                "plan": self.plan.as_dict(),
                "archived_steps": len(self.archive),
                "running": None if self.running is None else self.running.id,
                "pending_llm": [] if not hasattr(self.planner, "pending") else self.planner.pending(),
                "events": list(self.events)[-30:],
                "decisions": [{"seq": r["seq"], "call": r["call"], "t": r["t_sim"], "source": r["source"],
                               "decision": r["parsed"]["decision"], "reason": r["parsed"]["reason"],
                               "reply": r["parsed"]["reply"], "latency_s": r["latency_s"],
                               "attempts": r["validation"]["attempts"], "error": r["validation"]["error"],
                               "event": (r["event"] or {}).get("type")} for r in decisions[-12:]],
                "reports": [r.summary() for r in list(self.reports)[-8:]],
                "objects": self._objects_for_view(),
                "stats": {k: (round(v, 1) if isinstance(v, float) else v) for k, v in self.stats.items()},
                "model_reply_unverified": self.model_reply,
                "task_spec": None if self.spec is None else self.spec.as_dict(),
                "verification": self.verification,
                "evidence": list(self.evidence)[-14:],
                "current_goal": (self.running.args.get("object_id") if self.running is not None else None),
                "current_skill": (self.running.describe() if self.running is not None else None),
                "vision": {**{k: v for k, v in self.vision.items() if k != "observation"},
                           "observation": self.vision.get("observation"),
                           "frames": [f.meta() for f in self._last_frames],
                           "bindings": dict(self.bindings)},
                "perception": self.perception_assumptions(),
                "tracks": [] if self.ws is None else self.ws.public(float(self.data.time)),
                "goals": None if self.spec is None else {"bound": list(self.spec.goals),
                                                         "semantic": [dict(g) for g in self.spec.semantic]},
                "composite": next(({"step": st.id, "object_id": st.args.get("object_id"), "attempt": st.attempts,
                                    "child": self.running.describe() if (self.running is not None
                                                                         and self.running.parent == st.id) else None}
                                   for st in self.plan.steps if st.skill == "collect_object" and st.status == tp.RUNNING),
                                  None),
                "last_request_reason": self._last_request_reason,
                "pause": self.pause_now,
                "search": None if self.ws is None else self.search_status(),
                "times": {"sim_s": round(float(self.data.time), 1), "api_s_total": round(self.stats["api_s"], 1),
                          "sim_s_waiting_for_planner": round(self.stats["llm_wait_s"], 1),
                          "definitions": {"sim_s": "MuJoCo simulated time",
                                          "api_s_total": "wall-clock seconds the planner API took, summed",
                                          "sim_s_waiting_for_planner": "simulated seconds the robot spent waiting for "
                                          "answers (the loop runs in real time while a request is pending)"}},
            },
        }
