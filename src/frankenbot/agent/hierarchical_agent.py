"""Hierarchical agent executive.

  L1  orchestrator   decides WHAT: next target / recovery action
                     (asynchronous; may be asked ahead of time)
  L2  skills         decide HOW: one skill at a time, ticked every
                     physics step, each reports SUCCEEDED / FAILED(reason)
  L3  controllers    BaseController / ArmController / GridPlanner (unchanged)

Overlapping decisions with motion (as in HALO, where the orchestrator
keeps judging while the robot moves): when a task starts, the executive
asks the orchestrator what to do AFTER it (a speculative request). If
the answer is back when the task ends, the robot goes straight on to the
next ball instead of standing still waiting. The answer is re-checked
against the world before it is used, because it was made on a snapshot
taken before the task ran.

Exposes the same interface the viewer uses on the legacy
RobotStateMachine: step(), state_name, is_complete, finished_balls,
get_viz_snapshot().
"""

from __future__ import annotations

from collections import deque
from enum import Enum

from frankenbot.agent.orchestrator import Decision, FailureReport, RuleBasedOrchestrator
from frankenbot.agent.skills import (SKILL_LIBRARY, TASK_TEMPLATES, SkillContext,
                          SkillStatus)
from frankenbot.agent.world_model import ObjStatus, WorldModel
from frankenbot.navigation.grid_planner import GridPlanner


class AgentMode(Enum):
    DECIDING = "DECIDING"     # robot stopped, waiting for the orchestrator
    EXECUTING = "EXECUTING"   # running the current task's skills
    COMPLETE = "COMPLETE"


class HierarchicalAgent:
    MONITOR_PERIOD_S = 2.0
    HARD_MAX_ATTEMPTS = 5     # rule backend skips at 3; this caps any backend

    def __init__(self, model, data, tracker, base, arm, orchestrator=None,
                 vision=None, prefetch=True):
        self.model = model
        self.data = data
        self.base = base
        self.arm = arm
        self.planner = GridPlanner()
        self.world = WorldModel(model, data, tracker, base)
        self.ctx = SkillContext(model, data, base, arm, self.planner, self.world)
        self.orchestrator = orchestrator or RuleBasedOrchestrator()
        self.vision = vision                      # FrameGrabber or None
        self.prefetch_enabled = bool(prefetch) and bool(
            getattr(self.orchestrator, "speculative_ok", False))

        self.mode = AgentMode.DECIDING
        self.task = None          # {"action", "target", "skills", "index"}
        self.skill = None         # running Skill instance
        self.aborted = False
        self.decision_log = deque(maxlen=30)
        self.events = deque(maxlen=60)   # skill start/done/fail, for the dashboard
        self.last_decision = None

        self._fg = None           # foreground request the robot is waiting on
        self._pf = None           # outstanding speculative request
        self.stats = {"decisions": 0, "wait_total_s": 0.0, "wait_max_s": 0.0,
                      "prefetch_submitted": 0, "prefetch_hit": 0,
                      "prefetch_waited": 0, "prefetch_stale": 0,
                      "images_sent": 0}

        self._decide_t0 = None
        self._decide_kind = None
        self._last_monitor_t = -1.0
        self._trail = []
        self._last_trail_t = -1.0

        self.arm.home()
        self.arm.open_gripper()
        self.arm.close_all_bin_doors()
        print(f"[agent] init orchestrator={self.orchestrator.name} "
              f"objects={len(self.world.objects)} "
              f"prefetch={'on' if self.prefetch_enabled else 'off'} "
              f"vision={self.vision.describe() if self.vision else 'off'}")
        self._request("next")

    # =================================================== viewer interface

    @property
    def state_name(self):
        if self.mode == AgentMode.COMPLETE:
            return "COMPLETE"
        if self.mode == AgentMode.DECIDING:
            return f"DECIDING ({self.orchestrator.name})"
        if self.skill is not None:
            i = self.task["index"] + 1
            n = len(self.task["skills"])
            return f"{self.skill.name.upper()} {self.task['target']} [{i}/{n}]"
        return "EXECUTING"

    @property
    def is_complete(self):
        return self.mode == AgentMode.COMPLETE

    @property
    def finished_balls(self):
        return {o.name for o in self.world.objects.values() if o.status == ObjStatus.DONE}

    def _event(self, kind, text):
        self.events.append({"t": round(float(self.data.time), 2), "kind": kind, "text": text})

    def close(self):
        """Release background requests and the offscreen renderer."""
        for req in (self._fg, self._pf):
            if req is not None:
                self.orchestrator.discard(req["id"])
        self._fg = self._pf = None
        if self.vision is not None:
            self.vision.close()

    # =================================================== main loop

    def step(self):
        now = float(self.data.time)
        self._record_trail(now)

        if self.mode == AgentMode.COMPLETE:
            self.base.stop()
            return

        if self.mode == AgentMode.DECIDING:
            self.base.stop()
            fg = self._fg
            decision = self.orchestrator.poll(fg["id"]) if fg is not None else None
            if decision is not None:
                if fg.get("pf") is not None:           # adopted in-flight prefetch
                    ok, why = self._prefetch_valid(decision, fg["pf"], fg["premise_done"])
                    if not ok:
                        self._discard_stale(why)
                        self._submit_fresh("next")
                        return
                    self.stats["prefetch_waited"] += 1
                self._apply(decision)
            return

        if now - self._last_monitor_t >= self.MONITOR_PERIOD_S:
            self._last_monitor_t = now
            if not self._monitor():
                return

        self._run_skill()

    def _run_skill(self):
        if self.skill is None:
            name = self.task["skills"][self.task["index"]]
            self.skill = SKILL_LIBRARY[name](self.ctx, self.task["target"])
            err = self.skill.precondition_error()
            if err is not None:
                self._fail(f"precondition:{err}", {})
                return
            self.skill.start()
            print(f"[agent] t={self.data.time:6.2f}s start {self.skill.describe()}")
            self._event("start", self.skill.describe())

        result = self.skill.tick()
        if result.status == SkillStatus.RUNNING:
            return
        if result.status == SkillStatus.FAILED:
            self._fail(result.reason, result.info)
            return

        print(f"[agent] t={self.data.time:6.2f}s done  {self.skill.describe()} "
              f"-> {result.reason} {result.info or ''}".rstrip())
        self._event("done", f"{self.skill.describe()} -> {result.reason}")
        if self.skill.name == "deposit":
            self.task["outcome"] = result.reason
        self.skill = None
        self.task["index"] += 1
        if self.task["index"] >= len(self.task["skills"]):
            self._finish_task()

    def _monitor(self):
        """Low-rate supervision on top of the skills' own checks."""
        self.world.refresh()
        target = self.task["target"] if self.task else None
        if target is not None and self.world.position(target) is None:
            self._fail("target_lost", {})
            return False
        return True

    # =================================================== task bookkeeping

    def _start_task(self, target):
        obj = self.world.objects[target]
        obj.status = ObjStatus.ACTIVE
        self.task = {"action": "pick_and_place", "target": target,
                     "skills": list(TASK_TEMPLATES["pick_and_place"]),
                     "index": 0, "outcome": None}
        self.skill = None
        self.mode = AgentMode.EXECUTING
        if self.prefetch_enabled and self._pf is None:
            self._submit_prefetch(target)

    def _finish_task(self):
        obj = self.world.objects[self.task["target"]]
        obj.status = ObjStatus.DONE
        obj.outcome = self.task.get("outcome") or "done"
        print(f"[agent] task complete: {obj.name} -> {obj.outcome}")
        self._event("task", f"{obj.name} complete -> {obj.outcome}")
        self.task = None
        self._request("next", premise_done=True)

    def _fail(self, reason, info):
        skill = self.skill
        skill_name = skill.name if skill is not None else "monitor"
        if skill is not None:
            skill.cancel()
        target = self.task["target"]
        obj = self.world.objects[target]
        obj.attempts += 1
        obj.last_failure = f"{skill_name}:{reason}"
        print(f"[agent] t={self.data.time:6.2f}s FAIL  {skill_name}({target}) "
              f"-> {reason} {info or ''} (attempt {obj.attempts})".rstrip())
        self._event("fail", f"{skill_name}({target}) -> {reason} (attempt {obj.attempts})")
        self.skill = None
        if obj.attempts >= self.HARD_MAX_ATTEMPTS:
            # Executive-level guard: no backend (e.g. an LLM that keeps
            # answering "retry") can loop on one target forever.
            self._decide_t0 = float(self.data.time)
            self._apply(Decision("recovery", "skip", target, source="executive",
                                 reason=f"hard attempt cap ({self.HARD_MAX_ATTEMPTS})"))
            return
        self._request("recovery", FailureReport(skill_name, target, reason,
                                                obj.attempts, dict(info)))

    def _release_if_holding(self):
        if self.world.holding is not None:
            self.arm.detach_ball(self.world.holding)
            self.arm.open_gripper()
            self.world.holding = None

    def _drop_task(self, status, outcome):
        self._release_if_holding()
        obj = self.world.objects[self.task["target"]]
        obj.status = status
        obj.outcome = outcome
        self.task = None
        self.arm.home()

    # =================================================== L1 interaction

    def _capture(self, purpose):
        """Camera frames for a request, or [] when vision is off/unsupported."""
        if (self.vision is None
                or not getattr(self.orchestrator, "supports_images", False)
                or not getattr(self.orchestrator, "vision_enabled", True)):
            return []
        return self.vision.capture(purpose)

    def _request(self, kind, failure=None, premise_done=False):
        """The robot needs a decision now; it stands still until it arrives."""
        self.base.stop()
        self.world.refresh()
        for note in self.world.reconcile():
            print(f"[agent] world: {note}")
        if kind == "next" and self._pf is not None:
            pf, self._pf = self._pf, None
            decision = self.orchestrator.poll(pf["id"])
            if decision is None:
                # Still running: wait for it instead of starting over.
                self._fg = {"id": pf["id"], "kind": "next", "pf": pf,
                            "premise_done": premise_done}
                self.mode = AgentMode.DECIDING
                self._decide_t0 = float(self.data.time)
                self._decide_kind = kind
                print("[agent] next-target answer still in flight; waiting for it")
                return
            ok, why = self._prefetch_valid(decision, pf, premise_done)
            if ok:
                self.stats["prefetch_hit"] += 1
                self._decide_t0 = float(self.data.time)     # no wait
                self._decide_kind = kind
                self._apply(decision)
                return
            self._discard_stale(why)
        self._submit_fresh(kind, failure)

    def _submit_fresh(self, kind, failure=None):
        self.mode = AgentMode.DECIDING
        self._decide_t0 = float(self.data.time)
        self._decide_kind = kind
        frames = self._capture(kind)
        rid = self.orchestrator.submit(kind, self.world.observation(), failure,
                                       frames=frames)
        self._fg = {"id": rid, "kind": kind, "pf": None, "premise_done": False}

    # ---- speculative ("what after this task?") ----------------------------

    def _submit_prefetch(self, target):
        pos = self.world.position(target)
        ref_xy = None if pos is None else pos[:2]
        obs = self.world.observation(ref_xy=ref_xy)
        cands = {o["name"] for o in RuleBasedOrchestrator.candidates(obs)}
        frames = self._capture("speculative")
        rid = self.orchestrator.submit(
            "next", obs, None, frames=frames, speculative=True,
            context={"in_progress_task": f"pick_and_place({target})"})
        self._pf = {"id": rid, "active": target, "cands": cands,
                    "t0": float(self.data.time)}
        self.stats["prefetch_submitted"] += 1
        print(f"[agent] t={self.data.time:6.2f}s asked ahead: what after "
              f"pick_and_place({target})? (request {rid})")

    def _prefetch_valid(self, d: Decision, pf, premise_done):
        """The answer was made before the task ran; check it still holds."""
        if d.kind != "next":
            return False, "wrong decision kind"
        now_cands = {o.name for o in self.world.candidates()}
        if d.action == "pick_and_place":
            if d.target not in now_cands:
                return False, f"{d.target} is no longer a pickable candidate"
            return True, ""
        if d.action == "finish":
            if not premise_done:
                return False, "'finish' assumed the running task would succeed; it did not"
            extra = now_cands - pf["cands"]
            if extra:
                return False, f"new candidates appeared since the question: {sorted(extra)}"
            if not self._finish_is_plausible(now_cands):
                return False, (f"'finish' while {len(now_cands)} ball(s) are still pickable "
                               f"and the operator gave no instruction to leave them")
            return True, ""
        return False, f"unexpected action {d.action}"

    def _finish_is_plausible(self, cands):
        """'finish' with pickable balls left only makes sense if the operator
        told the robot to leave some of them alone."""
        return not cands or bool(getattr(self.orchestrator, "instruction", None))

    def _discard_stale(self, why):
        self.stats["prefetch_stale"] += 1
        print(f"[agent] prefetched answer not usable ({why}); asking again")
        self._event("fail", f"prefetch stale: {why}")

    # ---- applying a decision ---------------------------------------------

    def _apply(self, d: Decision):
        self._fg = None
        now = float(self.data.time)
        # `is None`, not `or`: sim time starts at exactly 0.0, which is falsy.
        waited = max(0.0, now - (now if self._decide_t0 is None else self._decide_t0))
        self.stats["decisions"] += 1
        self.stats["wait_total_s"] += waited
        self.stats["wait_max_s"] = max(self.stats["wait_max_s"], waited)
        self.stats["images_sent"] += d.n_images
        extra = []
        if d.latency_s:
            extra.append(f"model {d.latency_s:.1f}s")
        if d.n_images:
            extra.append(f"{d.n_images} img")
        if d.speculative:
            extra.append("asked ahead")
        print(f"[orchestrator] {d.kind}: {d.describe()} "
              f"(sim wait {waited:.2f}s{', ' + ', '.join(extra) if extra else ''})")
        self.last_decision = d
        self.decision_log.append(
            {"t": round(float(self.data.time), 2), "kind": d.kind, "action": d.action,
             "target": d.target, "source": d.source, "reason": d.reason,
             "wait_s": round(waited, 2), "latency_s": d.latency_s,
             "n_images": d.n_images, "speculative": d.speculative})

        if d.kind == "next" and d.action == "finish":
            cands = self.world.candidates()
            if not self._finish_is_plausible(cands):
                # Guard against a model that ends the mission early: with no
                # instruction to the contrary, balls still on the floor must be sorted.
                fallback = RuleBasedOrchestrator().decide_next(self.world.observation())
                fallback.source = "executive"
                fallback.reason = (f"model said finish with {len(cands)} ball(s) still pickable "
                                   f"and no instruction to leave them; model reason: {d.reason[:100]}")
                fallback.latency_s, fallback.n_images, fallback.speculative = (
                    d.latency_s, d.n_images, d.speculative)
                print(f"[agent] overriding 'finish': {len(cands)} ball(s) still pickable")
                self._event("fail", "finish overridden: balls still pickable")
                d = fallback
                self.last_decision = d
                self.decision_log.append(
                    {"t": round(float(self.data.time), 2), "kind": d.kind, "action": d.action,
                     "target": d.target, "source": d.source, "reason": d.reason,
                     "wait_s": 0.0, "latency_s": 0.0, "n_images": 0, "speculative": False})

        if d.kind == "next":
            if d.action == "finish":
                self._complete()
            else:
                self._start_task(d.target)
            return

        if d.action == "retry":
            self.mode = AgentMode.EXECUTING
        elif d.action in ("replan", "back_off"):
            self._release_if_holding()
            template = list(TASK_TEMPLATES[self.task["action"]])
            self.task["skills"] = (["back_off"] + template
                                   if d.action == "back_off" else template)
            self.task["index"] = 0
            self.mode = AgentMode.EXECUTING
        elif d.action == "defer":
            self._drop_task(ObjStatus.PENDING, None)
            self._request("next")
        elif d.action == "skip":
            obj = self.world.objects[self.task["target"]]
            self._drop_task(ObjStatus.SKIPPED, f"skipped:{obj.last_failure}")
            self._request("next")
        else:  # abort
            self.aborted = True
            self._drop_task(ObjStatus.PENDING, None)
            self._complete()

    def _complete(self):
        self.mode = AgentMode.COMPLETE
        self.base.stop()
        self.arm.home()
        if self._pf is not None:
            self.orchestrator.discard(self._pf["id"])
            self._pf = None
        p = self.world.progress()
        wrong = sum(1 for o in self.world.objects.values()
                    if (o.outcome or "").startswith("wrong_bin"))
        print(f"[agent] mission {'ABORTED' if self.aborted else 'complete'}: "
              f"done={p['done']} (wrong_bin={wrong}) skipped={p['skipped']} "
              f"pending={p['pending']} total={p['total']}")
        for o in self.world.objects.values():
            outcome = o.outcome
            if o.status == ObjStatus.PENDING:
                outcome = f"left at {self.world.locate(o.name)}"
            print(f"[agent]   {o.name}: {o.status.value} ({outcome}) "
                  f"attempts={o.attempts}")
        st = self.stats
        print(f"[agent] decisions={st['decisions']} robot stood waiting "
              f"{st['wait_total_s']:.1f}s in total (longest {st['wait_max_s']:.1f}s); "
              f"asked-ahead: submitted={st['prefetch_submitted']} used_instantly={st['prefetch_hit']} "
              f"used_after_wait={st['prefetch_waited']} stale={st['prefetch_stale']}; "
              f"images sent={st['images_sent']}")

    # =================================================== visualisation

    def _record_trail(self, now):
        if self._last_trail_t < 0 or now - self._last_trail_t >= 0.1:
            self._last_trail_t = now
            p = self.base.get_robot_position()
            self._trail.append((float(p[0]), float(p[1])))
            if len(self._trail) > 2000:
                self._trail = self._trail[-2000:]

    def get_viz_snapshot(self):
        robot_pos = self.base.get_robot_position()
        try:
            robot_yaw = float(self.base.get_robot_yaw())
        except Exception:
            robot_yaw = None

        target = None
        if self.task is not None:
            name = self.task["target"]
            pos = self.world.position(name)
            if pos is not None:
                target = {"name": name, "color": self.world.objects[name].color,
                          "xy": (float(pos[0]), float(pos[1]))}

        skill_viz = self.skill.viz() if self.skill is not None else {}
        frames = []
        if hasattr(self.orchestrator, "last_frames"):
            frames = self.orchestrator.last_frames()      # [(label, png bytes)]
        pf = self._pf
        return {
            "plan": self.planner.last_plan,
            "robot_xy": (float(robot_pos[0]), float(robot_pos[1])),
            "robot_yaw": robot_yaw,
            "target_ball": target,
            "current_wp_index": int(skill_viz.get("current_wp_index", 0)),
            "trail": list(self._trail),
            "state_name": self.state_name,
            "frames": frames,
            "agent": {
                "mode": self.mode.value,
                "orchestrator": self.orchestrator.name,
                "task": None if self.task is None else {
                    "target": self.task["target"],
                    "skills": list(self.task["skills"]),
                    "index": self.task["index"]},
                "last_decision": self.decision_log[-1] if self.decision_log else None,
                "progress": self.world.progress(),
                "sim_time": round(float(self.data.time), 2),
                "decision_kind": self._decide_kind if self.mode == AgentMode.DECIDING else None,
                "decision_wait_s": (round(float(self.data.time) - self._decide_t0, 2)
                                    if self.mode == AgentMode.DECIDING and self._decide_t0 is not None
                                    else None),
                "skill": None if self.skill is None else self.skill.name,
                "orchestrator_status": self.orchestrator.status(),
                "decisions": list(self.decision_log),
                "events": list(self.events),
                "objects": [{"name": o.name, "color": o.color, "status": o.status.value,
                             "location": self.world.locate(o.name), "attempts": o.attempts,
                             "outcome": o.outcome, "last_failure": o.last_failure}
                            for o in self.world.objects.values()],
                "holding": self.world.holding,
                "overlap": {
                    "prefetch_enabled": self.prefetch_enabled,
                    "outstanding": None if pf is None else {
                        "after_task": pf["active"],
                        "age_sim_s": round(float(self.data.time) - pf["t0"], 1)},
                    "vision": None if self.vision is None else {
                        "enabled": self.vision.enabled, "error": self.vision.error},
                    "stats": {k: (round(v, 1) if isinstance(v, float) else v)
                              for k, v in self.stats.items()},
                },
                "frame_labels": [label for label, _ in frames],
            },
        }
