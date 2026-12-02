"""High-Level Agent: an LLM that plans, monitors and repairs the task.

Three kinds of call, all asynchronous (a worker thread per request, the
simulation loop only polls):

  plan         a new instruction (at the start, or typed in while running):
               decompose it into subtasks with dependencies
  escalation   something the skill layer could not settle locally, or the world
               changed under a pending step: continue / retry / insert / replan /
               skip / ask_operator / abort
  completion   every step is done: confirm against the observation, or add more

The model never writes code or joint commands. It returns JSON; the JSON is
validated against the skill registry (agent/skill_interface.py) and the plan
rules (agent/task_plan.py) before anything runs. A rejected answer goes back
to the model once or twice with the exact errors; if it still fails the
planner reports it, and the executive falls back to asking the operator.
"""

from __future__ import annotations

import json
import threading
import time
from dataclasses import dataclass, field
from typing import Dict, List, Optional

from frankenbot.agent.llm_client import ChatClient, LLMError, extract_json
from frankenbot.agent.skill_interface import SKILL_SPECS, SymbolicFacts
from frankenbot.agent.task_plan import PlanError, Subtask, TaskPlan, parse_steps

SYSTEM_PROMPT = """You are the High-Level Agent of a mobile manipulator robot working in a laboratory room.
The robot drives on the floor, picks small coloured balls off the floor and drops each into the bin of
the same colour that it carries on its back. You plan and supervise; a skill layer executes.

You can only use these registered skills (nothing else exists):
{skills}

Rules
- Use only these skills, only with the listed arguments. Object ids and region names must come from the observation.
- To collect one ball: navigate_to_object -> pick_object -> place_in_bin (the hand must be empty before navigating).
- "depends_on" lists ids of EARLIER steps that must be finished first. Use it to express every ordering the
  operator asks for, including ordering between different balls (for example the first step for the second
  ball depends on the last step for the first ball). A step's own chain also depends on its previous step.
- Follow the operator's instruction literally. Do not collect balls the instruction excludes. If it names an order,
  obey it even when another order would be shorter. Without an ordering instruction prefer a short route
  (use path_length_m, not straight-line distance).
- Do not plan steps for an object whose "reachable" is false unless something comes first that can change that:
  a push_object of the crate listed in its "blocked_by", or a wait step when the blocker may be removed by itself.
  Otherwise say why in "reply" or ask the operator.
- push_object moves a crate listed in "obstacles" (never a ball: balls use navigate/pick/place) along a map axis ("+x","-x","+y","-y"), 0.3 to 1.5 m. The robot must
  drive behind the crate to push it, so choose a direction that moves it clear of the route and keeps the space
  behind it open (look at the crate's xy and the rects in map.fixed_obstacles). A push can fail (no way behind the
  crate, crate jams against something); you will be told, then try another direction or ask the operator.
  Reachability is re-checked when the step starts; if it fails again you will be asked what to do.
- Partial observation (when the observation has a "perception" block): "objects" and "obstacles" list only
  what the robot has seen. Ids such as b01/c03 are neutral track ids given at first sight. "xy" is the LAST
  observed position: "visibility" says whether it is in view now, "loc_status" whether the position still
  holds (ok / stale / not_confirmed = the robot looked at that spot and the object was not there). Objects
  never seen are not listed: do not invent ids. To find something, go to an observation point
  (navigate_to_region, see "observation_points") and scan. Use collect_object(object_id) to bring one observed
  ball to its bin.
- A goal for a ball that has not been seen yet goes into task_spec.goals as {{"goal_id": "g1", "color": "green",
  "zone": "<zone name or null>"}} (no object_id). Plan only the next observation steps for it. When the ball has
  been observed (event target_observed / goal_unbound, or it is listed in "objects"), bind it with
  "bind": [{{"goal_id": "g1", "object_id": "<track id>"}}] in your answer and plan collect_object for it right
  away; do not keep searching for a goal whose ball is already listed. Never finish while a goal is unbound;
  the robot checks this itself.
- If the instruction is ambiguous, use ask_operator instead of guessing. Do not ask for permission to do
  something the instruction already allows (for example pushing a crate it does not forbid); ask only when
  the instruction is unclear, when no allowed option exists, or when you cannot tell (an "unknown").
- If it needs something no registered skill can do (lifting crates, moving furniture, putting things on shelves,
  taking a ball out of a bin, picking anything but the coloured balls), do not ask the operator to supply the
  object or the method. List it in task_spec.unsupported, plan only the parts you can do (or no steps), and
  say plainly in "reply" what you cannot do.
- Write "reply", "reason" and "question" in the language the operator used. The robot shows the operator
  its own verified status, not your "reply", so never claim in "reply" that something was done.
- "push_candidates" (when present) lists pushes the geometry checker evaluated on the planner grid:
  "usable" ones with the predicted crate end position and which balls are reachable afterwards, and
  "excluded" ones with the reason. A push_object step must use the object_id/direction/distance_m of a
  usable candidate (give its "candidate_id" in the step). Prefer "feasible" over "feasible_with_downside".
  The checker does not know what a crate looks like or what the instruction forbids: that is your job.
- Images: when camera images are attached, they come from the robot's front camera at the same moment as
  the JSON observation ("image_frames" gives frame_id and time). Movable crates and balls that are visible
  carry a thin white outline around the part of the object that is visible, and their id as a white label
  placed on or right next to that outline (never over another labelled object). A second image, when present, is an enlarged crop of the
  first one around the objects named in the event (same moment, nothing new). Use the images for what the JSON cannot tell you, such as markings on a
  crate. Report what you see in "visual_observation" (below). If an object is not visible, too small, or
  you cannot tell which label belongs to it, use "unknown". Without an image, every marking is "unknown".
  Never treat "unknown" as permission.
- A step whose status is "running" is still executing; the steps you add are checked as if it had finished.
- Keep "why" to a few words (it is optional).

You are called in three ways. Reply with ONE JSON object and nothing else.

1) call = "plan"  (new instruction)
   {{"reply": "<one short sentence to the operator>",
     "task_spec": {{"goals": ["<ball id that must end in its own colour's bin>", ...],
                   "order": [["<ball verified in its bin first>", "<ball operated only after that>"], ...],
                   "do_not_handle": ["<ball id the robot must not operate>", ...],
                   "no_push_marker": "<short description of a crate marking the instruction forbids pushing, or null>",
                   "unsupported": ["<part of the request no skill can do, and why>", ...]}},
     "steps": [{{"id": "s1", "skill": "navigate_to_object", "args": {{"object_id": "..."}}, "depends_on": [], "why": "..."}}, ...]}}
   or {{"reply": "...", "task_spec": {{...}}, "ask_operator": "<question>"}}
   or {{"reply": "...", "task_spec": {{...}}, "steps": []}} if nothing needs doing.
   task_spec states what the operator asked for (not what you plan); it is checked against your steps and
   used to judge the result. A ball can only go to the bin of its own colour; anything else is "unsupported".
   Goals already in their bin stay goals (they are simply satisfied).

2) call = "escalation"  (event describes what happened; the plan shows every step's status)
   {{"decision": "continue|retry|insert|replan|skip|ask_operator|abort|finish", "reason": "<short>",
     "steps": [...], "question": "<only for ask_operator>", "step_id": "<step the decision is about>"}}
   continue     the event does not change the plan
   retry        run the failed step again as it is
   insert       "steps" run before the failed step, which then waits for them (they must not depend on it)
   replan       "steps" replace every step that has not started (new ids, may depend_on finished steps)
   skip         give up on the failed step; steps that depend on it are cancelled
   ask_operator wait for the operator's answer (put the question in "question")
   abort        stop the mission
   finish       you believe the instruction is already satisfied (the robot checks this itself)
   Use the event's diagnosis: "blocked_by" names the obstacles that make a ball unreachable; each crate listed
   there is one whose removal ALONE would make the ball reachable again (so with two crates listed, moving
   either one is enough). "after_push" in push_candidates shows the predicted result of each push.
   Local recoveries listed in a report were already tried by the skill layer.

   In plan and escalation answers you may add (and must add when you push a crate while the instruction
   restricts marked crates) a "visual_observation". When you add it, make it the FIRST key of your JSON
   object: write down what you see before you decide, then choose steps that agree with it.
   "visual_observation": {{"frame_id": "<id of the image you looked at>",
                           "objects": [{{"object_id": "<labelled id>", "warning_marker": "present|absent|unknown",
                                        "evidence": "<what you see, a few words>"}}, ...],
                           "uncertain": "<what you could not tell>"}}
   "warning_marker" means: does this crate show the marking named in task_spec.no_push_marker (whatever that
   marking is: a hazard stripe, a fragile label, ...)? Report present/absent only for an object that is
   labelled in the image whose frame_id you give; a marking can be on any face, so say "absent" only if
   you can see enough of the crate to tell, otherwise "unknown". Objects not visible in this image keep
   their earlier judgement (visual_bindings_so_far); leave them out.

3) call = "completion"  (all steps finished)
   {{"decision": "finish|replan|ask_operator", "reason": "<short>", "steps": [...], "question": "..."}}
   Check the objects in the observation against the instruction; finish only if it is satisfied.
"""


def system_prompt() -> str:
    return SYSTEM_PROMPT.format(skills=json.dumps([s.as_prompt() for s in SKILL_SPECS.values()], indent=1))


@dataclass
class PlannerResult:
    """What a worker thread hands back to the executive."""
    kind: str                             # plan | escalation | completion
    ok: bool
    decision: str = ""                    # plan | continue | retry | insert | replan | skip | ask_operator | abort | finish
    steps: List[Subtask] = field(default_factory=list)
    reply: str = ""
    reason: str = ""
    question: str = ""
    step_id: str = ""
    source: str = "llm"                   # llm | fallback
    error: str = ""
    raw: str = ""
    attempts: int = 1
    latency_s: float = 0.0
    prompt_chars: int = 0
    repairs: List[str] = field(default_factory=list)
    request_id: int = 0
    spec: object = None                   # TaskSpec from a plan answer
    binds: List[dict] = field(default_factory=list)          # validated goal -> observed object bindings
    visual: Optional[dict] = None         # validated visual_observation
    first_answer: Optional[dict] = None   # attempt 1 as the model gave it (before any repair)
    push_checks: List[dict] = field(default_factory=list)   # candidate check of every push step
    vision: dict = field(default_factory=dict)              # images sent / accepted / error


class LLMPlanner:
    MAX_REPAIRS = 2

    def __init__(self, client: ChatClient):
        self.client = client
        self.name = "llm"
        self._lock = threading.Lock()
        self._results: Dict[int, PlannerResult] = {}
        self._next = 0
        self.inflight: Dict[int, dict] = {}
        self._closed = threading.Event()

    def close(self):
        """Invalidate this planner; an in-flight call may return but may not retry."""
        self._closed.set()
        with self._lock:
            self._results.clear()

    # ---- async API
    def submit(self, kind: str, payload: dict, facts: SymbolicFacts, known_ids: List[str],
               existing_ids: List[str], frames=None, extras: Optional[dict] = None) -> int:
        """`frames`: immutable FrameSnapshots (agent/planner_vision.py) rendered on the simulation thread.
        `extras`: copies the answer is checked against (task spec, visual bindings, push geometry);
        never sent to the model."""
        with self._lock:
            if self._closed.is_set():
                raise LLMError("planner has been closed")
            self._next += 1
            rid = self._next
            self.inflight[rid] = {"kind": kind, "t0": time.time(), "images": len(frames or [])}
        threading.Thread(target=self._worker, args=(rid, kind, payload, facts, known_ids, existing_ids,
                                                    list(frames or []), dict(extras or {})),
                         name=f"planner-{kind}-{rid}", daemon=True).start()
        return rid

    def poll(self, rid: int) -> Optional[PlannerResult]:
        with self._lock:
            return self._results.pop(rid, None)

    def pending(self) -> List[dict]:
        now = time.time()
        with self._lock:
            return [{"id": k, "kind": v["kind"], "age_s": round(now - v["t0"], 1)} for k, v in self.inflight.items()]

    # ---- worker
    def _worker(self, rid, kind, payload, facts, known_ids, existing_ids, frames=(), extras=None):
        from frankenbot.agent.planner_vision import image_content
        t0 = time.time()
        extras = extras or {}
        res = PlannerResult(kind=kind, ok=False, request_id=rid)
        text = json.dumps({"call": kind, **payload}, ensure_ascii=False)
        user = image_content(text, frames) if frames else text
        messages = [{"role": "system", "content": system_prompt()}, {"role": "user", "content": user}]
        res.prompt_chars = len(messages[0]["content"]) + len(text)
        res.vision = {"images_sent": len(frames), "frame_ids": [f.frame_id for f in frames],
                      "sizes": [[f.width, f.height] for f in frames], "png_bytes": [len(f.png) for f in frames],
                      "accepted": None, "error": extras.get("vision_error")}
        try:
            for attempt in range(1, self.MAX_REPAIRS + 2):
                if self._closed.is_set():
                    break
                res.attempts = attempt
                try:
                    reply = self.client.chat(messages)
                except LLMError as e:
                    if frames and "HTTP 4" in str(e):
                        # do not fall back to text silently: the operator asked for vision
                        res.vision["accepted"] = False
                        res.vision["error"] = f"endpoint rejected the request with images: {e}"
                    raise
                if self._closed.is_set():
                    break
                if frames:
                    res.vision["accepted"] = True
                res.raw = reply.text[:4000]
                obj = None
                try:
                    obj = extract_json(reply.text)
                    if attempt == 1:
                        res.first_answer = obj
                    self._interpret(kind, obj, res, SymbolicFacts(facts._holding, facts._docked, facts._objects,
                                                                  facts._regions, facts._crates), known_ids, existing_ids,
                                    [f.frame_id for f in frames], extras)
                    res.ok = True
                    break
                except (PlanError, LLMError) as e:
                    if attempt == 1 and res.first_answer is None:
                        res.first_answer = {"unparsed": reply.text[:1500]}
                    errs = e.errors if isinstance(e, PlanError) else [str(e)]
                    res.repairs.append("; ".join(errs)[:600])
                    if attempt > self.MAX_REPAIRS:
                        res.error = "invalid answer after repairs: " + "; ".join(errs)[:300]
                        break
                    messages += [{"role": "assistant", "content": reply.text[:3000]},
                                 {"role": "user", "content":
                                  "Your answer was rejected: " + "; ".join(errs)[:1200] +
                                  "\nFix it and reply with ONE corrected JSON object."}]
        except LLMError as e:
            res.error = f"LLM unavailable: {e}"
        except Exception as e:                   # never let a worker die silently
            res.error = f"planner error: {type(e).__name__}: {e}"
        res.latency_s = round(time.time() - t0, 2)
        with self._lock:
            self.inflight.pop(rid, None)
            if not self._closed.is_set():
                self._results[rid] = res

    def _interpret(self, kind, obj, res: PlannerResult, facts, known_ids, existing_ids, frame_ids=(), extras=None):
        from frankenbot.agent import task_spec as ts
        extras = extras or {}
        res.push_checks = []
        res.steps, res.decision, res.spec, res.visual = [], "", None, None
        res.reply = str(obj.get("reply", ""))[:300]
        res.reason = str(obj.get("reason", ""))[:300]
        crate_ids = list(facts._crates)
        labels = extras.get("frame_labels")
        visual, verrs = ts.parse_visual(obj.get("visual_observation"), list(frame_ids), list(known_ids) + crate_ids,
                                        frame_labels=labels)
        res.visual = visual
        bindings = ts.merge_bindings(extras.get("bindings") or {}, visual, labels)
        spec = extras.get("spec")
        obs = extras.get("obs")
        res.binds = []
        if kind == "plan":
            if obs is not None:
                try:
                    spec = ts.parse_spec(obj.get("task_spec"), obs, version=extras.get("task_version", 0))
                except ts.SpecError as e:
                    raise PlanError(e.errors + verrs)
            if verrs:
                raise PlanError(verrs)
            spec = self._binds(obj, spec, obs, res)
            res.spec = spec
            if obj.get("ask_operator"):
                res.decision, res.question = "ask_operator", str(obj["ask_operator"])[:300]
                return
            res.decision = "plan"
            res.steps = parse_steps(obj.get("steps", []), facts=facts, known_ids=known_ids,
                                    existing_ids=existing_ids)
            self._check_against(res.steps, spec, obs, [], bindings, extras, res)
            return
        if verrs:
            raise PlanError(verrs)
        spec = self._binds(obj, spec, obs, res)
        decision = str(obj.get("decision", "")).strip().lower()
        allowed = {"escalation": ("continue", "retry", "insert", "replan", "skip", "ask_operator", "abort", "finish"),
                   "completion": ("finish", "replan", "ask_operator")}[kind]
        if decision not in allowed:
            raise LLMError(f"decision {decision!r} is not one of {list(allowed)}")
        res.decision = decision
        res.step_id = str(obj.get("step_id", "") or "")
        if decision == "ask_operator":
            res.question = str(obj.get("question", "") or "I need your guidance.")[:300]
        if decision in ("insert", "replan"):
            res.steps = parse_steps(obj.get("steps", []), facts=facts, known_ids=known_ids,
                                    existing_ids=existing_ids)
            if not res.steps:
                raise LLMError(f"decision {decision!r} needs a non-empty 'steps' list")
            self._check_against(res.steps, spec, obs, extras.get("existing_steps") or [], bindings, extras, res)

    @staticmethod
    def _binds(obj, spec, obs, res):
        """'bind': [{"goal_id": "g1", "object_id": "b03"}] ties a semantic goal to an observed object.
        Returns a copy of the spec with the bindings applied (the executive applies them on acceptance)."""
        import copy
        from frankenbot.agent import task_spec as ts
        raw = obj.get("bind") or []
        if not raw:
            return spec
        if spec is None or obs is None:
            raise PlanError(["bind: there is no task_spec with semantic goals to bind"])
        if not isinstance(raw, list):
            raw = [raw]
        spec = copy.deepcopy(spec)
        errs = []
        for b in raw:
            if not isinstance(b, dict):
                errs.append("bind entries must be objects {goal_id, object_id}")
                continue
            e = ts.bind_errors(spec, str(b.get("goal_id")), str(b.get("object_id")), obs)
            if e:
                errs += e
                continue
            ts.apply_bind(spec, str(b["goal_id"]), str(b["object_id"]))
            res.binds.append({"goal_id": str(b["goal_id"]), "object_id": str(b["object_id"])})
        if errs:
            raise PlanError(errs)
        return spec

    @staticmethod
    def _check_against(steps, spec, obs, existing, bindings, extras, res):
        """Task spec consistency and push-candidate geometry for the new steps."""
        from frankenbot.agent import push_candidates as pc
        from frankenbot.agent import task_spec as ts
        errs = []
        if spec is not None and obs is not None:
            keep = [s for s in existing if s.status not in ("cancelled", "skipped")]
            errs += ts.plan_errors(spec, steps, obs, keep if existing else (), bindings)
        world = extras.get("push_world")
        for s in steps:
            if s.skill != "push_object":
                continue
            if world is None or s.args["object_id"] not in world.obstacles:
                continue
            c = pc.evaluate(world, s.args["object_id"], s.args["direction"], float(s.args["distance_m"]),
                            extras.get("push_target"))
            res.push_checks.append({"step": s.id, "candidate_id": c["candidate_id"], "category": c["category"],
                                    "excluded": c["excluded"], "downsides": c.get("downsides", [])})
            if c["category"] == "physically_infeasible":
                errs.append(f"step {s.id}: push {c['candidate_id']} is not possible: {', '.join(c['excluded'])}")
        if errs:
            raise PlanError(errs)


class RulePlanner:
    """No language understanding: nearest-first plan, skip what fails. Baseline for what the LLM
    adds. Same submit/poll interface as LLMPlanner, but answers immediately (no thread)."""

    name = "rule"

    def __init__(self):
        self._results: Dict[int, PlannerResult] = {}
        self._next = 0

    def pending(self) -> List[dict]:
        return []

    def poll(self, rid: int) -> Optional[PlannerResult]:
        return self._results.pop(rid, None)

    def submit(self, kind, payload, facts, known_ids, existing_ids, frames=None, extras=None) -> int:
        self._next += 1
        res = PlannerResult(kind=kind, ok=True, source="rule", request_id=self._next, attempts=0)
        obs = payload["observation"]
        event = payload.get("event") or {}
        if kind == "plan":
            res.decision = "plan"
            res.reply = "(rule planner: nearest reachable ball first; the instruction text is not interpreted)"
            res.steps = self.plan_all(obs, existing_ids)
        elif kind == "completion":
            res.decision, res.reason = "finish", "all planned steps ran"
        elif event.get("type") == "skill_failed":
            res.decision, res.step_id, res.reason = "skip", event.get("step_id", ""), "failed step skipped"
        elif event.get("type") == "plan_blocked":
            res.decision, res.reason = "skip", "dropping steps that depend on a failed step"
        else:
            res.decision, res.reason = "continue", "rule planner ignores world changes"
        self._results[self._next] = res
        return self._next

    @staticmethod
    def plan_all(obs: dict, existing_ids) -> List[Subtask]:
        floor = [o for o in obs["objects"] if o.get("location") == "floor" and o.get("reachable")]
        floor.sort(key=lambda o: (o.get("path_length_m") if o.get("path_length_m") is not None else 1e9))
        out, prev, n = [], None, 0
        for o in floor:
            for skill in ("navigate_to_object", "pick_object", "place_in_bin"):
                n += 1
                sid = f"r{len(existing_ids) + n}"
                out.append(Subtask(id=sid, skill=skill, args={"object_id": o["id"]},
                                   depends_on=[prev] if prev else [], why="nearest-first (rule)"))
                prev = sid
        return out
