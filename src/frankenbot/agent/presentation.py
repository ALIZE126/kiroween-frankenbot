"""Presentation snapshot: what the four-panel presentation UI shows, built from the executive's real state.

One call = one complete, immutable snapshot (plain JSON types, deep-copied), built on the simulation thread at
one simulation step. Every value comes from runtime state or records that already exist (plan, skill agent,
request lifecycle, accepted decision, dispatch check, verification, world state); nothing is inferred from a
video position or filled in by guesswork. Where something is unknown it is null / "unknown".

Wording rules (English, no model text): headlines are built from structured fields (skill, object, direction,
distance, decision kind, visual judgement values). The model's own free-text reason is NOT shown here (it is in
the decision log and the debug page), and no reasoning is invented.

Layers may be active at the same time (e.g. Executive "Monitoring" while the Skill-Level Agent pushes and the
controller runs PushForward). `focus` only marks the layer that currently handles the situation.

Schema: presentation-v1 (see docs/presentation/README.md).
"""
from __future__ import annotations

import copy
import json
import time
from typing import Dict, List, Optional

import numpy as np

SCHEMA = "presentation-v1"

SKILL_VERB = {
    "navigate_to_object": "Navigating to {o}", "pick_object": "Picking up {o}", "place_in_bin": "Placing {o} in its bin",
    "push_object": "Pushing {o}", "navigate_to_region": "Going to {r}", "scan": "Scanning for {q}",
    "retreat": "Backing off", "wait": "Waiting {s} s",
}
SKILL_STATUS = {
    "navigate_to_object": "Navigating", "pick_object": "Picking up", "place_in_bin": "Placing in bin",
    "push_object": "Pushing crate", "navigate_to_region": "Going to region", "scan": "Scanning",
    "retreat": "Backing off", "wait": "Waiting",
}
PRIMITIVE = {
    "NavigateTo": "NavigateTo", "GoToPoint": "GoToPoint", "PushForward": "PushForward", "Grasp": "Grasp",
    "Lift": "Lift", "Deposit": "Deposit", "BackOff": "BackOff", "HomeArm": "HomeArm",
}
EVENT_LABEL = {
    "skill_failed": "skill failure", "target_relocated": "target observed again", "world_changed": "world changed",
    "target_not_confirmed": "target not at last position", "goal_not_located": "goal not located",
    "goal_unbound": "goal unbound", "target_observed": "target observed", "plan_blocked": "plan blocked",
    "operator_answer": "operator answer", "verification_failed": "verification failed", "all_steps_done": "all steps done",
}
REASON_LABEL = {
    "unreachable": "route blocked", "target_not_confirmed": "target not at last position", "path_blocked": "path blocked",
    "grasp_miss": "grasp missed", "obstacle_unsettled": "obstacle not at rest", "constraint_guard": "action check failed",
    "preconditions_not_met": "precondition not met", "no_path": "no path", "timeout": "timeout",
}
PAUSE = {
    "observed_motion_risk": ("Safety hold", "amber", "Moving objects observed near the route"),
    "awaiting_fresh_stability_evidence": ("Safety hold", "amber", "Waiting for fresh evidence the objects are at rest"),
    "path_monitor_wait_settle": ("Waiting", "amber", "Obstacle on the path is still moving"),
    "path_blocked": ("Assessing", "blue", "Path blocked; re-diagnosing locally"),
    "local_rediagnosis": ("Re-planning locally", "blue", "Local recovery: new dock / route"),
    "route_planning": (None, "blue", "Planning the route"),
}


def _fmt_dist(v) -> str:
    try:
        return f"{float(v):g} m"
    except (TypeError, ValueError):
        return str(v)


def _dir(d) -> str:
    return str(d).replace("-", "\u2212")


DECISION_VERB = {
    "navigate_to_object": "Go to {o}", "pick_object": "Pick up {o}", "place_in_bin": "Place {o} in its bin",
    "navigate_to_region": "Go to {r}", "scan": "Scan for {q}", "retreat": "Back off", "wait": "Wait {s} s",
}


def decision_phrase(skill: str, args: Dict) -> str:
    a = dict(args or {})
    if skill in ("push_object", "collect_object"):
        return step_phrase(skill, a)
    t = DECISION_VERB.get(skill)
    return skill if t is None else t.format(o=a.get("object_id"), r=str(a.get("region", "")).replace("_", " "),
                                            q=a.get("query"), s=a.get("seconds"))


def step_phrase(skill: str, args: Dict) -> str:
    a = dict(args or {})
    if skill == "push_object":
        return f"Push {a.get('object_id')} {_dir(a.get('direction'))} {_fmt_dist(a.get('distance_m'))}"
    if skill == "collect_object":
        return f"Collect {a.get('object_id')}"
    t = SKILL_VERB.get(skill)
    if t is None:
        return skill
    return t.format(o=a.get("object_id"), r=str(a.get("region", "")).replace("_", " "), q=a.get("query"),
                    s=a.get("seconds"))


class PresentationAdapter:
    def __init__(self, run_id: str, source: str = "live_runtime"):
        self.run_id = run_id
        self.source = source
        self.seq = 0

    # ------------------------------------------------------------------ helpers
    @staticmethod
    def _robot_motion(agent) -> Dict:
        try:
            v = np.array(agent.data.cvel[agent.base.chassis_body_id], dtype=float)
            return {"speed_mps": round(float(np.linalg.norm(v[3:5])), 3), "yaw_rate_rps": round(float(abs(v[2])), 3)}
        except Exception:
            return {"speed_mps": None, "yaw_rate_rps": None}

    @staticmethod
    def _goal(agent) -> Optional[str]:
        spec = agent.spec
        if spec is None:
            return None
        if spec.goals:
            return spec.goals[0]
        for g in spec.semantic:
            if g.get("bound"):
                return g["bound"]
        return None

    @staticmethod
    def _frame_owner(agent, fid) -> Optional[dict]:
        for m in sorted(agent.requests_meta.values(), key=lambda m: -m["request_id"]):
            if any(f.get("frame_id") == fid for f in m.get("input_frames") or []):
                return m
        return None

    # ------------------------------------------------------------------ main
    def build(self, agent, info: Optional[Dict] = None, playback_label: Optional[str] = None) -> Dict:
        from frankenbot.agent import task_plan as tp
        from frankenbot.agent.task_agent import Mode
        info = info or {}
        self.seq += 1
        now = float(agent.data.time)
        req = agent._req
        meta = agent.requests_meta.get(req["id"]) if req is not None else None
        acc = agent.accepted_decision
        unacc = agent.last_unaccepted
        guard = agent.last_guard
        run = agent.running
        busy = run is not None and agent.skills.busy
        prim = agent.skills.current if busy else None
        pause = agent.pause_now
        rep = agent.reports[-1] if agent.reports else None
        goal = self._goal(agent)
        ver = agent.verification if agent.verification is not None else None
        motion = self._robot_motion(agent)
        prelude = bool(agent._prelude_instruction)
        mc = getattr(agent, "mission_closed", None)
        closed = agent.mode == Mode.COMPLETE or (mc is not None and mc.get("task_version") == agent.task_version
                                                  and agent._req is None and agent.running is None)

        # ---------------- VLM planner layer
        if req is not None:
            kind = req["kind"]
            ev0 = req.get("event") or {}
            fr0 = (ev0.get("report") or {}).get("failure_reason")
            what = {"plan": "New task", "completion": "Completion check"}.get(
                kind, "Escalation: " + (REASON_LABEL.get(fr0, fr0) if fr0 else EVENT_LABEL.get(ev0.get("type"), "event")))
            vlm = {"status": "waiting", "label": "Waiting for response", "tone": "amber",
                   "detail": f"Request #{req['id']} \u00b7 {what} \u00b7 {time.time() - req['t0']:.0f} s wall",
                   "request_id": req["id"], "request_kind": kind}
        elif unacc is not None and (acc is None or unacc["t_sim"] > acc["t_sim_accepted"]) and unacc["why"] == "failed":
            vlm = {"status": "failed", "label": "Request failed", "tone": "red",
                   "detail": f"Request #{unacc['request_id']}: {unacc.get('error', '')[:60]}", "request_id": unacc["request_id"]}
        elif unacc is not None and (acc is None or unacc["t_sim"] > acc["t_sim_accepted"]) and unacc["why"] == "stale_response":
            vlm = {"status": "rejected", "label": "Rejected stale response", "tone": "red",
                   "detail": f"Request #{unacc['request_id']} answered an earlier task version", "request_id": unacc["request_id"]}
        else:
            vlm = {"status": "idle", "label": "Idle", "tone": "neutral",
                   "detail": (f"Last accepted: #{acc['request_id']} {acc['decision']} at sim {acc['t_sim_accepted']:.1f} s"
                              if acc else "No decision yet"), "request_id": None}

        # ---------------- Executive layer
        done_reason = None
        if closed:
            st = (ver or {}).get("status")
            ok = st in ("goals_verified", "already_satisfied")
            exe = {"status": "completed" if ok else "failed", "tone": "green" if ok else "red",
                   "label": "Task verified" if ok else f"Not verified ({st})",
                   "detail": "Online check: ball in its own bin (bin sensor)" if ok else "Online check did not pass"}
            done_reason = st
        elif agent.mode == Mode.WAITING:
            exe = {"status": "waiting", "tone": "amber", "label": "Waiting for operator",
                   "detail": "An operator answer is required"}
        elif req is not None and req["kind"] == "completion":
            exe = {"status": "waiting", "tone": "amber", "label": "Awaiting completion check",
                   "detail": "All steps done; verification follows the answer"}
        elif req is not None:
            ev = req.get("event") or {}
            r = (ev.get("report") or {})
            why = REASON_LABEL.get(r.get("failure_reason"), EVENT_LABEL.get(ev.get("type"), ev.get("type") or "new task"))
            exe = {"status": "waiting", "tone": "amber", "label": "Waiting for plan",
                   "detail": f"Escalated: {why}" if ev else "Initial plan requested"}
        elif guard is not None and guard["result"] == "blocked" and run is None:
            exe = {"status": "rejected", "tone": "red", "label": "Action rejected",
                   "detail": f"{guard['step_id']}: {str(guard.get('reason'))[:70]}"}
        elif run is not None:
            chk = " \u00b7 action check passed" if guard and guard["step_id"] == run.id and guard["result"] == "passed" else ""
            exe = {"status": "monitoring", "tone": "blue", "label": "Monitoring",
                   "detail": f"Step {run.id}: {step_phrase(run.skill, run.args)}{chk}"}
        elif agent.mode == Mode.EXECUTING:
            exe = {"status": "dispatching", "tone": "blue", "label": "Dispatching", "detail": "Selecting the next step"}
        else:
            exe = {"status": "idle", "tone": "neutral", "label": agent.mode.value.title(), "detail": ""}

        # ---------------- Skill-level agent
        if busy:
            base_label = SKILL_STATUS.get(run.skill, run.skill)
            p = PAUSE.get((pause or {}).get("reason"))
            if p is not None and p[0] is not None:
                objs = ", ".join((pause or {}).get("objects") or [])
                skill = {"status": "paused" if p[1] == "amber" else "running", "tone": p[1], "label": p[0],
                         "detail": (f"{objs}: " if objs else "") + p[2]}
            else:
                stage = {"approach": " \u00b7 moving behind the crate", "push": " \u00b7 in contact, pushing"}.get(
                    agent.skills.stage, "") if run.skill == "push_object" else ""
                skill = {"status": "running", "tone": "blue", "label": base_label,
                         "detail": step_phrase(run.skill, run.args) + stage + (" \u00b7 planning route" if p else "")}
            skill.update(skill=run.skill, step_id=run.id, object_id=run.args.get("object_id"),
                         pause_reason=(pause or {}).get("reason"))
        elif rep is not None and not rep.ok and req is not None and (req.get("event") or {}).get("type") == "skill_failed":
            bb = (rep.observed_outcome or {}).get("blocked_by")
            skill = {"status": "suspended", "tone": "amber", "label": "Reported failure",
                     "detail": f"{step_phrase(rep.skill, rep.args)}: {REASON_LABEL.get(rep.failure_reason, rep.failure_reason)}"
                               + (f" by {', '.join(bb)}" if bb else ""), "skill": rep.skill, "step_id": rep.call_id}
        elif rep is not None and rep.ok:
            skill = {"status": "completed", "tone": "green", "label": "Completed",
                     "detail": f"{step_phrase(rep.skill, rep.args)} \u00b7 done at sim {rep.t_end:.1f} s",
                     "skill": rep.skill, "step_id": rep.call_id}
        else:
            skill = {"status": "idle", "tone": "neutral", "label": "Idle", "detail": "", "skill": None, "step_id": None}

        # ---------------- primitives / controllers (own state: chassis velocity)
        moving = (motion["speed_mps"] or 0) > 0.02 or (motion["yaw_rate_rps"] or 0) > 0.05
        pname = PRIMITIVE.get(type(prim).__name__) if prim is not None else None
        if pname is None and busy and run.skill == "scan":
            pname = "Rotate"
        if busy and skill["tone"] == "amber":
            ctrl = {"status": "holding", "tone": "amber", "label": "Holding", "detail": "Stop commanded by the skill layer"}
        elif pname is not None:
            ctrl = {"status": "running", "tone": "blue", "label": pname,
                    "detail": (f"Base {motion['speed_mps']:.2f} m/s" if moving else "Base stopped")
                    if pname not in ("Grasp", "Lift", "Deposit", "HomeArm") else "Arm motion"}
        else:
            ctrl = {"status": "holding" if not moving else "running", "tone": "neutral" if not moving else "blue",
                    "label": "Stopped" if not moving else "Moving",
                    "detail": "No motion command" if not moving else f"Base {motion['speed_mps']:.2f} m/s"}
        ctrl.update(primitive=pname, motion=motion)

        # ---------------- hand-offs between layers (direction of the arrow)
        acc_steps = set((acc or {}).get("step_ids") or [])
        running_from_acc = run is not None and (run.id in acc_steps or (run.parent and run.parent in acc_steps))
        if req is not None:
            w0 = {"state": "back", "label": {"plan": "Task request", "completion": "Completion check"}.get(req["kind"], "Escalation")}
        elif running_from_acc:
            w0 = {"state": "run", "label": f"Plan #{acc['request_id']}"}
        else:
            w0 = {"state": "off", "label": ""}
        if busy:
            w1 = {"state": "run", "label": f"Dispatch {run.id}"}
        elif skill["status"] == "suspended":
            w1 = {"state": "back", "label": f"Report: {REASON_LABEL.get(rep.failure_reason, rep.failure_reason)}"}
        else:
            w1 = {"state": "off", "label": ""}
        if busy and ctrl["status"] == "holding":
            w2 = {"state": "hold", "label": "Stop"}
        elif busy and pname is not None:
            w2 = {"state": "run", "label": "Control"}
        else:
            w2 = {"state": "off", "label": ""}
        if req is not None:
            focus = 0
        elif closed or agent.mode == Mode.WAITING or exe["status"] in ("rejected", "dispatching"):
            focus = 1
        elif busy:
            focus = 2
        else:
            focus = 1

        # ---------------- VLM input + assessment
        frames = [f.meta() for f in getattr(agent, "_last_frames", [])]
        latest_input = None
        if frames:
            f0 = frames[0]
            owner = self._frame_owner(agent, f0["frame_id"])
            latest_input = {"frame_id": f0["frame_id"], "captured_at_sim_s": f0["sim_time"],
                            "frame_ids": [f["frame_id"] for f in frames], "state_version": f0.get("state_version"),
                            "request_id": owner and owner["request_id"], "request_status": owner and owner["status"],
                            "request_kind": owner and owner["call"]}
        assess = None
        av = getattr(agent, "accepted_visual", None)
        if av is not None:
            vis = av["visual"]
            eff = agent._effective_bindings()
            rows = []
            for o in vis.get("objects", []):
                if o["warning_marker"] == "unknown" and len(vis["objects"]) > 2:
                    continue
                rows.append({"object_id": o["object_id"], "value": o["warning_marker"],
                             "stale": bool((eff.get(o["object_id"]) or {}).get("stale"))})
            assess = {"frame_id": vis.get("frame_id"), "request_id": av["request_id"], "rows": rows[:3],
                      "attribute": "fragile_marking" if agent.spec and agent.spec.no_push_marker else "marking",
                      "same_frame_as_latest_input": bool(latest_input and str(vis.get("frame_id", "")).rstrip("c")
                                                         == str(latest_input["frame_id"]).rstrip("c"))}

        # ---------------- accepted decision (kept until the next one is accepted)
        decision = None
        if acc is not None:
            own = assess if assess is not None and assess["request_id"] == acc["request_id"] else None
            marked = [r["object_id"] for r in (own or {}).get("rows", []) if r["value"] == "present"]
            push = acc.get("push")
            if push:
                title = f"Push {push['object_id']} {_dir(push['direction'])} {_fmt_dist(push['distance_m'])} to clear the route."
                avoid = f"Avoid {', '.join(marked)}." if marked else ""
            elif acc["decision"] == "finish":
                title, avoid = "Finish: the planner reports the task done.", ""
            elif acc.get("steps"):
                ph = [decision_phrase(s["skill"], s["args"]) for s in acc["steps"][:2]]
                ph = [ph[0]] + [x[0].lower() + x[1:] for x in ph[1:]]
                title, avoid = ", then ".join(ph) + ("." if len(acc["steps"]) <= 2 else ", then \u2026"), ""
            else:
                title, avoid = {"continue": "Continue the current plan.", "retry": "Retry the failed step.",
                                "skip": "Skip the failed step.", "ask_operator": "Ask the operator.",
                                "abort": "Abort the mission."}.get(acc["decision"], acc["decision"]), ""
            gk = None
            if guard is not None and (guard["step_id"] in acc_steps or guard.get("decision_seq") == acc["decision_seq"]):
                gk = guard
            if push and gk is None:
                check = "Action check: pending (not dispatched yet)"
            elif gk is not None:
                check = "Action check: passed" if gk["result"] == "passed" else f"Action check: blocked ({str(gk['reason'])[:50]})"
            else:
                check = "Validated against the task spec"
            facts = []
            for r in (own or {}).get("rows", []):
                facts.append(f"{r['object_id']} marking {r['value']}")
            decision = {"decision_seq": acc["decision_seq"], "request_id": acc["request_id"], "call": acc["call"],
                        "decision": acc["decision"], "event_type": acc.get("event_type"), "title": title, "avoid": avoid,
                        "basis": ("VLM assessment: " + "; ".join(facts) + ".") if facts else
                                 ("In reply to: " + EVENT_LABEL.get(acc.get("event_type"), acc.get("event_type") or "new task") + "."),
                        "action_check": check, "input_frame_ids": [f["frame_id"] for f in acc.get("input_frames") or []],
                        "accepted_at_sim_s": acc["t_sim_accepted"], "requested_at_sim_s": acc["t_sim_request"],
                        "api_s": acc.get("api_s"), "is_previous": req is not None,
                        "pending_request_id": req["id"] if req is not None else None}

        # ---------------- task progress (rules on recorded state; see docs/presentation/README.md)
        progress = self._progress(agent, goal, req, ver, busy, run, rep, prelude, closed)

        # ---------------- scene strip
        if closed:
            s_title = "Task verified" if exe["status"] == "completed" else "Task ended without verification"
            s_sub = "Online check: ball in its own bin" if exe["status"] == "completed" else str(done_reason)
            s_kind = "Result"
        elif busy and skill["tone"] == "amber":
            s_kind, s_title, s_sub = "Pause reason", skill["label"] + " \u2014 " + skill["detail"].split(":")[0], "Local observation; the VLM is not involved"
        elif busy:
            s_kind, s_title = "Current action", step_phrase(run.skill, run.args)
            s_sub = "Scenario setup (prelude)" if prelude else (f"From accepted decision #{acc['request_id']}" if running_from_acc and acc else "")
        elif req is not None:
            s_kind, s_title = "Pause reason", "Waiting for the VLM planner"
            s_sub = vlm["detail"].split(" \u00b7 ")[1] if " \u00b7 " in vlm["detail"] else ""
        else:
            s_kind, s_title, s_sub = "Current action", exe["label"], exe["detail"]

        snap = {
            "schema_version": SCHEMA, "source": self.source, "run_id": self.run_id, "snapshot_sequence": self.seq,
            "sim_time_s": round(now, 2), "wall_time": round(time.time(), 3), "monotonic": round(time.monotonic(), 3),
            "state_version": agent._state_version, "task_version": agent.task_version,
            "task_revision": agent.plan.revision, "mode": agent.mode.value,
            "telemetry": {"status": "ok"},
            "task": {"goal": info.get("goal_en") or (agent.instruction or "").split("\n")[0],
                     "constraint": info.get("constraint_en") or (f"Do not push crates marked: {agent.spec.no_push_marker}"
                                                                 if agent.spec and agent.spec.no_push_marker else ""),
                     "progress": progress, "online_verification_status": (ver or {}).get("status"),
                     "terminal": bool(closed), "closed_at_sim_s": (mc or {}).get("t_sim") if closed else None,
                     "prelude": prelude},
            "layers": [dict(vlm, name="VLM Planner", role="Reason & replan"),
                       dict(exe, name="Executive", role="Validate & dispatch"),
                       dict(skill, name="Skill-Level Agent", role="Execute & recover"),
                       dict(ctrl, name="Primitives & Controllers", role="Motion & actuation")],
            "wires": [w0, w1, w2], "focus": focus,
            "scene": {"kind": s_kind, "title": s_title, "subtitle": s_sub},
            "vlm_input": latest_input, "assessment": assess, "decision": decision,
            "active_request": None if meta is None else {k: meta.get(k) for k in
                                                         ("request_id", "call", "event_type", "failure_reason", "status",
                                                          "t_sim_start", "wall_start")},
            "perception": {"mode": agent.perception_mode,
                           "label": "ideal-local \u00b7 simulation-assisted local sensing" if agent.perception_mode == "ideal-local"
                           else "oracle \u00b7 full simulator state"},
            "provenance": {"operator_replies": "scripted" if info.get("scripted_operator") and agent.stats.get("operator_msgs")
                           else ("none" if not agent.stats.get("operator_msgs") else "human"),
                           "playback": playback_label, "scenario": info.get("scenario"),
                           "decision_log": getattr(agent.log, "path", None)},
            "recent_events": [dict(e) for e in list(agent.events)[-6:]],
        }
        return json.loads(json.dumps(snap, default=str))     # plain, detached copy

    @staticmethod
    def _progress(agent, goal, req, ver, busy, run, rep, prelude, closed) -> List[Dict]:
        tr = agent.ws.tracks.get(goal) if (agent.ws is not None and goal) else None
        # Locate
        if prelude or agent.spec is None:
            loc = ("pending", "Setup")
        elif goal is None:
            loc = ("active", "Searching")
        elif tr is not None and tr.loc_status == "not_confirmed":
            loc = ("active", f"{goal} not at last position")
        else:
            loc = ("done", f"{goal} located")
        reps = list(agent.reports)
        pushes = [r for r in reps if r.skill == "push_object" and r.ok]
        blocked = [r for r in reps if r.failure_reason == "unreachable" and r.args.get("object_id") == goal]
        # Clear route
        if busy and run.skill == "push_object":
            clr = ("active", f"Pushing {run.args.get('object_id')}")
        elif pushes and (not blocked or pushes[-1].t_end > blocked[-1].t_end):
            clr = ("done", f"Cleared ({pushes[-1].args.get('object_id')} moved)")
        elif blocked:
            clr = ("waiting", "Route blocked")
        elif busy and agent.pause_now and agent.pause_now.get("reason") in ("observed_motion_risk", "awaiting_fresh_stability_evidence"):
            clr = ("waiting", "Obstacle observed")
        elif goal in agent.verified_in_bin:
            clr = ("done", "Not needed")
        else:
            clr = ("pending", "\u2014")
        # Collect
        if goal in agent.verified_in_bin:
            col = ("done", f"{goal} in bin")
        elif busy and run.args.get("object_id") == goal and run.skill in ("navigate_to_object", "pick_object", "place_in_bin") \
                and loc[0] == "done" and not (clr[0] == "waiting"):
            col = ("active", SKILL_STATUS[run.skill])
        else:
            col = ("pending", "\u2014")
        # Verify
        st = (ver or {}).get("status")
        if closed and st in ("goals_verified", "already_satisfied"):
            vf = ("done", "Verified online")
        elif closed and st is not None:
            vf = ("failed", st.replace("_", " "))
        elif st is not None:
            vf = ("waiting", "Re-checking")
        elif req is not None and req["kind"] == "completion":
            vf = ("waiting", "Awaiting confirmation")
        else:
            vf = ("pending", "\u2014")
        return [{"id": i, "label": lab, "state": s, "status": txt} for (i, lab), (s, txt) in
                zip((("locate", "Locate"), ("clear_route", "Clear route"), ("collect", "Collect"), ("verify", "Verify")),
                    (loc, clr, col, vf))]
