"""L1 task orchestrator.

Borrowed from HALO's orchestrator: a high-level decision maker that
runs far less often than the controllers, picks the next subtask from
a fixed repertoire, and decides whether to move on, retry or give up
after a failure. It never touches actuators.

Two decision points:
  next      -> pick_and_place(<target>) | finish
  recovery  -> retry | replan | back_off | defer | skip | abort

Requests are asynchronous and can overlap: submit() returns a request
id, poll(id) returns the decision once it is ready, discard(id) drops
it. The executive uses this to ask for the NEXT target while the
current task is still running (speculative requests), so the robot does
not have to stand still waiting for the model.

Backends:
  RuleBasedOrchestrator  deterministic, default, no dependencies
  LLMOrchestrator        OpenAI-compatible chat API, one worker thread
                         per request, optional camera frames, output
                         validated and replaced by the rule decision
                         when invalid or unavailable
"""

from __future__ import annotations

import base64
import json
import re
import threading
import time
import urllib.error
import urllib.parse
import urllib.request
from dataclasses import dataclass, field
from typing import Optional

NEXT_ACTIONS = ("pick_and_place", "finish")
RECOVERY_ACTIONS = ("retry", "replan", "back_off", "defer", "skip", "abort")


@dataclass
class FailureReport:
    skill: str
    target: Optional[str]
    reason: str
    attempts: int
    info: dict = field(default_factory=dict)

    def as_dict(self):
        return {"skill": self.skill, "target": self.target, "reason": self.reason,
                "attempts_on_target": self.attempts, "info": self.info}


@dataclass
class Decision:
    kind: str                      # "next" | "recovery"
    action: str
    target: Optional[str] = None
    reason: str = ""
    source: str = "rule"           # "rule" | "llm" | "rule-fallback" | "executive"
    latency_s: float = 0.0         # wall-clock time the backend took
    n_images: int = 0              # camera frames that went with the request
    speculative: bool = False      # answered while the previous task was running

    def describe(self):
        tgt = f"({self.target})" if self.target else ""
        return f"{self.action}{tgt} [{self.source}] {self.reason}".strip()


# =====================================================================
# Rule-based backend
# =====================================================================

class RuleBasedOrchestrator:
    name = "rule"
    MAX_ATTEMPTS = 3

    # (skill, reason) -> action.  "*" matches any reason of that skill.
    RECOVERY_TABLE = {
        ("navigate_to", "no_path"): "defer",       # try other balls first
        ("navigate_to", "start_blocked"): "back_off",
        ("back_off", "*"): "defer",
        ("navigate_to", "stuck"): "replan",
        ("navigate_to", "timeout"): "replan",
        ("navigate_to", "target_moved"): "replan",
        ("navigate_to", "target_lost"): "skip",
        ("grasp", "*"): "replan",                   # re-dock, ball may have shifted
        ("lift", "*"): "replan",
        ("deposit", "missed_bin"): "replan",        # ball is back on the floor
        ("deposit", "missed_bin_unreachable"): "skip",
        ("deposit", "*"): "replan",
    }

    supports_images = False
    speculative_ok = False        # instant, and "nearest" must use the live position
    instruction = None

    def __init__(self):
        self._results = {}
        self._next_id = 0

    # ---- async-shaped interface (rule decisions are immediate)
    def submit(self, kind, obs, failure=None, frames=None, speculative=False,
               context=None) -> int:
        self._next_id += 1
        self._results[self._next_id] = (
            self.decide_next(obs) if kind == "next"
            else self.decide_recovery(obs, failure))
        return self._next_id

    def poll(self, rid) -> Optional[Decision]:
        return self._results.pop(rid, None)

    def discard(self, rid) -> None:
        self._results.pop(rid, None)

    def pending(self) -> list:
        return []

    def status(self) -> dict:
        return {"name": self.name, "model": None, "busy": False, "inflight": [],
                "last_exchange": None, "vision": None}

    # ---- policies
    @staticmethod
    def candidates(obs):
        return [o for o in obs["objects"]
                if o["status"] == "pending" and o["location"] == "floor"]

    def decide_next(self, obs) -> Decision:
        cands = self.candidates(obs)
        if not cands:
            return Decision("next", "finish", reason="no pickable objects left")
        # Fewest failed attempts first, then nearest (legacy: nearest only).
        best = min(cands, key=lambda o: (o["attempts"], o["distance_m"] or 1e9))
        return Decision("next", "pick_and_place", best["name"],
                        reason=f"nearest pending, {best['distance_m']} m, "
                               f"attempts={best['attempts']}")

    def decide_recovery(self, obs, failure: FailureReport) -> Decision:
        if failure.attempts >= self.MAX_ATTEMPTS:
            return Decision("recovery", "skip", failure.target,
                            reason=f"attempt budget ({self.MAX_ATTEMPTS}) exhausted")
        reason = failure.reason
        if reason.startswith("precondition:"):
            detail = reason[len("precondition:"):]
            if detail.startswith("target_not_on_floor") or detail == "target_lost":
                return Decision("recovery", "skip", failure.target, reason=reason)
            return Decision("recovery", "replan", failure.target, reason=reason)
        action = (self.RECOVERY_TABLE.get((failure.skill, reason))
                  or self.RECOVERY_TABLE.get((failure.skill, "*"))
                  or "replan")
        return Decision("recovery", action, failure.target,
                        reason=f"{failure.skill} failed: {reason}")


# =====================================================================
# LLM backend
# =====================================================================

SYSTEM_PROMPT = """You are the task orchestrator of a mobile manipulator robot in a simulated arena.
The robot sorts coloured balls from the floor into matching coloured bins on its own back.
You only make high-level decisions. Low-level skills execute them and report back.

Skill repertoire (fixed; executed as one task "pick_and_place"):
  navigate_to(ball) -> grasp(ball) -> lift(ball) -> deposit(ball) -> home_arm

You are asked one of two questions:
1. decision "next": choose the next task.
   allowed actions: "pick_and_place" (needs "target", one of "candidates") or "finish".
   Choose "finish" ONLY when "candidates" is empty, or when the operator instruction says
   the remaining candidates must be left alone. With no instruction, every ball in
   "candidates" still has to be sorted, so never finish while the list is not empty.
2. decision "recovery": a skill failed; choose how to recover.
   "retry"  re-run the failed skill as-is
   "replan" restart the task from navigate_to for the same target
   "back_off" drive out of the obstacle clearance zone, then replan
              (use when navigate_to reports start_blocked)
   "defer"  put the target back in the queue and work on others first
   "skip"   give up on this target
   "abort"  stop the whole mission

Speculative requests: if "speculative" is true, the task named in "in_progress_task"
is running right now and is expected to succeed. Decide what to do AFTER it finishes.
That ball is not available and is NOT in "candidates". Distances are measured from where
the robot will be when that task ends. Every ball that is still in "candidates" must be
handled after it, so choose one of them; choose "finish" only if "candidates" is empty
(or the operator instruction excludes all of them).

Camera images (optional): when images follow the JSON, each one is labelled with its
camera. The JSON is authoritative for ball names, colours, positions and status. Images
are extra context, for example whether a ball sits next to an obstacle or the way ahead
is blocked. Shelves, workbenches, cabinets, lockers and crates of any colour are obstacles,
never targets. Balls are small spheres on the floor. If the JSON and an image disagree,
trust the JSON. Never name a ball that is not listed in "candidates".

Respect the operator instruction. If there is none, sort every ball.
Prefer nearby targets. Do not insist on a target that keeps failing.
Reply with ONE JSON object and nothing else:
{"action": "<action>", "target": "<ball name or null>", "reason": "<short reason>"}"""


@dataclass
class LLMConfig:
    base_url: str
    model: str
    api_key: Optional[str] = field(default=None, repr=False)   # never printed
    timeout_s: float = 30.0
    instruction: Optional[str] = None
    # Built by agent.factory from frankenbot.agent.config.resolve (CLI > env > file).


class HTTPStatusError(RuntimeError):
    def __init__(self, code):
        super().__init__(f"HTTP {code}")
        self.code = code


def _extract_json(text: str) -> dict:
    """Pull the first JSON object out of a model reply."""
    text = re.sub(r"<think>.*?</think>", "", text, flags=re.S)  # reasoning models
    start = text.find("{")
    end = text.rfind("}")
    if start < 0 or end <= start:
        raise ValueError("no JSON object in reply")
    obj = json.loads(text[start:end + 1])
    if not isinstance(obj, dict):
        raise ValueError("reply is not a JSON object")
    return obj


class LLMOrchestrator:
    name = "llm"
    supports_images = True
    speculative_ok = True
    MAX_INFLIGHT = 4

    @property
    def instruction(self):
        return self.config.instruction

    def __init__(self, config: LLMConfig, fallback: Optional[RuleBasedOrchestrator] = None):
        scheme = urllib.parse.urlparse(config.base_url).scheme
        if scheme not in ("http", "https"):
            raise ValueError(f"LLM base_url must be http(s), got {config.base_url!r}")
        self.config = config
        self.fallback = fallback or RuleBasedOrchestrator()
        self._lock = threading.Lock()
        self._reqs = {}                    # rid -> {kind, speculative, t0, result, discarded}
        self._next_id = 0
        self._last_exchange: Optional[dict] = None
        self._last_frames: list = []       # [(label, png bytes)] of the last exchange
        self.vision_enabled = True         # switched off if the model rejects images

    # ---- async interface
    def submit(self, kind, obs, failure=None, frames=None, speculative=False,
               context=None) -> int:
        with self._lock:
            self._next_id += 1
            rid = self._next_id
            self._reqs[rid] = {"kind": kind, "speculative": bool(speculative),
                               "t0": time.time(), "result": None, "discarded": False}
            inflight = sum(1 for r in self._reqs.values() if r["result"] is None)
        if inflight > self.MAX_INFLIGHT:
            print(f"[orchestrator] warning: {inflight} LLM requests in flight")
        threading.Thread(target=self._worker,
                         args=(rid, kind, obs, failure, list(frames or []),
                               bool(speculative), dict(context or {})),
                         name=f"LLMOrchestrator-{rid}", daemon=True).start()
        return rid

    def poll(self, rid) -> Optional[Decision]:
        with self._lock:
            r = self._reqs.get(rid)
            if r is None or r["result"] is None:
                return None
            del self._reqs[rid]
            return r["result"]

    def discard(self, rid) -> None:
        with self._lock:
            r = self._reqs.get(rid)
            if r is None:
                return
            if r["result"] is not None:
                del self._reqs[rid]
            else:
                r["discarded"] = True      # the worker drops it when it finishes

    def pending(self) -> list:
        now = time.time()
        with self._lock:
            return [{"id": rid, "kind": r["kind"], "speculative": r["speculative"],
                     "age_s": round(now - r["t0"], 1)}
                    for rid, r in self._reqs.items()
                    if r["result"] is None and not r["discarded"]]

    def status(self) -> dict:
        """Snapshot for the dashboard. Never contains the API key or image bytes."""
        inflight = self.pending()
        with self._lock:
            return {"name": self.name, "model": self.config.model,
                    "busy": bool(inflight), "inflight": inflight,
                    "last_exchange": self._last_exchange,
                    "vision": "on" if self.vision_enabled else "off (model rejected images)"}

    def last_frames(self) -> list:
        with self._lock:
            return list(self._last_frames)

    # ---- worker
    def _worker(self, rid, kind, obs, failure, frames, speculative, context):
        t0 = time.time()
        exchange = {
            "id": rid, "kind": kind, "speculative": speculative,
            "instruction": self.config.instruction,
            "candidates": [o["name"] for o in RuleBasedOrchestrator.candidates(obs)],
            "failure": failure.as_dict() if failure is not None else None,
            "images": [f.label for f in frames],
            "images_dropped": False,
            "raw_reply": None, "verdict": None,
        }
        sent = 0
        try:
            decision, sent = self._decide(kind, obs, failure, frames, speculative,
                                          context, exchange)
            exchange["verdict"] = "accepted"
        except Exception as e:   # network, parse, validation
            decision = (self.fallback.decide_next(obs) if kind == "next"
                        else self.fallback.decide_recovery(obs, failure))
            decision.source = "rule-fallback"
            decision.reason = f"LLM unavailable/invalid ({e}); {decision.reason}"
            exchange["verdict"] = f"rejected: {e}"[:200]
        decision.latency_s = round(time.time() - t0, 2)
        decision.n_images = sent
        decision.speculative = speculative
        exchange["latency_s"] = decision.latency_s
        exchange["final"] = {"action": decision.action, "target": decision.target,
                             "source": decision.source}
        with self._lock:
            self._last_exchange = exchange
            self._last_frames = [(f.label, f.png) for f in frames[:sent]] if sent else []
            r = self._reqs.get(rid)
            if r is None:
                return
            if r["discarded"]:
                del self._reqs[rid]
            else:
                r["result"] = decision

    # ---- LLM call + validation
    def _decide(self, kind, obs, failure, frames, speculative, context, exchange):
        cands = [o["name"] for o in RuleBasedOrchestrator.candidates(obs)]
        allowed = NEXT_ACTIONS if kind == "next" else RECOVERY_ACTIONS
        request = {
            "decision": kind,
            "speculative": speculative,
            "instruction": self.config.instruction,
            "allowed_actions": list(allowed),
            "candidates": cands,
            "failure": failure.as_dict() if failure is not None else None,
            "world": obs,
        }
        request.update(context)
        if frames and not self.vision_enabled:
            frames = []
        raw, sent = self._chat(json.dumps(request, ensure_ascii=False), frames, exchange)
        exchange["raw_reply"] = raw[:800]
        reply = _extract_json(raw)

        action = str(reply.get("action", "")).strip().lower()
        if action not in allowed:
            raise ValueError(f"action {action!r} not in {allowed}")
        target = reply.get("target")
        reason = str(reply.get("reason", ""))[:200]

        if kind == "next":
            if action == "pick_and_place":
                if target not in cands:
                    raise ValueError(f"target {target!r} is not a candidate")
            else:
                target = None
        else:
            target = failure.target   # recovery always refers to the failed task
        return Decision(kind, action, target, reason=reason, source="llm"), sent

    def _chat(self, text: str, frames, exchange):
        """Returns (reply text, number of images actually sent)."""
        try:
            return self._post(text, frames), len(frames)
        except HTTPStatusError as e:
            # A text-only model rejects image parts with 400. Retry once without
            # images and stop sending them for the rest of the session.
            if frames and e.code == 400:
                self.vision_enabled = False
                exchange["images_dropped"] = True
                print("[orchestrator] model rejected image input (HTTP 400); "
                      "continuing without images")
                return self._post(text, []), 0
            raise

    def _post(self, text: str, frames) -> str:
        if frames:
            content = [{"type": "text", "text": text}]
            for f in frames:
                b64 = base64.b64encode(f.png).decode("ascii")
                content.append({"type": "text", "text": f"image: {f.label}"})
                content.append({"type": "image_url",
                                "image_url": {"url": f"data:image/png;base64,{b64}"}})
        else:
            content = text
        body = {
            "model": self.config.model,
            "temperature": 0,
            "messages": [
                {"role": "system", "content": SYSTEM_PROMPT},
                {"role": "user", "content": content},
            ],
        }
        headers = {"Content-Type": "application/json"}
        if self.config.api_key:
            headers["Authorization"] = f"Bearer {self.config.api_key}"
        base = self.config.base_url.rstrip("/")
        # Accept either ".../v1" or the full ".../v1/chat/completions".
        if not base.endswith("/chat/completions"):
            base += "/chat/completions"
        req = urllib.request.Request(base, data=json.dumps(body).encode("utf-8"),
                                     headers=headers, method="POST")
        try:
            with urllib.request.urlopen(req, timeout=self.config.timeout_s) as resp:
                payload = json.loads(resp.read().decode("utf-8"))
        except urllib.error.HTTPError as e:
            raise HTTPStatusError(e.code) from None
        except urllib.error.URLError as e:
            raise RuntimeError(f"connection failed: {e.reason}") from None
        try:
            return payload["choices"][0]["message"]["content"] or ""
        except (KeyError, IndexError, TypeError):
            raise ValueError("unexpected response shape") from None
