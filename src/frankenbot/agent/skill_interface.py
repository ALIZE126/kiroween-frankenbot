"""Structured contract between the High-Level Agent (LLM) and the Skill-Level Agent.

The high level may only call the skills registered here, with the parameter
kinds declared here. Each skill states its preconditions and effects as named
predicates, so the same text serves three jobs:

  * the prompt tells the LLM what each skill needs and does
  * a plan is checked symbolically (SymbolicFacts) before it is accepted
  * the skill layer evaluates the same predicates on the real robot state
    (agent/skill_agent.py) and reports which ones failed

SkillCall / SkillReport are the messages that cross the boundary.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, List, Optional, Protocol


# =====================================================================
# Messages
# =====================================================================

@dataclass
class SkillCall:
    """High level -> skill level."""
    id: str                     # subtask id in the plan, e.g. "s3"
    skill: str                  # registered skill name
    args: Dict[str, str]
    subgoal: str = ""           # what this call is meant to achieve, in words

    def describe(self) -> str:
        a = ", ".join(f"{k}={v}" for k, v in self.args.items())
        return f"{self.skill}({a})"


@dataclass
class PreconditionResult:
    name: str
    satisfied: bool
    detail: str = ""

    def as_dict(self):
        return {"name": self.name, "satisfied": self.satisfied, "detail": self.detail}


@dataclass
class SkillReport:
    """Skill level -> high level."""
    call_id: str
    skill: str
    args: Dict[str, str]
    subgoal: str
    preconditions: List[PreconditionResult] = field(default_factory=list)
    execution_status: str = "running"      # running | succeeded | failed | rejected
    observed_outcome: Dict = field(default_factory=dict)
    failure_reason: Optional[str] = None
    local_recoveries: List[Dict] = field(default_factory=list)
    sim_duration_s: float = 0.0
    t_start: float = 0.0
    t_end: float = 0.0
    failure_category: Optional[str] = None     # route_blocked | motion | grasp | push_dynamics | ...
    remaining_local_options: Optional[int] = None   # local recovery budget left when it gave up
    affected_subgoal: Optional[str] = None     # object whose subgoal this failure blocks

    @property
    def ok(self) -> bool:
        return self.execution_status == "succeeded"

    def as_dict(self) -> Dict:
        return {
            "call_id": self.call_id, "skill": self.skill, "args": dict(self.args),
            "subgoal": self.subgoal,
            "preconditions": [p.as_dict() for p in self.preconditions],
            "execution_status": self.execution_status,
            "observed_outcome": self.observed_outcome,
            "failure_reason": self.failure_reason,
            "local_recoveries": list(self.local_recoveries),
            "sim_duration_s": round(self.sim_duration_s, 2),
            "t_start": round(self.t_start, 2), "t_end": round(self.t_end, 2),
            "failure_category": self.failure_category, "remaining_local_options": self.remaining_local_options,
            "affected_subgoal": self.affected_subgoal,
        }

    def summary(self) -> Dict:
        """Compact form for prompts and logs."""
        out = {"call": f"{self.skill}({', '.join(self.args.values())})", "id": self.call_id,
               "status": self.execution_status}
        if self.failure_reason:
            out["failure_reason"] = self.failure_reason
            out["failure_category"] = self.failure_category
            out["local_options_left"] = self.remaining_local_options
        if self.observed_outcome:
            out["observed_outcome"] = self.observed_outcome
        if self.local_recoveries:
            out["local_recoveries"] = [f"{r.get('reason')}->{r.get('action')}:{r.get('result')}"
                                       for r in self.local_recoveries]
        unmet = [p.as_dict() for p in self.preconditions if not p.satisfied]
        if unmet:
            out["unmet_preconditions"] = unmet
        return out


# =====================================================================
# Facts and predicates
# =====================================================================

class Facts(Protocol):
    """What predicates may ask about the world. Real or symbolic."""
    def holding(self) -> Optional[str]: ...
    def docked_at(self) -> Optional[str]: ...
    def obj(self, object_id: str) -> Optional[dict]: ...      # {"location","reachable",...}
    def regions(self) -> set: ...
    def crate(self, crate_id: str) -> Optional[dict]: ...     # {"stacked": bool} for a movable crate


def _p_object_exists(f: Facts, a) -> PreconditionResult:
    ok = f.obj(a["object_id"]) is not None
    return PreconditionResult("object_exists", ok, "" if ok else f"unknown object {a['object_id']!r}")


def _p_object_on_floor(f: Facts, a) -> PreconditionResult:
    o = f.obj(a["object_id"])
    loc = None if o is None else o.get("location")
    return PreconditionResult("object_on_floor", loc == "floor", f"location is {loc}")


def _p_object_reachable(f: Facts, a) -> PreconditionResult:
    o = f.obj(a["object_id"])
    if o is None:
        return PreconditionResult("object_reachable", False, "unknown object")
    # after a planned wait the answer is unknown until the step actually starts
    ok = bool(o.get("reachable", True)) or bool(getattr(f, "assume_reachable", False))
    return PreconditionResult("object_reachable", ok,
                              "" if ok else f"no reachable docking spot (blocked_by={o.get('blocked_by')})")


def _p_hand_empty(f: Facts, a) -> PreconditionResult:
    h = f.holding()
    return PreconditionResult("hand_empty", h is None, "" if h is None else f"holding {h}")


def _p_docked_at(f: Facts, a) -> PreconditionResult:
    d = f.docked_at()
    return PreconditionResult("docked_at", d == a["object_id"], f"docked at {d}")


def _p_holding(f: Facts, a) -> PreconditionResult:
    h = f.holding()
    return PreconditionResult("holding", h == a["object_id"], f"holding {h}")


def _p_region_known(f: Facts, a) -> PreconditionResult:
    ok = a["region"] in f.regions()
    return PreconditionResult("region_known", ok, "" if ok else f"unknown region {a['region']!r}")


def _p_crate_exists(f: Facts, a) -> PreconditionResult:
    ok = f.crate(a["object_id"]) is not None
    return PreconditionResult("crate_exists", ok, "" if ok else f"{a['object_id']!r} is not a movable crate")


def _p_crate_unstacked(f: Facts, a) -> PreconditionResult:
    c = f.crate(a["object_id"])
    ok = c is not None and not c.get("stacked", False)
    return PreconditionResult("crate_unstacked", ok, "" if ok else "another crate is stacked on it; pushing would topple it")


def _p_crate_pushable(f: Facts, a) -> PreconditionResult:
    """Observed resting on the floor, at rest (fresh evidence), in a supported pose. Sources that do not
    report it (older observations) leave it to the other predicates."""
    c = f.crate(a["object_id"])
    ok = c is not None and c.get("pushable", True)
    why = "" if ok else (c or {}).get("not_pushable_because") or "not a pushable crate"
    return PreconditionResult("crate_pushable", ok, why)


def _p_turn_space(f: Facts, a) -> PreconditionResult:
    fn = getattr(f, "turn_space", None)
    ok = True if fn is None else bool(fn())
    return PreconditionResult("turn_space", ok, "" if ok else "a known obstacle is too close to turn in place (retreat first)")


PREDICATES = {
    "turn_space": _p_turn_space,
    "crate_exists": _p_crate_exists, "crate_unstacked": _p_crate_unstacked, "crate_pushable": _p_crate_pushable,
    "object_exists": _p_object_exists, "object_on_floor": _p_object_on_floor,
    "object_reachable": _p_object_reachable, "hand_empty": _p_hand_empty,
    "docked_at": _p_docked_at, "holding": _p_holding, "region_known": _p_region_known,
}


# =====================================================================
# Skill registry
# =====================================================================

@dataclass
class SkillSpec:
    name: str
    description: str
    params: Dict[str, str]              # parameter -> kind: "object_id" | "region"
    preconditions: List[str]            # predicate names (all must hold)
    effects: List[str]                  # human-readable, for the prompt

    def as_prompt(self) -> Dict:
        return {"skill": self.name, "args": self.params, "does": self.description,
                "requires": self.preconditions, "result": self.effects}


SKILL_SPECS: Dict[str, SkillSpec] = {s.name: s for s in (
    SkillSpec("navigate_to_object",
              "Drive next to a ball lying on the floor, close enough to pick it up. "
              "Plans a path around obstacles and may re-plan locally.",
              {"object_id": "object_id"},
              ["object_exists", "object_on_floor", "hand_empty", "object_reachable"],
              ["robot is docked beside the object"]),
    SkillSpec("pick_object",
              "Grasp the docked ball and lift it. Re-aligns and retries locally if the grasp misses.",
              {"object_id": "object_id"},
              ["object_exists", "docked_at", "hand_empty"],
              ["the object is held"]),
    SkillSpec("place_in_bin",
              "Swing the arm over the bin that matches the held ball's colour and release it, then stow the arm.",
              {"object_id": "object_id"},
              ["object_exists", "holding"],
              ["the object lies in its colour's bin and the hand is empty"]),
    SkillSpec("retreat",
              "Back away from nearby obstacles into free space.",
              {}, ["hand_empty"], ["robot is no longer docked"]),
    SkillSpec("navigate_to_region",
              "Drive to a named area of the room (see map.regions).",
              {"region": "region"},
              ["region_known", "hand_empty"],
              ["robot is at the region's anchor point, not docked"]),
    SkillSpec("wait",
              "Stand still for 1 to 30 seconds, then continue. Use it when an obstacle is expected to "
              "clear. Reachability is re-checked when the next step starts.",
              {"seconds": "seconds"}, [], ["time has passed"]),
    SkillSpec("push_object",
              "Push a movable crate (see 'obstacles') straight along a map axis with the chassis. The robot "
              "drives behind the crate, so that spot must be reachable. Use it to clear a crate that blocks "
              "a route. Not for balls; the arm is not used.",
              {"object_id": "crate_id", "direction": "direction", "distance_m": "meters"},
              ["crate_exists", "crate_unstacked", "crate_pushable", "hand_empty"],
              ["the crate has moved about distance_m along direction; robot is beside it, not docked"]),
    SkillSpec("scan",
              "Look around from where the robot stands: turn in place in 30 degree steps up to max_turn_deg "
              "(30-360), one camera frame per step, stop early once a ball of the queried colour is seen. "
              "query is a ball colour (red/green/blue) or 'any'. Needs room to turn. Reports what was seen; "
              "if nothing matches, another observation point (navigate_to_region) may be needed.",
              {"query": "query", "max_turn_deg": "degrees"},
              ["turn_space"],
              ["new observations of whatever the camera saw; nothing moves"]),
    SkillSpec("collect_object",
              "Composite: navigate_to_object -> pick_object -> place_in_bin for ONE observed ball, run by the "
              "executive as three ordinary steps with their own checks and local recovery. Finishes only when "
              "the bin sensor confirms the ball in its own colour's bin.",
              {"object_id": "object_id"},
              ["object_exists", "object_on_floor", "hand_empty", "object_reachable"],
              ["the object lies in its colour's bin and the hand is empty"]),
)}
SCAN_QUERIES = ("any", "red", "green", "blue")
TURN_MIN_DEG, TURN_MAX_DEG = 30.0, 360.0

WAIT_MIN_S, WAIT_MAX_S = 1.0, 30.0
PUSH_MIN_M, PUSH_MAX_M = 0.3, 1.5
DIRECTIONS = {"+x": (1.0, 0.0), "-x": (-1.0, 0.0), "+y": (0.0, 1.0), "-y": (0.0, -1.0)}


def evaluate_preconditions(skill: str, args: Dict, facts: Facts) -> List[PreconditionResult]:
    spec = SKILL_SPECS[skill]
    return [PREDICATES[name](facts, args) for name in spec.preconditions]


# =====================================================================
# Symbolic facts (for checking a plan before it runs)
# =====================================================================

class SymbolicFacts:
    """A mutable stand-in for the world, advanced by each step's declared effects."""

    def __init__(self, holding, docked_at, objects: Dict[str, dict], regions, crates=None):
        self._crates = {k: dict(v) for k, v in (crates or {}).items()}
        self._holding = holding
        self._docked = docked_at
        self._objects = {k: dict(v) for k, v in objects.items()}
        self._regions = set(regions)
        self.assume_reachable = False

    def holding(self):
        return self._holding

    def docked_at(self):
        return self._docked

    def obj(self, object_id):
        return self._objects.get(object_id)

    def regions(self):
        return self._regions

    def crate(self, crate_id):
        return self._crates.get(crate_id)

    def apply(self, skill: str, args: Dict):
        if skill == "navigate_to_object":
            self._docked = args["object_id"]
        elif skill == "pick_object":
            self._holding = args["object_id"]
            self._objects[args["object_id"]]["location"] = "held"
        elif skill in ("place_in_bin", "collect_object"):
            self._holding = None
            self._docked = None
            self._objects[args["object_id"]]["location"] = "in_bin"
        elif skill in ("retreat", "navigate_to_region"):
            self._docked = None
        elif skill == "wait":
            self.assume_reachable = True
        elif skill == "push_object":
            self._docked = None
            self.assume_reachable = True        # the route may be open now
