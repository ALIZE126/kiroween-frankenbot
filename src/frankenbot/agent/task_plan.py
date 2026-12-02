"""Task plan: an ordered list of subtasks with explicit dependencies.

The high-level agent writes this; nothing here is a fixed template. A plan
is validated before it is accepted:

  * structure   ids are unique, depends_on only names earlier steps
  * registry    skill names exist, arguments are exactly the declared ones
  * grounding   object ids and region names exist in the observation
  * logic       the steps are run symbolically in order against the skills'
                preconditions and effects, so "pick before navigate" or
                "place something that is not held" is rejected with a message
                the LLM can use to repair the plan

Execution order is list order; a step starts only when everything it depends
on is done.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Sequence

from frankenbot.agent.skill_interface import (DIRECTIONS, PUSH_MAX_M, PUSH_MIN_M, SCAN_QUERIES, SKILL_SPECS, TURN_MAX_DEG,
                                    TURN_MIN_DEG, WAIT_MAX_S, WAIT_MIN_S, SymbolicFacts, evaluate_preconditions)

MAX_STEPS = 24
ID_RE = re.compile(r"^[A-Za-z0-9_\-]{1,24}$")

PENDING, RUNNING, DONE, FAILED, SKIPPED, CANCELLED = (
    "pending", "running", "done", "failed", "skipped", "cancelled")


@dataclass
class Subtask:
    id: str
    skill: str
    args: Dict[str, str]
    depends_on: List[str] = field(default_factory=list)
    why: str = ""
    status: str = PENDING
    attempts: int = 0
    note: str = ""
    parent: str = ""                    # id of the collect_object step this child belongs to
    outcome: str = ""                   # composite result code (collect_object only)

    def describe(self) -> str:
        a = ", ".join(f"{v}" for v in self.args.values())
        return f"{self.skill}({a})"

    def as_dict(self) -> Dict:
        out = {"id": self.id, "skill": self.skill, "args": dict(self.args),
               "depends_on": list(self.depends_on), "why": self.why,
               "status": self.status, "attempts": self.attempts, "note": self.note}
        if self.parent:
            out["parent"] = self.parent
        if self.outcome:
            out["outcome"] = self.outcome
        return out


class PlanError(ValueError):
    def __init__(self, errors: Sequence[str]):
        self.errors = list(errors)
        super().__init__("; ".join(self.errors))


@dataclass
class TaskPlan:
    steps: List[Subtask] = field(default_factory=list)
    revision: int = 0
    reply: str = ""

    # ---- queries
    def get(self, step_id: str) -> Optional[Subtask]:
        return next((s for s in self.steps if s.id == step_id), None)

    def remaining(self) -> List[Subtask]:
        return [s for s in self.steps if s.status in (PENDING, RUNNING)]

    def next_ready(self) -> Optional[Subtask]:
        """First pending step whose dependencies are all done."""
        for s in self.steps:
            if s.status == PENDING and all((self.get(d) is not None and self.get(d).status == DONE)
                                           for d in s.depends_on):
                return s
        return None

    def blocked(self) -> List[Subtask]:
        """Pending steps that can never start because a dependency failed or was skipped."""
        out = []
        for s in self.steps:
            if s.status != PENDING:
                continue
            for d in s.depends_on:
                dep = self.get(d)
                if dep is None or dep.status in (FAILED, SKIPPED, CANCELLED):
                    out.append(s)
                    break
        return out

    def is_finished(self) -> bool:
        return not self.remaining()

    def progress(self) -> Dict[str, int]:
        c = {k: 0 for k in (PENDING, RUNNING, DONE, FAILED, SKIPPED, CANCELLED)}
        for s in self.steps:
            c[s.status] += 1
        c["total"] = len(self.steps)
        return c

    def as_dict(self) -> Dict:
        return {"revision": self.revision, "reply": self.reply,
                "steps": [s.as_dict() for s in self.steps], "progress": self.progress()}

    def brief(self) -> List[Dict]:
        return [{"id": s.id, "do": s.describe(), "after": s.depends_on, "status": s.status,
                 **({"note": s.note} if s.note else {}), **({"part_of": s.parent} if s.parent else {}),
                 **({"outcome": s.outcome} if s.outcome else {})} for s in self.steps]

    # ---- edits (the executive applies validated decisions through these)
    def cancel_pending(self, note="cancelled"):
        for s in self.steps:
            if s.status == PENDING:
                s.status, s.note = CANCELLED, note

    def replace_pending(self, new_steps: List[Subtask]):
        """Replan: drop everything not started, append the new steps."""
        self.cancel_pending("replaced")
        self.steps.extend(new_steps)
        self.revision += 1

    def descendants(self, step_id: str) -> set:
        """Ids of every step that (transitively) depends on `step_id`."""
        out, changed = set(), True
        while changed:
            changed = False
            for s in self.steps:
                if s.id not in out and (step_id in s.depends_on or out & set(s.depends_on)):
                    out.add(s.id)
                    changed = True
        return out

    def insert_before(self, step_id: str, new_steps: List[Subtask]):
        """Insert steps ahead of `step_id`; that step (and anything after it) now waits for them.

        A new step may not depend on `step_id` or on anything downstream of it: that would be a
        cycle (the target waits for the new steps), so such references are dropped."""
        forbidden = {step_id} | self.descendants(step_id)
        for n in new_steps:
            n.depends_on = [d for d in n.depends_on if d not in forbidden]
        idx = next((i for i, s in enumerate(self.steps) if s.id == step_id), len(self.steps))
        self.steps[idx:idx] = new_steps
        last = new_steps[-1].id if new_steps else None
        if last:
            tgt = self.steps[idx + len(new_steps)] if idx + len(new_steps) < len(self.steps) else None
            if tgt is not None and last not in tgt.depends_on:
                tgt.depends_on.append(last)
        self.revision += 1


def _clean_id(x) -> str:
    return str(x).strip()


def parse_steps(raw_steps, *, facts: SymbolicFacts, known_ids: Sequence[str],
                existing_ids: Sequence[str] = (), max_steps: int = MAX_STEPS) -> List[Subtask]:
    """Validate the `steps` array of an LLM answer; return Subtasks or raise PlanError.

    facts        the world as it will be when the new steps start (advanced while checking)
    known_ids    object ids that exist (grounding)
    existing_ids ids already in the plan: new ids must not clash, depends_on may name them
    """
    if not isinstance(raw_steps, list):
        raise PlanError(["'steps' must be a list"])
    if len(raw_steps) > max_steps:
        raise PlanError([f"too many steps ({len(raw_steps)} > {max_steps})"])

    errors: List[str] = []
    seen = list(existing_ids)
    out: List[Subtask] = []
    for i, r in enumerate(raw_steps):
        if not isinstance(r, dict):
            errors.append(f"step {i + 1}: not an object")
            continue
        sid = _clean_id(r.get("id", ""))
        tag = f"step '{sid or i + 1}'"
        step_errors: List[str] = []

        if not ID_RE.match(sid):
            step_errors.append(f"{tag}: id must match [A-Za-z0-9_-]{{1,24}}")
        elif sid in seen:
            step_errors.append(f"{tag}: duplicate id")

        skill = r.get("skill")
        args = r.get("args", {})
        deps = r.get("depends_on", [])
        if skill not in SKILL_SPECS:
            step_errors.append(f"{tag}: unknown skill {skill!r}; registered: {sorted(SKILL_SPECS)}")
        elif not isinstance(args, dict):
            step_errors.append(f"{tag}: args must be an object")
        else:
            spec = SKILL_SPECS[skill]
            extra, missing = set(args) - set(spec.params), set(spec.params) - set(args)
            if extra:
                step_errors.append(f"{tag}: unexpected args {sorted(extra)} for {skill}")
            if missing:
                step_errors.append(f"{tag}: missing args {sorted(missing)} for {skill}")
            args = {k: str(v) for k, v in args.items() if k in spec.params}
            for k, kind in spec.params.items():
                if k not in args:
                    continue
                if kind == "object_id" and args[k] not in known_ids:
                    step_errors.append(f"{tag}: {args[k]!r} is not an object in the observation "
                                       f"(known: {list(known_ids)})")
                if kind == "seconds":
                    try:
                        sec = float(args[k])
                        if not WAIT_MIN_S <= sec <= WAIT_MAX_S:
                            raise ValueError
                        args[k] = f"{sec:g}"
                    except ValueError:
                        step_errors.append(f"{tag}: seconds must be a number from {WAIT_MIN_S:g} to {WAIT_MAX_S:g}")
                if kind == "crate_id" and facts.crate(args[k]) is None:
                    step_errors.append(f"{tag}: {args[k]!r} is not a movable crate in 'obstacles'")
                if kind == "direction" and args[k] not in DIRECTIONS:
                    step_errors.append(f"{tag}: direction must be one of {sorted(DIRECTIONS)}")
                if kind == "meters":
                    try:
                        m = float(args[k])
                        if not PUSH_MIN_M <= m <= PUSH_MAX_M:
                            raise ValueError
                        args[k] = f"{m:g}"
                    except ValueError:
                        step_errors.append(f"{tag}: distance_m must be a number from {PUSH_MIN_M:g} to {PUSH_MAX_M:g}")
                if kind == "query" and args[k].strip().lower() not in SCAN_QUERIES:
                    step_errors.append(f"{tag}: query must be one of {list(SCAN_QUERIES)}")
                if kind == "degrees":
                    try:
                        deg = float(args[k])
                        if not TURN_MIN_DEG <= deg <= TURN_MAX_DEG:
                            raise ValueError
                        args[k] = f"{deg:g}"
                    except ValueError:
                        step_errors.append(f"{tag}: max_turn_deg must be a number from {TURN_MIN_DEG:g} to {TURN_MAX_DEG:g}")
                if kind == "region" and args[k] not in facts.regions():
                    step_errors.append(f"{tag}: {args[k]!r} is not a region (known: {sorted(facts.regions())})")

        if not isinstance(deps, list):
            step_errors.append(f"{tag}: depends_on must be a list")
            deps = []
        deps = [_clean_id(d) for d in deps]
        for d in deps:
            if d not in seen:
                step_errors.append(f"{tag}: depends_on {d!r} is not an earlier step")

        if not step_errors:
            # symbolic run: preconditions must hold given everything before this step
            for p in evaluate_preconditions(skill, args, facts):
                if not p.satisfied:
                    step_errors.append(f"{tag}: precondition {p.name} is not satisfied at this point ({p.detail})")
        if not step_errors:
            facts.apply(skill, args)
            out.append(Subtask(id=sid, skill=skill, args=args, depends_on=deps,
                               why=str(r.get("why", ""))[:200]))
        errors.extend(step_errors)
        seen.append(sid)
    if errors:
        raise PlanError(errors)
    return out
