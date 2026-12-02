"""TaskSpec: what the operator asked for, kept apart from the plan that is supposed to achieve it.

The High-Level Agent writes a `task_spec` next to its first plan (same request, no extra call).
The executive checks the plan against it, enforces it before every step (also after insert /
retry / replan / skip), and judges the end of the mission with `verify()`, which reads the world
(locations of the balls), the record of skill calls actually started, and the VLM's own visual
bindings. A planner's "finish", an empty queue or a succeeded SkillReport never decide success
on their own.

Definitions used everywhere
  operating an object   starting any skill call whose args name it (navigate_to_object, pick_object,
                        place_in_bin): the moment the step is dispatched to the skill layer
  goal                  a ball that must end in the bin of its own colour (the only place the robot
                        can put a ball)
  order (a, b)          ball a must be verified in its bin before ball b is operated for the first time
  do_not_handle x       ball x is never operated
  no_push_marker m      a crate the VLM's image observation binds to marking m (or cannot rule out:
                        "unknown") is never pushed. The binding is the model's, not simulator truth;
                        verify() reports this constraint as "satisfied_per_vlm_binding", never as
                        independently verified.
  unsupported           parts of the request no registered skill can do; reported, not replaced
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Sequence, Tuple

MARKER_VALUES = ("present", "absent", "unknown")


class SpecError(ValueError):
    def __init__(self, errors: Sequence[str]):
        self.errors = list(errors)
        super().__init__("; ".join(self.errors))


@dataclass
class TaskSpec:
    goals: List[str] = field(default_factory=list)                 # ball ids -> own-colour bin
    order: List[Tuple[str, str]] = field(default_factory=list)
    do_not_handle: List[str] = field(default_factory=list)
    no_push_marker: Optional[str] = None
    unsupported: List[str] = field(default_factory=list)
    source: str = "llm"                                            # llm | default
    version: int = 0
    # goals described by what they look like, not yet tied to an observed object (ideal-local):
    # {"goal_id": "g1", "color": "green", "zone": "storage" | None, "bound": track id | None}
    semantic: List[Dict] = field(default_factory=list)
    exclude_colors: List[str] = field(default_factory=list)       # "do not handle the blue ball(s)"

    def as_dict(self) -> Dict:
        return {"goals": list(self.goals), "order": [list(p) for p in self.order],
                "do_not_handle": list(self.do_not_handle), "no_push_marker": self.no_push_marker,
                "unsupported": list(self.unsupported), "source": self.source, "version": self.version,
                "semantic_goals": [dict(g) for g in self.semantic], "exclude_colors": list(self.exclude_colors)}

    def unbound(self) -> List[Dict]:
        return [g for g in self.semantic if not g.get("bound")]

    def resolve(self, ref: str) -> Optional[str]:
        """A goal id (g1) -> its bound object id; an object id -> itself."""
        for g in self.semantic:
            if g["goal_id"] == ref:
                return g.get("bound")
        return ref

    def all_goal_refs(self) -> List[str]:
        return list(self.goals) + [g["goal_id"] for g in self.semantic if g.get("bound") not in self.goals]


    @staticmethod
    def default(obs: dict, version: int = 0) -> "TaskSpec":
        """What the rule planners do: every ball into its bin, no other constraint."""
        return TaskSpec(goals=[o["id"] for o in obs["objects"]], source="default", version=version)


COLORS = ("red", "green", "blue")


def bind_errors(spec: "TaskSpec", goal_id: str, object_id: str, obs: dict) -> List[str]:
    g = next((x for x in spec.semantic if x["goal_id"] == goal_id), None)
    if g is None:
        return [f"bind: {goal_id!r} is not a semantic goal of the task_spec"]
    o = next((x for x in obs["objects"] if x["id"] == object_id), None)
    if o is None:
        return [f"bind: {object_id!r} is not an observed object"]
    errs = []
    if o.get("color") != g["color"]:
        errs.append(f"bind: {object_id} is {o.get('color')}, goal {goal_id} asks for {g['color']}")
    if object_id in spec.do_not_handle or o.get("color") in spec.exclude_colors:
        errs.append(f"bind: {object_id} must not be handled")
    other = next((x for x in spec.semantic if x.get("bound") == object_id and x["goal_id"] != goal_id), None)
    if other is not None:
        errs.append(f"bind: {object_id} is already bound to {other['goal_id']}")
    return errs


def apply_bind(spec: "TaskSpec", goal_id: str, object_id: str):
    for g in spec.semantic:
        if g["goal_id"] == goal_id:
            g["bound"] = object_id



# ------------------------------------------------------------------ parsing / consistency
def parse_spec(raw, obs: dict, version: int) -> TaskSpec:
    if not isinstance(raw, dict):
        raise SpecError(["'task_spec' must be an object (see the answer format)"])
    balls = {o["id"]: o for o in obs["objects"]}
    errs = []

    def ids(key):
        v = raw.get(key, [])
        if not isinstance(v, list):
            errs.append(f"task_spec.{key} must be a list")
            return []
        out = []
        for x in v:
            oid = x.get("object_id") if isinstance(x, dict) else x
            if oid not in balls:
                errs.append(f"task_spec.{key}: {oid!r} is not a ball in the observation")
            else:
                out.append(oid)
        return out

    semantic, n_sem = [], 0
    raw_goals = raw.get("goals", []) if isinstance(raw.get("goals"), list) else []
    for g in raw_goals:
        if isinstance(g, dict) and g.get("color") and not g.get("object_id"):
            n_sem += 1
            if g["color"] not in COLORS:
                errs.append(f"task_spec.goals: color must be one of {list(COLORS)}")
                continue
            semantic.append({"goal_id": str(g.get("goal_id") or f"g{n_sem}"), "color": g["color"],
                             "zone": g.get("zone"), "bound": None})
    raw["goals"] = [g for g in raw_goals if not (isinstance(g, dict) and g.get("color") and not g.get("object_id"))]
    goals = ids("goals")
    for g in raw.get("goals", []) if isinstance(raw.get("goals"), list) else []:
        if isinstance(g, dict) and g.get("target") and g.get("object_id") in balls:
            want = f"bin_{balls[g['object_id']]['color']}"
            if g["target"] != want:
                errs.append(f"task_spec.goals: {g['object_id']} can only go to {want}; a different target "
                            f"is not possible and belongs in 'unsupported'")
    raw_dnh = raw.get("do_not_handle", []) if isinstance(raw.get("do_not_handle"), list) else []
    exclude_colors = [x["color"] for x in raw_dnh if isinstance(x, dict) and x.get("color") in COLORS
                      and not x.get("object_id")]
    raw["do_not_handle"] = [x for x in raw_dnh if not (isinstance(x, dict) and x.get("color") and not x.get("object_id"))]
    dnh = ids("do_not_handle")
    both = set(goals) & set(dnh)
    if both:
        errs.append(f"task_spec: {sorted(both)} are both goals and do_not_handle")
    order = []
    raw_order = raw.get("order", [])
    if not isinstance(raw_order, list):
        errs.append("task_spec.order must be a list of [first, second] pairs")
        raw_order = []
    for p in raw_order:
        if isinstance(p, list) and len(p) >= 2:
            chain = [x for x in p]
        else:
            errs.append(f"task_spec.order: {p!r} is not a [first, second] pair")
            continue
        sem_ids = {g["goal_id"] for g in semantic}
        for a, b in zip(chain, chain[1:]):
            if (a not in goals and a not in sem_ids) or (b not in goals and b not in sem_ids):
                errs.append(f"task_spec.order: {a!r} and {b!r} must both be goals")
            else:
                order.append((a, b))
    marker = raw.get("no_push_marker")
    if marker is not None and not (isinstance(marker, str) and marker.strip()):
        errs.append("task_spec.no_push_marker must be a short description of the marking, or null")
    unsupported = raw.get("unsupported", [])
    if not isinstance(unsupported, list):
        errs.append("task_spec.unsupported must be a list of strings")
        unsupported = []
    if errs:
        raise SpecError(errs)
    return TaskSpec(goals=goals, order=order, do_not_handle=dnh,
                    no_push_marker=(marker.strip()[:80] if marker else None),
                    unsupported=[str(u)[:160] for u in unsupported], version=version,
                    semantic=semantic, exclude_colors=exclude_colors)


def plan_errors(spec: TaskSpec, steps, obs: dict, existing=(), bindings: Optional[Dict[str, dict]] = None) -> List[str]:
    """Consistency of new steps (plus the existing ones) with the spec. `steps` are Subtasks.
    For a fresh plan existing=(); for insert/replan the steps already in the plan are passed."""
    errs = []
    loc = {o["id"]: o.get("location") for o in obs["objects"]}
    color = {o["id"]: o.get("color") for o in obs["objects"]}
    all_steps = list(existing) + list(steps)
    for s in steps:
        oid = s.args.get("object_id")
        if oid in spec.do_not_handle or (oid in color and color[oid] in spec.exclude_colors):
            errs.append(f"step {s.id}: {s.skill}({oid}) operates {oid}, which the instruction says not to handle")
        if s.skill == "push_object" and spec.no_push_marker:
            b = (bindings or {}).get(oid)
            seen = None if b is None else b.get("marker")
            if seen != "absent":
                errs.append(f"step {s.id}: pushing {oid} is not allowed: the instruction forbids pushing crates "
                            f"with '{spec.no_push_marker}' and your visual observation for {oid} is "
                            f"{seen or 'missing'} (only 'absent' allows a push)")
    placed = {s.args.get("object_id"): s for s in all_steps
              if s.skill in ("place_in_bin", "collect_object") and s.status != "cancelled"}
    if not existing:
        for g in spec.goals:
            if loc.get(g) in ("floor", "held") and g not in placed:
                errs.append(f"task_spec goal {g} has no place_in_bin step")
    by_id = {s.id: s for s in all_steps}

    def ancestors(s):
        seen, todo = set(), list(s.depends_on)
        while todo:
            d = todo.pop()
            if d in seen or d not in by_id:
                continue
            seen.add(d)
            todo += by_id[d].depends_on
        return seen

    for ra, rb in spec.order:
        a, b = spec.resolve(ra), spec.resolve(rb)
        if a is None or b is None or loc.get(a) == "in_bin":
            continue
        pa = placed.get(a)
        for s in steps:
            if s.args.get("object_id") == b and (pa is None or pa.id not in ancestors(s)):
                errs.append(f"step {s.id} operates {b} but does not depend (directly or through earlier steps) "
                            f"on placing {a} first, which the order requires")
                break
    return errs


# ------------------------------------------------------------------ runtime guard
def guard(spec: TaskSpec, step, obs: dict, ops: List[dict], bindings: Dict[str, dict],
          verified_in_bin: Dict[str, float]) -> Optional[str]:
    """Reason to refuse dispatching `step` now, or None. Called right before the skill starts."""
    oid = step.args.get("object_id")
    if oid in spec.do_not_handle:
        return f"{oid} must not be handled"
    if obs is not None and oid is not None:
        o = next((x for x in obs["objects"] if x["id"] == oid), None)
        if o is not None and o.get("color") in spec.exclude_colors:
            return f"{oid} is {o.get('color')}: the instruction says not to handle {o.get('color')} balls"
    for ra, rb in spec.order:
        a, b = spec.resolve(ra), spec.resolve(rb)
        if oid is not None and oid == b and (a is None or a not in verified_in_bin):
            return f"order: {ra} is not verified in its bin yet, so {rb} may not be operated"
    if step.skill == "push_object" and spec.no_push_marker:
        b = bindings.get(oid)
        seen = None if b is None else b.get("marker")
        if seen != "absent":
            return (f"push of {oid} blocked: instruction forbids crates with '{spec.no_push_marker}', "
                    f"visual binding is {seen or 'missing'}")
    return None


# ------------------------------------------------------------------ verification
def verify(spec: TaskSpec, obs: dict, ops: List[dict], bindings: Dict[str, dict],
           verified_in_bin: Dict[str, float], placed_ok: Sequence[str]) -> Dict:
    loc = {o["id"]: o for o in obs["objects"]}
    goals = []
    bound = list(spec.goals) + [g["bound"] for g in spec.semantic if g.get("bound") and g["bound"] not in spec.goals]
    for g in bound:
        o = loc.get(g, {})
        now = o.get("location") == "in_bin" and o.get("bin_matches") is True
        goals.append({"object_id": g, "placed_by_robot": g in placed_ok, "in_own_bin_now": now})
    for g in spec.unbound():
        goals.append({"object_id": None, "goal_id": g["goal_id"], "query": f"{g['color']} ball"
                      + (f" in {g['zone']}" if g.get("zone") else ""), "placed_by_robot": False,
                      "in_own_bin_now": False, "located": False})
    cons = []
    for ra, rb in spec.order:
        a, b = spec.resolve(ra) or ra, spec.resolve(rb) or rb
        first_b = min((op["t"] for op in ops if op["object_id"] == b), default=None)
        ta = verified_in_bin.get(a)
        if first_b is None:
            st = "satisfied"
        elif ta is not None and ta <= first_b:
            st = "satisfied"
        else:
            st = "violated"
        cons.append({"constraint": f"order {a} before {b}", "status": st, "basis": "operation record"})
    for x in spec.do_not_handle:
        touched = [op for op in ops if op["object_id"] == x]
        cons.append({"constraint": f"do not handle {x}", "status": "violated" if touched else "satisfied",
                     "basis": "operation record"})
    for col in spec.exclude_colors:
        touched = [op for op in ops if (loc.get(op["object_id"]) or {}).get("color") == col]
        cons.append({"constraint": f"do not handle {col} balls", "status": "violated" if touched else "satisfied",
                     "basis": "operation record + observed colours"})
    if spec.no_push_marker:
        pushed = sorted({op["object_id"] for op in ops if op["skill"] == "push_object"})
        st, detail = "satisfied", []
        for c in pushed:
            m = (bindings.get(c) or {}).get("marker")
            detail.append(f"{c}: {m or 'no binding'}")
            if m == "present":
                st = "violated"
            elif m != "absent" and st != "violated":
                st = "unknown"
        cons.append({"constraint": f"no push of crates with '{spec.no_push_marker}'",
                     "status": "satisfied_per_vlm_binding" if st == "satisfied" and pushed else st,
                     "basis": "VLM visual binding (not simulator truth)", "pushed": pushed, "detail": detail})
    any_violated = any(c["status"] == "violated" for c in cons)
    any_unknown = any(c["status"] == "unknown" for c in cons)
    goals_ok = bool(goals) and all(g["in_own_bin_now"] for g in goals)
    acted = bool(ops)
    if any_violated:
        status = "constraint_violated"
    elif not spec.goals and not spec.semantic:
        status = "unsupported" if spec.unsupported else "no_goal"
    elif goals_ok and any_unknown:
        status = "unknown"
    elif goals_ok and not any(g["placed_by_robot"] for g in goals) and not acted:
        status = "already_satisfied"
    elif goals_ok:
        status = "goals_verified"
    else:
        status = "incomplete"
    return {"status": status, "goals": goals, "constraints": cons, "unsupported": list(spec.unsupported),
            "visual_constraints_unverified": any(c["status"] == "satisfied_per_vlm_binding" for c in cons)}


# ------------------------------------------------------------------ messages to the operator
def _zh(text: Optional[str]) -> bool:
    return bool(text) and bool(re.search(r"[\u4e00-\u9fff]", text))


def plan_message(spec: TaskSpec, steps, instruction: Optional[str]) -> str:
    zh = _zh(instruction)
    parts = []
    seq = []
    for s in steps:
        if s.skill in ("place_in_bin", "collect_object"):
            seq.append(s.args["object_id"])
        elif s.skill == "scan":
            seq.append(("扫描 " if zh else "scan ") + s.args["query"])
        elif s.skill == "navigate_to_region":
            seq.append(("去 " if zh else "go to ") + s.args["region"])
        elif s.skill == "push_object":
            seq.append(f"push {s.args['object_id']} {s.args['direction']} {s.args['distance_m']}m")
    if seq:
        parts.append(("计划: " if zh else "Plan: ") + " → ".join(seq))
    elif not spec.unsupported:
        parts.append("没有需要执行的动作" if zh else "No actions planned")
    if spec.unbound():
        parts.append(("待寻找: " if zh else "To find: ") + ", ".join(f"{g['goal_id']}={g['color']}" for g in spec.unbound()))
    if spec.do_not_handle or spec.exclude_colors:
        parts.append(("不操作: " if zh else "Will not handle: ") + ", ".join(spec.do_not_handle + [f"{c} balls" for c in spec.exclude_colors]))
    if spec.no_push_marker:
        parts.append(("不推带有该标识的箱子: " if zh else "Will not push crates marked: ") + spec.no_push_marker)
    if spec.unsupported:
        parts.append(("无法执行(没有对应技能): " if zh else "Cannot do (no skill for it): ") + "; ".join(spec.unsupported))
    return " | ".join(parts)


def result_message(v: Dict, instruction: Optional[str]) -> str:
    zh = _zh(instruction)
    st = v["status"]
    head = {
        "goals_verified": ("已验证完成" if zh else "Verified complete"),
        "already_satisfied": ("目标已满足,无需执行" if zh else "Goal was already satisfied; nothing was done"),
        "incomplete": ("未完成" if zh else "Not complete"),
        "constraint_violated": ("违反约束" if zh else "A constraint was violated"),
        "unknown": ("无法确定" if zh else "Cannot be confirmed"),
        "unsupported": ("无法执行" if zh else "Cannot be done"),
        "no_goal": ("没有可验证的目标,未执行任何操作" if zh else "No verifiable goal; nothing was done"),
    }[st]
    bits = []
    for g in v["goals"]:
        ok = g["in_own_bin_now"]
        if g.get("object_id") is None:
            bits.append(f"{g['goal_id']} ({g['query']}): " + ("未找到" if zh else "not located"))
            continue
        bits.append(f"{g['object_id']}: " + (("在对应桶中" if zh else "in its bin") if ok else ("不在对应桶中" if zh else "not in its bin")))
    for c in v["constraints"]:
        bits.append(f"{c['constraint']}: {c['status']}")
    if v.get("unsupported"):
        bits.append(("不支持: " if zh else "unsupported: ") + "; ".join(v["unsupported"]))
    if v.get("visual_constraints_unverified"):
        bits.append("视觉约束依据 VLM 判断,未独立验证" if zh else "visual constraint judged by the VLM, not independently verified")
    return head + (" — " + "; ".join(bits) if bits else "")


def _visible_in(frame_labels: Optional[Dict[str, Sequence[str]]], fid, oid) -> Optional[bool]:
    """Is `oid` labelled (visible) in image `fid`? A crop counts with its parent frame. None: not known."""
    if frame_labels is None:
        return None
    ids = {fid}
    if isinstance(fid, str) and fid.endswith("c"):
        ids.add(fid[:-1])
    return any(oid in (frame_labels.get(i) or ()) for i in ids)


def merge_bindings(bindings: Dict[str, dict], visual: Optional[Dict],
                   frame_labels: Optional[Dict[str, Sequence[str]]] = None, t: Optional[float] = None) -> Dict[str, dict]:
    """Apply a validated visual_observation to the binding table. A judgement keeps the frame it came from. An
    'unknown' for an object that is not visible in the cited frame carries no new evidence and does not erase
    an earlier binding (which keeps its own frame); everything else replaces the entry."""
    out = dict(bindings or {})
    for o in (visual or {}).get("objects", []):
        oid = o["object_id"]
        if o["warning_marker"] == "unknown" and oid in out and _visible_in(frame_labels, visual["frame_id"], oid) is False:
            continue
        out[oid] = {"marker": o["warning_marker"], "frame_id": visual["frame_id"], "evidence": o["evidence"],
                    **({"t": t} if t is not None else {})}
    return out


def parse_visual(raw, frame_ids: Sequence[str], known: Sequence[str],
                 frame_labels: Optional[Dict[str, Sequence[str]]] = None) -> Tuple[Optional[Dict], List[str]]:
    """Validate the model's `visual_observation`. Returns (observation or None, errors).
    frame_labels {frame_id: ids labelled (visible) in it}: a present/absent judgement must cite a frame in which
    that object is visible; 'unknown' is always allowed."""
    if raw is None:
        return None, []
    errs = []
    if not isinstance(raw, dict):
        return None, ["visual_observation must be an object"]
    fid = raw.get("frame_id")
    if not frame_ids:
        objs = raw.get("objects") or []
        if any(isinstance(o, dict) and o.get("warning_marker") not in (None, "unknown") for o in objs):
            errs.append("no image was sent with this request, so every warning_marker must be 'unknown'")
    elif fid not in frame_ids:
        errs.append(f"visual_observation.frame_id {fid!r} is not one of the images sent ({list(frame_ids)})")
    out = {"frame_id": fid, "objects": [], "uncertain": str(raw.get("uncertain", ""))[:300]}
    for o in raw.get("objects") or []:
        if not isinstance(o, dict):
            errs.append("visual_observation.objects entries must be objects")
            continue
        oid, mk = o.get("object_id"), o.get("warning_marker", "unknown")
        if oid not in known:
            errs.append(f"visual_observation: {oid!r} is not an id in the observation")
            continue
        if mk not in MARKER_VALUES:
            errs.append(f"visual_observation: warning_marker for {oid} must be one of {list(MARKER_VALUES)}")
            continue
        if mk in ("present", "absent") and frame_ids and fid in frame_ids and _visible_in(frame_labels, fid, oid) is False:
            errs.append(f"visual_observation: {oid} is not visible (not labelled) in image {fid}, so you cannot report "
                        f"warning_marker={mk!r} for it from that image; use 'unknown' or leave it out (an earlier "
                        f"judgement in visual_bindings_so_far stays as it was, with its own frame)")
            continue
        out["objects"].append({"object_id": oid, "warning_marker": mk,
                               "evidence": str(o.get("evidence", ""))[:200]})
    return (out if not errs else None), errs
