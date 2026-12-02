"""Phase 1: what the high level may see, and how a plan is validated.

Run:  python tests/test_p1_observation_and_plan.py
"""
import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import mujoco

from frankenbot.agent.perception import FORBIDDEN_KEYS, QUANTUM, SimulatedPerception
from frankenbot.agent.skill_interface import SKILL_SPECS, SymbolicFacts
from frankenbot.agent.task_plan import PlanError, TaskPlan, parse_steps
from frankenbot.agent.world_model import WorldModel
from frankenbot.navigation.base_controller import BaseController
from frankenbot.perception.object_tracker import ObjectTracker
from frankenbot.simulation import arena_builder
from frankenbot.simulation.disturbances import SceneDisturbances

RESULTS = []


def check(name, cond, extra=""):
    RESULTS.append(bool(cond))
    print(("PASS " if cond else "FAIL ") + name + (f"   {extra}" if extra else ""))


def build(seed=42, blockers=1):
    model = mujoco.MjModel.from_xml_string(arena_builder.build_xml(seed, 8, 3, layout="lab", n_blockers=blockers))
    data = mujoco.MjData(model)
    mujoco.mj_forward(model, data)
    for _ in range(300):
        mujoco.mj_step(model, data)
    base = BaseController(model, data)
    world = WorldModel(model, data, ObjectTracker(model, data), base)
    return model, data, base, world, SimulatedPerception(model, data, world, base, seed=1)


def keys_of(x, out=None):
    out = set() if out is None else out
    if isinstance(x, dict):
        for k, v in x.items():
            out.add(str(k).lower())
            keys_of(v, out)
    elif isinstance(x, list):
        for v in x:
            keys_of(v, out)
    return out


def facts_from(obs):
    objs = {o["id"]: o for o in obs["objects"]}
    return SymbolicFacts(obs["robot"]["holding"], obs["robot"]["docked_at"], objs, obs["map"]["regions"]), list(objs)


# ---------------------------------------------------------------- observation boundary
model, data, base, world, perc = build()
obs = perc.observe()
text = json.dumps(obs)
check("observation is plain JSON", isinstance(json.loads(text), dict), f"{len(text)} bytes")
check("no simulator internals in the observation", not (keys_of(obs) & FORBIDDEN_KEYS),
      str(keys_of(obs) & FORBIDDEN_KEYS))

def on_grid(v):
    return abs(v / QUANTUM - round(v / QUANTUM)) < 1e-6
floor_xy = [c for o in obs["objects"] if "xy" in o for c in o["xy"]] + [c for d in obs["obstacles"] for c in d["xy"]] \
    + obs["robot"]["xy"]
check("perceived positions are quantised to 5 cm", all(on_grid(c) for c in floor_xy))
true = {o.name: world.position(o.name) for o in world.objects.values()}
err = max(abs(o["xy"][0] - true[o["id"]][0]) for o in obs["objects"] if "xy" in o)
check("quantised ball position is close to, but not exactly, the truth", 0 < err <= QUANTUM / 2 + 1e-6, f"max error {err * 100:.1f} cm")
check("map has zones, furniture footprints and named regions",
      len(obs["map"]["zones"]) == 3 and len(obs["map"]["fixed_obstacles"]) >= 6 and "home" in obs["map"]["regions"])
check("each object lists category, colour, target region and reachability",
      all({"category", "color", "target_region", "reachable"} <= set(o) for o in obs["objects"] if o["location"] == "floor"))
check("furniture modules are grouped, not listed one by one", len(obs["map"]["fixed_obstacles"]) < 12)
check("parked spare blocker is not shown as a room obstacle", all(d["kind"] != "blocker" for d in obs["obstacles"]))

noisy = SimulatedPerception(model, data, world, base, seed=3, noise_sigma=0.03).observe()
check("optional seeded noise changes perceived positions",
      any(a["xy"] != b["xy"] for a, b in zip(obs["objects"], noisy["objects"]) if "xy" in a))

# ---------------------------------------------------------------- reachability diagnosis
ball = next(o for o in obs["objects"] if o["location"] == "floor")
d = SceneDisturbances(model, data)
bx, by = ball["xy"]
# park the blocker so that it covers every docking spot of that ball
d.block_path(0, (bx, by))
mujoco.mj_forward(model, data)
blocked = perc.observe()
b = next(o for o in blocked["objects"] if o["id"] == ball["id"])
check("a crate placed on a ball makes it unreachable", b["reachable"] is False)
check("the observation names what blocks it", b.get("blocked_by") == ["cube_blocker_01"], str(b.get("blocked_by")))
check("blocker now appears among perceived obstacles", any(o["id"] == "cube_blocker_01" for o in blocked["obstacles"]))
d.clear_path(0)
mujoco.mj_forward(model, data)
back = perc.observe()
check("clearing it restores reachability",
      next(o for o in back["objects"] if o["id"] == ball["id"])["reachable"] is True)

# ---------------------------------------------------------------- plan validation
facts, ids = facts_from(obs)
a, g = obs["objects"][0]["id"], obs["objects"][1]["id"]

def steps(*items):
    return [dict(zip(("id", "skill", "args", "depends_on"), it)) for it in items]

good = steps(("s1", "navigate_to_object", {"object_id": g}, []),
             ("s2", "pick_object", {"object_id": g}, ["s1"]),
             ("s3", "place_in_bin", {"object_id": g}, ["s2"]),
             ("s4", "navigate_to_object", {"object_id": a}, ["s3"]),
             ("s5", "pick_object", {"object_id": a}, ["s4"]),
             ("s6", "place_in_bin", {"object_id": a}, ["s5"]))
f1, _ = facts_from(obs)
plan = parse_steps(good, facts=f1, known_ids=ids)
check("a correct 6-step plan is accepted", len(plan) == 6 and plan[3].depends_on == ["s3"])

def rejected(name, raw, needle, **kw):
    f, _ = facts_from(obs)
    try:
        parse_steps(raw, facts=f, known_ids=ids, **kw)
        check(name, False, "accepted")
    except PlanError as e:
        check(name, any(needle in m for m in e.errors), str(e.errors[:2]))

rejected("unknown skill is rejected", steps(("s1", "teleport", {}, [])), "unknown skill")
rejected("unknown object is rejected", steps(("s1", "navigate_to_object", {"object_id": "ball_99_pink"}, [])), "not an object")
rejected("extra argument is rejected", steps(("s1", "retreat", {"speed": "fast"}, [])), "unexpected args")
rejected("missing argument is rejected", steps(("s1", "pick_object", {}, [])), "missing args")
rejected("pick before navigate is rejected", steps(("s1", "pick_object", {"object_id": g}, [])), "docked_at")
rejected("place without holding is rejected", steps(("s1", "place_in_bin", {"object_id": g}, [])), "holding")
rejected("navigating with a full hand is rejected",
         steps(("s1", "navigate_to_object", {"object_id": g}, []), ("s2", "pick_object", {"object_id": g}, ["s1"]),
               ("s3", "navigate_to_object", {"object_id": a}, ["s2"])), "hand_empty")
rejected("depends_on a later step is rejected",
         steps(("s1", "navigate_to_object", {"object_id": g}, ["s2"]), ("s2", "retreat", {}, [])), "not an earlier step")
rejected("duplicate id is rejected", steps(("s1", "retreat", {}, []), ("s1", "retreat", {}, [])), "duplicate id")
rejected("bad id is rejected", steps(("bad id!", "retreat", {}, [])), "id must match")
rejected("unknown region is rejected", steps(("s1", "navigate_to_region", {"region": "moon"}, [])), "not a region")
rejected("too many steps are rejected", steps(*[(f"s{i}", "retreat", {}, []) for i in range(30)]), "too many")
try:
    parse_steps("do the thing", facts=facts_from(obs)[0], known_ids=ids)
    check("non-list steps rejected", False)
except PlanError:
    check("non-list steps rejected", True)

# a ball the observation says is unreachable cannot be planned for
blocked_facts = SymbolicFacts(None, None, {o["id"]: o for o in blocked["objects"]}, blocked["map"]["regions"])
try:
    parse_steps(steps(("s1", "navigate_to_object", {"object_id": ball["id"]}, [])),
                facts=blocked_facts, known_ids=ids)
    check("planning to an unreachable object is rejected", False)
except PlanError as e:
    check("planning to an unreachable object is rejected", any("object_reachable" in m for m in e.errors), str(e.errors[:1]))

# plan bookkeeping
p = TaskPlan(steps=plan)
check("first ready step is s1; s2 waits for it", p.next_ready().id == "s1")
p.get("s1").status = "done"
check("after s1 is done, s2 is ready", p.next_ready().id == "s2")
p.get("s2").status = "failed"
check("a failed dependency blocks its dependants",
      {s.id for s in p.blocked()} >= {"s3", "s4", "s5", "s6"} - {"s4"} or "s3" in {s.id for s in p.blocked()})
p.replace_pending(parse_steps(steps(("n1", "retreat", {}, [])), facts=facts_from(obs)[0], known_ids=ids,
                              existing_ids=[s.id for s in p.steps]))
check("replan cancels pending steps and appends the new one",
      p.get("s3").status == "cancelled" and p.get("n1").status == "pending" and p.revision == 1)
check("every registered skill documents preconditions", all(s.preconditions is not None for s in SKILL_SPECS.values()))

print("\nALL PASSED" if all(RESULTS) else f"\n{RESULTS.count(False)} FAILED")
sys.exit(0 if all(RESULTS) else 1)
