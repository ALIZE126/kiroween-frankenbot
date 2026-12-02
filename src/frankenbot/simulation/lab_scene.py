"""Indoor laboratory / warehouse workstation scene  (layout="lab").

The robot, the A* planner and the grasp logic are unchanged. They only
know two kinds of things in the world:

  * bodies named  cube_*  (not *_top): blocked, 0.4 x 0.4 m footprint,
                          inflated by 0.55 m in the planner
  * bodies named  ball_*  : the things to pick up

So every piece of furniture is built from 0.4 x 0.4 m modules, each one a
cube_* body. Three layers are kept apart on purpose:

  PHYSICS    one hidden box per module (geom group 3), exactly the
             footprint the planner assumes
  VISUALS    decoration geoms (group 1) that never collide and stay
             inside the module footprint, so what you see is what blocks
  PLANNING   SceneSpec.planning_obstacles(), the list the planner is
             expected to see; scene_validation compares it with the
             compiled model

Layout (x east, y north, robot starts at the origin facing +x):

    y=+4  [ Storage racks S1 ]                          [ Workstation A ]
          [   aisle 1.2 m    ]                          [  bench  A     ]
          [ Storage racks S2 ]            cabinets E1 -->|
    y= 0            home (0,0)   <- main corridors ->    |
          lockers W1                      cabinets E2 -->|
    y=-4  [ staging floor ]                             [ Workstation B ]
"""

from __future__ import annotations

import math
import random
import re
import zlib

from frankenbot.simulation import lab_assets
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple

MOD = 0.4                       # module edge = planner footprint of a cube_* body
HALF = MOD / 2
DIAG = HALF * math.sqrt(2)      # worst-case radius of a (rotated) module / crate
ARENA_HALF = 4.0
WALL_T = 0.25
WALL_H = 0.30                   # collision half-height of the walls (0.6 m)
SAFE_MARGIN = 0.55
ROBOT_EXCL_R = 1.3              # nothing is placed this close to the start pose
MAX_LOOSE_CRATES = 12           # n_cubes asks for more? the layout stays readable at this many

GRP_COLLISION = 3               # hidden by default in every MuJoCo viewer/renderer
GRP_DECOR = 1

CRATE_MASS = 2.5
BALL_R = 0.022

FACING = {"E": 0.0, "N": 90.0, "W": 180.0, "S": 270.0}   # direction a module's front looks


# =====================================================================
# Layout data
# =====================================================================

@dataclass(frozen=True)
class Module:
    name: str
    kind: str          # rack | bench | cabinet
    group: str
    x: float
    y: float
    h: float
    facing: float      # degrees; the front of the module looks this way
    both_sides: bool = False
    index: int = 0


def _grid(a, b, n):
    return [round(a + MOD * k, 3) for k in range(n)]


def _real_h(name: str, legacy: float) -> float:
    """Collision height = height of the visual model, so nothing floats and nothing is invisible."""
    return round(lab_assets.size(name)[2], 3) if lab_assets.available() else legacy


def furniture() -> List[Module]:
    mods: List[Module] = []

    def add(group, kind, xs, ys, h, facing, both=False):
        n = 0
        for y in ys:
            for x in xs:
                n += 1
                mods.append(Module(f"cube_{group}_{n:02d}", kind, group, x, y, h,
                                   FACING[facing], both, n - 1))

    xs_rack = _grid(-3.8, 0, 6)                 # x in [-4.0, -1.6]
    add("rackS1", "rack", xs_rack, [3.8], _real_h("steel_frame_shelves_01", 1.2), "S")                  # against the north wall
    add("rackS2", "rack", xs_rack, [2.0], _real_h("steel_frame_shelves_01", 1.2), "S", both=True)       # free-standing island
    xs_bench = _grid(2.6, 0, 4)                 # x in [2.4, 4.0]
    add("benchA", "bench", xs_bench, [3.4, 3.8], _real_h("metal_office_desk", 0.9), "S")           # front row first
    add("benchB", "bench", xs_bench, [-3.4, -3.8], _real_h("metal_office_desk", 0.9), "N")
    add("cabE1", "cabinet", [3.8], [1.0, 1.4, 1.8], _real_h("utility_box_02", 1.5), "W")
    add("cabE2", "cabinet", [3.8], [-1.0, -1.4, -1.8], _real_h("utility_box_02", 1.5), "W")
    add("lockW1", "cabinet", [-3.8], [-1.0, -1.4, -1.8, -2.2], _real_h("utility_box_02", 1.7), "E")
    return mods


# Rectangles are (xmin, ymin, xmax, ymax)
ZONES = {
    "storage": dict(label="Storage Area", rect=(-4.0, -4.0, -1.0, 4.0), color="amber"),
    "workstation_a": dict(label="Workstation A", rect=(2.0, 2.0, 4.0, 4.0), color="steel"),
    "workstation_b": dict(label="Workstation B", rect=(2.0, -4.0, 4.0, -2.0), color="teal"),
}

# Where balls ("samples") may lie on the floor, per zone. Floor level only:
# nothing here assumes picking from shelves or benches.
BALL_POOLS = {
    "storage": [(-3.2, 0.4, -1.2, 1.2), (-3.0, 2.85, -2.0, 3.05)],    # staging floor, rack aisle
    "workstation_a": [(2.0, 2.0, 3.1, 2.6)],
    "workstation_b": [(2.0, -2.6, 3.1, -2.0)],
}
POOL_WEIGHTS = {"storage": [0.7, 0.3]}

# Loose crates never sit in these: they keep the main circulation open
CIRCULATION = [(-4.0, -0.9, 4.0, 0.9), (-0.9, -4.0, 0.9, 4.0),
               (-4.0, 2.1, 0.9, 4.0)]                    # rack aisle and its mouth

ANCHORS = {                     # points the planner must be able to reach
    "home": (0.0, 0.0),
    "storage_floor": (-2.2, 1.0),
    "storage_aisle": (-2.4, 2.9),
    "workstation_a": (2.5, 2.3),
    "workstation_b": (2.5, -2.3),
}

CORRIDORS = {                   # name -> ((x, y), axis); width reported by validation
    "storage_aisle": ((-2.4, 2.9), "y"),
}


@dataclass
class SceneSpec:
    seed: int
    modules: List[Module]
    crates: List[dict]
    balls: List[dict]
    blockers: List[dict]
    zones: Dict[str, dict] = field(default_factory=lambda: ZONES)
    anchors: Dict[str, Tuple[float, float]] = field(default_factory=lambda: ANCHORS)
    corridors: dict = field(default_factory=lambda: CORRIDORS)
    assets: object = None            # lab_assets.AssetUse filled by worldbody_xml (meshes this build uses)
    rig: Optional[str] = None        # None | "fragile_shelf" (RIG_SLOTS)

    def planning_obstacles(self):
        """[(body name, x, y)] exactly as the planner will see them at t=0."""
        out = [(m.name, m.x, m.y) for m in self.modules]
        out += [(f"cube_{c['idx']:02d}", c["x"], c["y"]) for c in self.crates]
        out += [(b["name"], b["x"], b["y"]) for b in self.blockers]
        return out


# =====================================================================
# Generation
# =====================================================================

def _in_rect(x, y, r, pad=0.0):
    return r[0] - pad <= x <= r[2] + pad and r[1] - pad <= y <= r[3] + pad


def generate(seed, n_cubes, n_balls, n_blockers=0, rig=None) -> SceneSpec:
    """Deterministic in (seed, n_cubes, n_balls, n_blockers, rig). The furniture is
    fixed; the seed moves loose crates, balls and small decor details.
    rig="fragile_shelf" (scenario vlm_bc2_fragile only): two rack slots get a real shelf-board collision, a
    visible pusher device and the two blockers stand on those boards (see RIG_SLOTS)."""
    if rig not in RIGS:
        raise ValueError(f"rig must be one of {RIGS}, got {rig!r}")
    from frankenbot.simulation.scene_validation import PlannerGrid, dist_to_square, validate_layout

    rng = random.Random(seed)
    grid = PlannerGrid()
    mods = furniture()
    fixed_xy = [(m.x, m.y) for m in mods]
    occ = grid.occupancy(fixed_xy)
    reach = grid.reachable(occ)

    # ---- balls (placed first so they get the clean pools) -----------------
    zone_order = list(BALL_POOLS)
    rng.shuffle(zone_order)
    colors = [("red", "0.90 0.15 0.15 1"), ("green", "0.15 0.78 0.15 1"), ("blue", "0.15 0.35 0.90 1")]
    balls: List[dict] = []
    for i in range(n_balls):
        zone = zone_order[i % len(zone_order)]
        pools = BALL_POOLS[zone]
        placed = None
        for _ in range(300):
            pool = rng.choices(pools, weights=POOL_WEIGHTS.get(zone))[0] if zone in POOL_WEIGHTS else rng.choice(pools)
            x, y = rng.uniform(pool[0], pool[2]), rng.uniform(pool[1], pool[3])
            if any(math.hypot(x - b["x"], y - b["y"]) < 0.35 for b in balls):
                continue
            if min(float(dist_to_square(x, y, mx, my)) for mx, my in fixed_xy) < 0.25:
                continue
            if not grid.dock_candidates((x, y), occ, reach):
                continue
            placed = (x, y)
            break
        if placed is None:
            break
        cname, rgba = colors[i % 3]
        balls.append({"x": placed[0], "y": placed[1], "rgba": rgba, "color_name": cname, "zone": zone})

    # ---- loose crates ---------------------------------------------------------
    keepouts = list(CIRCULATION)
    for rects in BALL_POOLS.values():
        keepouts += [(r[0] - 0.6, r[1] - 0.6, r[2] + 0.6, r[3] + 0.6) for r in rects]
    lo, hi = -(ARENA_HALF - SAFE_MARGIN), ARENA_HALF - SAFE_MARGIN
    crates: List[dict] = []
    tries = 0
    n_cubes = min(n_cubes, MAX_LOOSE_CRATES)
    while len(crates) < n_cubes and tries < 6000:
        tries += 1
        x, y = rng.uniform(lo, hi), rng.uniform(lo, hi)
        if math.hypot(x, y) < ROBOT_EXCL_R:
            continue
        if any(_in_rect(x, y, k) for k in keepouts):
            continue
        if min(float(dist_to_square(x, y, mx, my)) for mx, my in fixed_xy) < DIAG + 0.12:
            continue
        if any(math.hypot(x - c["x"], y - c["y"]) < 2 * DIAG + 0.06 for c in crates):
            continue
        if any(math.hypot(x - b["x"], y - b["y"]) < 0.8 for b in balls):
            continue
        kind = rng.choices(["wood", "carton", "tote"], weights=[3, 4, 2])[0]
        stacked = rng.random() < 0.18
        crates.append({"idx": len(crates) + 1, "x": x, "y": y, "yaw": rng.uniform(0, math.pi),
                       "kind": kind, "stacked": stacked,
                       "top_kind": rng.choice(["wood", "carton", "tote"]), "tint": rng.random()})

    # ---- parked blockers (disturbance interface) -----------------------------------
    blockers = [{"name": f"cube_blocker_{i + 1:02d}", "x": 5.6, "y": -3.0 + 1.0 * i}
                for i in range(n_blockers)]

    spec = SceneSpec(seed, mods, crates, balls, blockers, rig=rig)

    # ---- keep it solvable: a crate that cuts off an anchor or a ball is removed
    #      (one by one, newest first, until the layout validates)
    kept: List[dict] = []
    for c in spec.crates:
        spec.crates = kept + [c]
        if not validate_layout(spec, verbose=False):
            kept.append(c)
    spec.crates = kept
    for i, c in enumerate(spec.crates, 1):          # contiguous names cube_01..cube_NN
        c["idx"] = i
    if rig == "fragile_shelf":
        # the loose-crate layout above was generated and validated with the blockers parked, so it is the
        # same as in the other seed-19 scenarios; only now do the two rig crates move onto their shelf slots
        for b in spec.blockers:
            slot = next((s for s in RIG_SLOTS.values() if s["crate"] == b["name"]), None)
            if slot is not None:
                b.update(rig_crate_pose(slot))
    return spec


# =====================================================================
# Materials / look
# =====================================================================

def _mat(name, rgba, spec=0.2, shin=0.2, refl=0.0, emission=None):
    e = f' emission="{emission}"' if emission is not None else ""
    r = f' reflectance="{refl}"' if refl else ""
    return f'<material name="lab_{name}" rgba="{rgba}" specular="{spec}" shininess="{shin}"{r}{e}/>'


MATERIALS = [
    # structure
    _mat("steel", "0.42 0.45 0.50 1", 0.5, 0.5), _mat("steel_dark", "0.17 0.19 0.22 1", 0.4, 0.4),
    _mat("shelf", "0.72 0.74 0.76 1", 0.3, 0.3), _mat("beam", "0.85 0.46 0.13 1", 0.3, 0.3),
    # cargo
    _mat("tote_grey", "0.38 0.41 0.45 1", 0.3, 0.3), _mat("tote_slate", "0.33 0.43 0.53 1", 0.3, 0.3),
    _mat("tote_lid", "0.21 0.24 0.28 1", 0.3, 0.3), _mat("carton", "0.72 0.57 0.40 1", 0.05, 0.05),
    _mat("carton_dark", "0.58 0.45 0.31 1", 0.05, 0.05), _mat("tape", "0.82 0.70 0.45 1", 0.1, 0.1),
    _mat("white", "0.90 0.90 0.88 1", 0.3, 0.3), _mat("canister", "0.80 0.82 0.82 1", 0.5, 0.5),
    _mat("label", "0.92 0.78 0.30 1", 0.1, 0.1),
    # benches / cabinets
    _mat("bench_body", "0.80 0.82 0.82 1", 0.2, 0.2), _mat("bench_top", "0.64 0.68 0.70 1", 0.5, 0.4),
    _mat("bench_edge", "0.10 0.11 0.12 1", 0.2, 0.2), _mat("drawer", "0.30 0.33 0.35 1", 0.3, 0.3),
    _mat("cab_body", "0.17 0.19 0.22 1", 0.4, 0.4), _mat("cab_panel", "0.26 0.29 0.33 1", 0.4, 0.4),
    _mat("vent", "0.06 0.07 0.08 1", 0.1, 0.1), _mat("locker", "0.58 0.61 0.63 1", 0.4, 0.4),
    _mat("led_cyan", "0.20 0.85 0.90 1", 0.1, 0.1, emission=0.9),
    _mat("led_amber", "0.98 0.70 0.15 1", 0.1, 0.1, emission=0.9),
    _mat("screen", "0.10 0.30 0.38 1", 0.6, 0.6, emission=0.6),
    _mat("glass", "0.75 0.88 0.92 0.35", 0.8, 0.8),
    # crates
    _mat("wood", "0.62 0.47 0.30 1", 0.05, 0.05), _mat("wood_slat", "0.52 0.38 0.24 1", 0.05, 0.05),
    _mat("wood_inner", "0.28 0.20 0.13 1", 0.0, 0.0), _mat("pc_grey", "0.36 0.39 0.43 1", 0.3, 0.3),
    _mat("pc_lid", "0.20 0.22 0.25 1", 0.3, 0.3), _mat("strap", "0.12 0.12 0.13 1", 0.1, 0.1),
    # room
    _mat("plaster", "0.90 0.89 0.86 1", 0.05, 0.05), _mat("baseboard", "0.30 0.33 0.36 1", 0.2, 0.2),
    _mat("band", "0.55 0.60 0.66 1", 0.2, 0.2), _mat("frame", "0.22 0.24 0.27 1", 0.4, 0.4),
    _mat("pipe", "0.62 0.65 0.68 1", 0.7, 0.6), _mat("conduit", "0.35 0.50 0.62 1", 0.5, 0.5),
    _mat("board", "0.95 0.95 0.94 1", 0.6, 0.6), _mat("peg", "0.36 0.38 0.40 1", 0.2, 0.2),
    # floor marking
    _mat("yellow", "0.96 0.76 0.10 1", 0.2, 0.2), _mat("white_line", "0.93 0.93 0.91 1", 0.2, 0.2),
    _mat("z_amber", "0.90 0.62 0.12 1", 0.2, 0.2), _mat("z_steel", "0.28 0.56 0.76 1", 0.2, 0.2),
    _mat("z_teal", "0.14 0.62 0.55 1", 0.2, 0.2),
    # bench equipment
    _mat("dev_body", "0.74 0.76 0.77 1", 0.5, 0.5), _mat("dev_dark", "0.14 0.15 0.17 1", 0.5, 0.5),
    _mat("lamp", "0.88 0.88 0.85 1", 0.5, 0.5), _mat("tray", "0.55 0.59 0.62 1", 0.4, 0.4),
    _mat("part", "0.80 0.60 0.20 1", 0.5, 0.5),
]

TEXTURES = (
    '<texture name="lab_epoxy_tex" type="2d" builtin="checker" width="256" height="256" '
    'rgb1="0.64 0.66 0.67" rgb2="0.60 0.62 0.64" mark="edge" markrgb="0.50 0.52 0.54"/>\n'
    '    <material name="lab_epoxy" texture="lab_epoxy_tex" texrepeat="5 5" specular="0.25" shininess="0.4"/>'
)

LIGHTS = (
    '<light name="key" pos="3 -5 9" dir="-0.60 0.90 -1" directional="true" '
    'diffuse="0.50 0.48 0.45" specular="0.25 0.25 0.25" ambient="0.38 0.39 0.41" castshadow="true"/>\n'
    '    <light name="fill" pos="-5 4 7" dir="0.55 -0.45 -1" directional="true" '
    'diffuse="0.42 0.44 0.48" specular="0.05 0.05 0.05" castshadow="false"/>'
)


# The robot's saturated blue and pink links against a grey lab look like a toy; muted industrial tones instead.
ROBOT_RETONE = {"arm_mat": "0.27 0.33 0.40 1", "arm_pink": "0.82 0.42 0.14 1", "arm_white": "0.86 0.87 0.88 1",
                "chassis_mat": "0.20 0.21 0.23 1"}


def apply_look(xml: str) -> str:
    """Lighting, textures and materials for the lab. Pure string edits."""
    xml = re.sub(r'<texture name="skybox"[^>]*/>',
                 '<texture name="skybox" type="skybox" builtin="gradient" width="512" height="512" '
                 'rgb1="0.80 0.84 0.89" rgb2="0.94 0.95 0.96"/>', xml, count=1)
    xml = re.sub(r'<material name="floor_mat"[^>]*/>',
                 '<material name="floor_mat" rgba="0.74 0.76 0.79 1" specular="0.02" shininess="0.02"/>',
                 xml, count=1)
    surfaces = ("\n    " + lab_assets.surface_asset_xml()) if lab_assets.available() else ""
    xml = xml.replace("</asset>", "    " + "\n    ".join(MATERIALS) + "\n    " + TEXTURES + surfaces + "\n  </asset>", 1)
    xml = re.sub(r'(</default>)(\s*<worldbody>)',
                 r'<default class="decor"><geom contype="0" conaffinity="0" group="1" '
                 r'condim="1" margin="0"/></default>\1\2', xml, count=1)
    xml = re.sub(r'<light name="top"[^>]*/>', LIGHTS, xml, count=1)
    if lab_assets.available():
        for name, rgba in ROBOT_RETONE.items():
            xml = re.sub(rf'(<material name="{name}"\s+)rgba="[^"]*"', rf'\1rgba="{rgba}"', xml, count=1)
    # shadow-acne fix: a tighter shadow range and an oblique key light (sweep: see README)
    xml = xml.replace('shadowsize="2048"', 'shadowsize="8192"', 1)
    xml = xml.replace("</visual>", '<map shadowclip="0.6" shadowscale="1.0" znear="0.02"/></visual>', 1)
    xml = xml.replace("<worldbody>", '<statistic center="0 0 0.4" extent="6"/>\n  <worldbody>', 1)
    return xml


# =====================================================================
# Geometry emitters
# =====================================================================

class G:
    """Collects decoration geoms. Local frame of the owning body."""

    def __init__(self):
        self.s: List[str] = []

    def box(self, p, h, mat, e=None):
        eu = f' euler="{e[0]:.4f} {e[1]:.4f} {e[2]:.4f}"' if e else ""
        self.s.append(f'<geom class="decor" type="box" pos="{p[0]:.4f} {p[1]:.4f} {p[2]:.4f}" '
                      f'size="{h[0]:.4f} {h[1]:.4f} {h[2]:.4f}" material="lab_{mat}"{eu}/>')

    def cyl(self, p, r, hh, mat, axis="z"):
        eu = {"z": "", "x": ' euler="0 1.5708 0"', "y": ' euler="1.5708 0 0"'}[axis]
        self.s.append(f'<geom class="decor" type="cylinder" pos="{p[0]:.4f} {p[1]:.4f} {p[2]:.4f}" '
                      f'size="{r:.4f} {hh:.4f}" material="lab_{mat}"{eu}/>')

    def sph(self, p, r, mat):
        self.s.append(f'<geom class="decor" type="sphere" pos="{p[0]:.4f} {p[1]:.4f} {p[2]:.4f}" '
                      f'size="{r:.4f}" material="lab_{mat}"/>')

    def xml(self, indent="      "):
        return "\n".join(indent + s for s in self.s)


def _rng(seed, name):
    return random.Random((zlib.crc32(name.encode()) * 2654435761 + seed * 40503) & 0xFFFFFFFF)


def _tier_item(g, r, z0, max_h, ysize=0.17, yc=0.0):
    """One stored item on a shelf board; front of the rack is +x."""
    kind = r.choice(["tote", "tote", "carton", "carton", "canisters", "empty"])
    if kind == "empty":
        return
    if kind == "canisters":
        rad, hh = 0.042, min(0.10, (max_h - 0.01) / 2)
        for ix in (-0.09, 0.09):
            for iy in ((-0.09, 0.09) if ysize > 0.12 else (0.0,)):
                g.cyl((ix, yc + iy, z0 + hh), rad, hh, "canister")
                g.cyl((ix, yc + iy, z0 + 2 * hh + 0.006), rad * 0.8, 0.006, "steel_dark")
        return
    h = min(max_h - 0.012, r.uniform(0.12, 0.24))
    if kind == "tote":
        body = r.choice(["tote_grey", "tote_slate"])
        g.box((0, yc, z0 + h / 2), (0.172, ysize, h / 2), body)
        g.box((0, yc, z0 + h + 0.007), (0.176, ysize + 0.003, 0.007), "tote_lid")
        g.box((0.1735, yc, z0 + h * 0.62), (0.002, 0.05, 0.012), "steel_dark")        # handle slot
        if r.random() < 0.6:
            g.box((0.1745, yc + 0.07, z0 + h * 0.3), (0.0015, 0.035, 0.02), "label")   # label
    else:
        body = r.choice(["carton", "carton_dark", "carton"])
        g.box((0, yc, z0 + h / 2), (0.17, ysize, h / 2), body)
        g.box((0, yc, z0 + h + 0.001), (0.171, 0.012, 0.0015), "tape")                  # tape seam
        g.box((0.1715, yc, z0 + h * 0.5), (0.0015, 0.012, h * 0.5), "tape")
        if r.random() < 0.5:
            g.box((0.1722, yc - 0.05, z0 + h * 0.65), (0.001, 0.04, 0.025), "white")


def rack_decor(g: G, m: Module, r: random.Random):
    H = m.h
    levels = [0.03, 0.37, 0.71, 1.05][: 4 if H >= 1.2 else 3]
    for sx in (-1, 1):
        for sy in (-1, 1):
            g.box((0.187 * sx, 0.187 * sy, H / 2), (0.013, 0.013, H / 2), "steel")
    for z in levels:
        g.box((0, 0, z), (0.195, 0.195, 0.006), "shelf")
        for sx in (-1, 1):                                             # orange beams, front and back
            g.box((0.192 * sx, 0, z + 0.02), (0.006, 0.19, 0.016), "beam")
    g.box((0, 0, H - 0.004), (0.197, 0.197, 0.004), "shelf")
    for i, z in enumerate(levels):
        room = (levels[i + 1] - z if i + 1 < len(levels) else H - z) - 0.012
        if r.random() < 0.55 or room < 0.2:
            _tier_item(g, r, z + 0.006, room)
        else:                                                          # two smaller items side by side
            _tier_item(g, r, z + 0.006, room, ysize=0.085, yc=-0.095)
            _tier_item(g, r, z + 0.006, room, ysize=0.085, yc=0.095)
    if m.both_sides:                                                   # island: label tags both faces
        g.box((-0.1985, 0, 0.40), (0.001, 0.07, 0.012), "label")
    g.box((0.1985, 0, 0.40), (0.001, 0.07, 0.012), "label")


def bench_decor(g: G, m: Module, r: random.Random):
    H = m.h
    g.box((0, 0, 0.04), (0.185, 0.185, 0.04), "steel_dark")                     # plinth
    g.box((0, 0, 0.44), (0.197, 0.197, 0.36), "bench_body")                      # carcass
    for z in (0.64, 0.42, 0.20):                                                # drawer fronts
        g.box((0.1975, 0, z), (0.0015, 0.178, 0.095), "drawer")
        g.box((0.196, 0, z + 0.04), (0.004, 0.06, 0.006), "steel")              # handle
    g.box((0, 0, H - 0.03), (0.2, 0.2, 0.03), "bench_top")                       # worktop
    g.box((0.199, 0, H - 0.03), (0.001, 0.2, 0.031), "bench_edge")
    g.box((-0.199, 0, H - 0.03), (0.001, 0.2, 0.031), "bench_edge")


def cabinet_decor(g: G, m: Module, r: random.Random):
    H = m.h
    locker = m.group.startswith("lock")
    body, panel = ("locker", "locker") if locker else ("cab_body", "cab_panel")
    g.box((0, 0, H / 2), (0.197, 0.197, H / 2 - 0.01), body)
    g.box((0, 0, 0.015), (0.2, 0.2, 0.015), "steel_dark")                        # base
    g.box((0, 0, H - 0.01), (0.2, 0.2, 0.01), "steel_dark")                      # top cap
    g.box((0.1975, 0, H / 2 - 0.03), (0.0015, 0.185, H / 2 - 0.12), panel)       # front panel
    if locker:
        for k in range(5):                                                         # vent slots
            g.box((0.199, 0, H - 0.22 - 0.035 * k), (0.001, 0.12, 0.007), "vent")
        g.box((0.196, 0.15, H * 0.55), (0.004, 0.012, 0.07), "steel")              # handle
    else:
        for k in range(7):
            g.box((0.199, 0, 0.30 + 0.05 * k), (0.001, 0.14, 0.011), "vent")
        for k in range(3):                                                         # status LEDs
            g.box((0.199, -0.08 + 0.08 * k, H - 0.16), (0.001, 0.014, 0.014),
                  r.choice(["led_cyan", "led_cyan", "led_amber"]))
        g.box((0.199, 0, H - 0.26), (0.001, 0.10, 0.04), "screen")
    g.box((0.1985, 0, H / 2 - 0.03), (0.0006, 0.002, H / 2 - 0.12), "vent")      # door seam


def bench_equipment(g: G, m: Module, r: random.Random):
    """Instruments standing on the worktop (above z = 0.9, visual only)."""
    z0 = m.h
    a = m.group == "benchA"
    front_row = m.index < 4
    k = m.index % 4
    if not front_row:
        return
    if a:
        if k == 0:                                                                  # monitor + keyboard
            g.box((-0.1, 0, z0 + 0.14), (0.01, 0.17, 0.10), "dev_dark")
            g.box((-0.094, 0, z0 + 0.14), (0.001, 0.155, 0.088), "screen")
            g.box((-0.1, 0, z0 + 0.03), (0.03, 0.03, 0.03), "dev_dark")
            g.box((0.08, 0, z0 + 0.008), (0.06, 0.14, 0.008), "dev_dark")
        elif k == 1:                                                                # parts trays
            for iy in (-0.09, 0.09):
                g.box((0.0, iy, z0 + 0.012), (0.14, 0.075, 0.012), "tray")
                for ix in (-0.07, 0.0, 0.07):
                    g.box((ix, iy, z0 + 0.027), (0.025, 0.05, 0.004), "part")
        elif k == 2:                                                                # soldering station
            g.box((-0.02, 0, z0 + 0.04), (0.11, 0.14, 0.04), "dev_body")
            g.box((0.09, 0, z0 + 0.055), (0.01, 0.07, 0.03), "screen")
            g.cyl((-0.05, 0.1, z0 + 0.14), 0.006, 0.1, "steel", "z")
            g.box((-0.05, 0.1, z0 + 0.25), (0.05, 0.004, 0.004), "steel")
        else:                                                                       # lamp + toolbox
            g.cyl((-0.12, -0.1, z0 + 0.012), 0.05, 0.012, "lamp")
            g.cyl((-0.12, -0.1, z0 + 0.15), 0.006, 0.14, "lamp")
            g.box((-0.06, -0.1, z0 + 0.30), (0.09, 0.03, 0.012), "lamp")
            g.box((0.05, 0.08, z0 + 0.06), (0.11, 0.10, 0.06), "dev_dark")
            g.box((0.05, 0.08, z0 + 0.125), (0.11, 0.10, 0.006), "steel")
    else:
        if k == 0:                                                                  # microscope
            g.box((0.0, 0, z0 + 0.012), (0.12, 0.13, 0.012), "dev_body")
            g.cyl((-0.06, 0, z0 + 0.14), 0.02, 0.12, "dev_body")
            g.box((0.0, 0, z0 + 0.20), (0.07, 0.025, 0.02), "dev_dark")
            g.cyl((0.05, 0, z0 + 0.12), 0.018, 0.07, "dev_dark", "z")
        elif k == 1:                                                                # analyser with display
            g.box((0.0, 0, z0 + 0.09), (0.15, 0.16, 0.09), "dev_body")
            g.box((0.151, 0, z0 + 0.11), (0.001, 0.12, 0.05), "screen")
            for iy in (-0.08, 0.0, 0.08):
                g.cyl((0.151, iy, z0 + 0.04), 0.012, 0.004, "dev_dark", "x")
        elif k == 2:                                                                # sample racks
            for iy in (-0.1, 0.0, 0.1):
                g.box((0.0, iy, z0 + 0.01), (0.14, 0.04, 0.01), "tray")
                for ix in (-0.1, -0.05, 0.0, 0.05, 0.1):
                    g.cyl((ix, iy, z0 + 0.05), 0.011, 0.04, "glass" if r.random() < 0.5 else "white")
        else:                                                                       # centrifuge
            g.cyl((0.0, 0, z0 + 0.07), 0.13, 0.07, "dev_body")
            g.cyl((0.0, 0, z0 + 0.145), 0.12, 0.008, "dev_dark")
            g.box((0.125, 0, z0 + 0.04), (0.003, 0.05, 0.015), "screen")


def crate_decor(g: G, kind: str, r: random.Random, tint: float):
    """Decoration for a 0.4 m crate whose body origin is its centre."""
    c = -0.2    # floor level in the local frame
    if kind == "wood":
        g.box((0, 0, 0), (0.186, 0.186, 0.186), "wood_inner")
        for sx in (-1, 1):
            for sy in (-1, 1):
                g.box((0.188 * sx, 0.188 * sy, 0), (0.012, 0.012, 0.2), "wood_slat")
        for z in (c + 0.05, c + 0.15, c + 0.25, c + 0.35):
            m = "wood" if r.random() < 0.7 else "wood_slat"
            for s in (-1, 1):
                g.box((0.196 * s, 0, z), (0.004, 0.176, 0.034), m)
                g.box((0, 0.196 * s, z), (0.176, 0.004, 0.034), m)
        g.box((0, 0, 0.196), (0.196, 0.05, 0.004), "wood")
        g.box((0, 0.13, 0.196), (0.196, 0.04, 0.004), "wood_slat")
        g.box((0, -0.13, 0.196), (0.196, 0.04, 0.004), "wood_slat")
    elif kind == "carton":
        m = "carton" if tint < 0.6 else "carton_dark"
        g.box((0, 0, 0), (0.198, 0.198, 0.198), m)
        g.box((0, 0, 0.1995), (0.198, 0.016, 0.0006), "tape")
        for s in (-1, 1):
            g.box((0.1985 * s, 0, 0.0), (0.0006, 0.016, 0.198), "tape")
        g.box((0.1988, 0.09, 0.05), (0.0006, 0.05, 0.035), "white")
        g.box((0.1988, 0.09, -0.06), (0.0006, 0.035, 0.012), "steel_dark")
    else:
        g.box((0, 0, -0.01), (0.196, 0.196, 0.178), "pc_grey")
        g.box((0, 0, 0.18), (0.199, 0.199, 0.018), "pc_lid")
        for s in (-1, 1):
            g.box((0.1975 * s, 0, 0.06), (0.0025, 0.06, 0.016), "steel_dark")          # handle cut-outs
            g.box((0, 0.1975 * s, 0.06), (0.06, 0.0025, 0.016), "steel_dark")
        g.box((0, 0, -0.1), (0.2, 0.2, 0.003), "strap")


# =====================================================================
# Static decoration: floor markings, walls
# =====================================================================

def _line(g, x0, y0, x1, y1, w, mat, z=0.0016):
    cx, cy = (x0 + x1) / 2, (y0 + y1) / 2
    g.box((cx, cy, z), (abs(x1 - x0) / 2 + w / 2 if y0 == y1 else w / 2,
                        abs(y1 - y0) / 2 + w / 2 if x0 == x1 else w / 2, 0.0006), mat)


def _brackets(g, rect, mat, arm=0.4, w=0.05, z=0.0018):
    x0, y0, x1, y1 = rect
    for (cx, cy, sx, sy) in ((x0, y0, 1, 1), (x1, y0, -1, 1), (x0, y1, 1, -1), (x1, y1, -1, -1)):
        _line(g, cx, cy, cx + sx * arm, cy, w, mat, z)
        _line(g, cx, cy, cx, cy + sy * arm, w, mat, z)


def floor_decor() -> str:
    g = G()
    floor_mat = "lab_floor_tex" if lab_assets.available() else "lab_epoxy"
    g.s.append('<geom class="decor" type="plane" pos="0 0 0.001" size="4.05 4.05 0.01" '
               f'material="{floor_mat}"/>')
    # zone corner brackets
    _brackets(g, (-3.95, -3.95, -1.05, 3.95), "z_amber")
    _brackets(g, (2.05, 2.05, 3.95, 3.95), "z_steel")
    _brackets(g, (2.05, -3.95, 3.95, -2.05), "z_teal")
    # keep-clear lines in front of furniture
    for (x0, y0, x1, y1) in ((-3.95, 3.50, -1.62, 3.50), (-3.95, 2.30, -1.62, 2.30),
                             (2.40, 3.12, 3.95, 3.12), (2.40, -3.12, 3.95, -3.12),
                             (3.52, 0.82, 3.52, 2.0), (3.52, -2.0, 3.52, -0.82),
                             (-3.52, -2.38, -3.52, -0.82)):
        _line(g, x0, y0, x1, y1, 0.05, "yellow")
    # home marker
    _brackets(g, (-0.5, -0.5, 0.5, 0.5), "white_line", arm=0.22, w=0.04)
    _line(g, -0.12, 0.0, 0.12, 0.0, 0.03, "white_line")
    _line(g, 0.0, -0.12, 0.0, 0.12, 0.03, "white_line")
    return (f'    <body name="decor_floor" pos="0 0 0">\n{g.xml()}\n    </body>')


def wall_collision_xml() -> str:
    cx = cy = ARENA_HALF + WALL_T
    spec = [("north", f"0 {cy:.3f}", f"{cx:.3f} {WALL_T:.3f}"), ("south", f"0 -{cy:.3f}", f"{cx:.3f} {WALL_T:.3f}"),
            ("east", f"{cx:.3f} 0", f"{WALL_T:.3f} {cy:.3f}"), ("west", f"-{cx:.3f} 0", f"{WALL_T:.3f} {cy:.3f}")]
    out = []
    for name, pos, size in spec:
        out.append(f'    <body name="wall_{name}" pos="{pos} {WALL_H:.3f}">\n'
                   f'      <geom type="box" size="{size} {WALL_H:.3f}" group="{GRP_COLLISION}" '
                   f'contype="1" conaffinity="1" rgba="0.8 0.8 0.8 1"/>\n    </body>')
    return "\n".join(out)


def room_decor(seed: int) -> str:
    g = G()
    T = ARENA_HALF
    plaster = "wall_tex" if lab_assets.available() else "plaster"
    # plaster shells (inner faces at +-4.0). South wall stays low so the overview camera can see in.
    WH = 2.5 if lab_assets.available() else 1.6        # visual wall height: the real shelves are 2.14 m tall
    g.box((0, T + 0.25, WH / 2), (T + 0.5, 0.25, WH / 2), plaster)
    g.box((0, -T - 0.25, 0.30), (T + 0.5, 0.25, 0.30), plaster)
    g.box((T + 0.25, 0, WH / 2), (0.25, T, WH / 2), plaster)
    g.box((-T - 0.25, 0, WH / 2), (0.25, T, WH / 2), plaster)
    # wall caps
    g.box((0, T + 0.25, WH + 0.005), (T + 0.5, 0.26, 0.005), "shelf")
    g.box((T + 0.25, 0, WH + 0.005), (0.26, T, 0.005), "shelf")
    g.box((-T - 0.25, 0, WH + 0.005), (0.26, T, 0.005), "shelf")
    g.box((0, -T - 0.25, 0.605), (T + 0.5, 0.26, 0.005), "shelf")
    # baseboards
    for (p, h) in (((0, T - 0.012, 0.06), (T, 0.012, 0.06)), ((0, -T + 0.012, 0.06), (T, 0.012, 0.06)),
                   ((T - 0.012, 0, 0.06), (0.012, T, 0.06)), ((-T + 0.012, 0, 0.06), (0.012, T, 0.06))):
        g.box(p, h, "baseboard")
    # blue-grey dado band
    g.box((0, T - 0.006, 0.97), (T, 0.006, 0.045), "band")
    g.box((T - 0.006, 0, 0.97), (0.006, T, 0.045), "band")
    g.box((-T + 0.006, 0, 0.97), (0.006, T, 0.045), "band")

    # ---- north wall features
    g.cyl((0, T - 0.05, 1.50), 0.028, T, "pipe", "x")                           # service pipes
    g.cyl((0, T - 0.05, 1.42), 0.016, T, "conduit", "x")
    g.box((0, T - 0.04, 1.34), (T, 0.05, 0.012), "frame")                       # cable tray
    for x0, x1 in ((-3.9, -1.7), (-1.3, -0.1), (1.1, 2.3)):                     # frosted windows
        w, xc = (x1 - x0) / 2, (x0 + x1) / 2
        g.box((xc, T - 0.004, 1.15), (w, 0.004, 0.20), "glass")
        g.box((xc, T - 0.006, 1.15), (w + 0.02, 0.003, 0.215), "frame")
        for k in range(1, 4):
            g.box((x0 + k * (x1 - x0) / 4, T - 0.008, 1.15), (0.008, 0.004, 0.20), "frame")
    g.box((0.9, T - 0.008, 0.70), (0.55, 0.008, 0.28), "board")                 # whiteboard
    g.box((0.9, T - 0.012, 0.70), (0.58, 0.004, 0.31), "frame")
    g.box((0.9, T - 0.018, 0.40), (0.50, 0.012, 0.012), "frame")
    for k in range(4):
        g.box((0.6 + 0.2 * k, T - 0.017, 0.74 - 0.05 * (k % 2)), (0.07, 0.001, 0.004), "steel_dark")
    g.box((3.2, T - 0.010, 1.20), (0.62, 0.010, 0.28), "peg")                   # pegboard over bench A
    for k in range(5):
        g.box((2.8 + 0.2 * k, T - 0.024, 1.20 + 0.06 * ((k % 3) - 1)), (0.015, 0.012, 0.09), "steel")
    g.box((-2.8, T - 0.012, 1.35), (0.55, 0.012, 0.10), "z_amber")              # STORAGE sign bar
    g.box((-2.8, T - 0.020, 1.35), (0.50, 0.004, 0.012), "frame")
    g.box((-2.8, T - 0.020, 1.38), (0.38, 0.004, 0.012), "frame")
    g.box((3.2, T - 0.012, 1.55), (0.55, 0.012, 0.045), "z_steel")              # WORKSTATION A sign bar

    # ---- east wall
    g.box((T - 0.012, -3.0, 1.15), (0.012, 0.55, 0.10), "z_teal")               # WORKSTATION B sign bar
    for y0, y1 in ((-1.4, 0.1), (0.7, 1.7)):
        w, yc = (y1 - y0) / 2, (y0 + y1) / 2
        g.box((T - 0.004, yc, 1.1), (0.004, w, 0.20), "glass")
        g.box((T - 0.006, yc, 1.1), (0.003, w + 0.02, 0.215), "frame")
    g.cyl((T - 0.05, 0, 1.50), 0.028, T, "pipe", "y")
    # ---- west wall
    g.box((-T + 0.012, 1.0, 0.95), (0.012, 0.45, 0.35), "board")                # notice boards
    g.box((-T + 0.016, 1.0, 0.95), (0.004, 0.47, 0.37), "frame")
    g.box((-T + 0.020, 0.2, 0.90), (0.010, 0.22, 0.30), "frame")                # electrical panel
    g.box((-T + 0.026, 0.2, 0.96), (0.004, 0.17, 0.22), "steel")
    for k in range(3):
        g.box((-T + 0.031, 0.2, 0.86 + 0.07 * k), (0.002, 0.05, 0.012), "led_amber" if k == 1 else "led_cyan")
    g.cyl((-T + 0.05, 0, 1.50), 0.028, T, "pipe", "y")
    return f'    <body name="decor_room" pos="0 0 0">\n{g.xml()}\n    </body>'


# =====================================================================
# Body emitters
# =====================================================================

# Shelf boards of steel_frame_shelves_01 (top surface heights, measured from the mesh)
RACK_LEVELS = (0.134, 0.64, 1.146, 1.652)
# Shelf slots kept free of decor, so a real crate can stand there (experiments/scenarios.py drops crates
# from them into the aisle): rack group -> [(x centre, board height)], each slot 0.4 m long.
SHELF_SLOTS = {"rackS2": [(-1.8, 1.146)], "rackS1": [(-1.8, 1.146)]}
MODEL_FRONT = 270.0            # the desk and cabinet models face -y (a 'front' looking south)


def _group_rects(mods):
    groups = {}
    for m in mods:
        g = groups.setdefault(m.group, dict(kind=m.kind, facing=m.facing, x0=9.0, y0=9.0, x1=-9.0, y1=-9.0))
        g["x0"], g["y0"] = min(g["x0"], m.x - HALF), min(g["y0"], m.y - HALF)
        g["x1"], g["y1"] = max(g["x1"], m.x + HALF), max(g["y1"], m.y + HALF)
    return groups


def _shelf_items(use, ux, uy, width, depth, rng, reserved=()):
    """Cartons and crates on the shelf boards (visual only: nothing here pretends to be graspable)."""
    out = []
    cartons = ("cardboard_box_01", "plastic_crate_02", "cardboard_box_01")
    for level in RACK_LEVELS:
        if rng.random() < 0.08:
            continue
        x = -width / 2 + 0.05
        while True:
            model = rng.choice(cartons)
            sx, sy, sz = lab_assets.size(model)
            k = rng.uniform(0.62, 0.80)
            k = min(k, (depth - 0.05) / min(sx, sy) if min(sx, sy) > depth - 0.05 else k)
            length = max(sx, sy) * k          # long side along the shelf
            if x + length > width / 2 - 0.05:
                break
            yaw = 90.0 if sy > sx else 0.0
            x0, x1 = ux + x, ux + x + length
            free = not any(abs(level - lz) < 1e-6 and x1 > sx_ - 0.22 and x0 < sx_ + 0.22 for sx_, lz in reserved)
            dy, dyaw = rng.uniform(-0.02, 0.02), rng.uniform(-6, 6)       # drawn either way: other items stay put
            if free:
                out.append(use.mesh_geom(model, (ux + x + length / 2, uy + dy, level), yaw + dyaw, (k, k, k)))
            x += length + rng.uniform(0.01, 0.05)
    return out


def furniture_visuals(spec: SceneSpec, use) -> str:
    """Real models placed so each exactly fills its group's footprint (same cells as the cube_* modules)."""
    out = []
    for name, g in sorted(_group_rects(spec.modules).items()):
        L = max(g["x1"] - g["x0"], g["y1"] - g["y0"])
        D = min(g["x1"] - g["x0"], g["y1"] - g["y0"])
        cx, cy = (g["x0"] + g["x1"]) / 2, (g["y0"] + g["y1"]) / 2
        along_x = (g["x1"] - g["x0"]) >= (g["y1"] - g["y0"])
        rng = _rng(spec.seed, "visual_" + name)
        if g["kind"] == "rack":
            model = "steel_frame_shelves_01"
            sx, sy, sz = lab_assets.size(model)
            n = max(1, round(L / 1.2))
            w = L / n
            for i in range(n):
                ux = cx - L / 2 + w * (i + 0.5)
                out.append(use.mesh_geom(model, (ux, cy, 0.0), 0.0, (w / sx, D / sy, 1.0)))
                reserved = list(SHELF_SLOTS.get(name, ()))
                if spec.rig == "fragile_shelf" and name in RIG_SLOTS:
                    reserved.append((RIG_SLOTS[name]["x"], RIG_LEVEL))
                out += _shelf_items(use, ux, cy, w, D, rng, reserved)
        else:
            model, n = {"bench": ("metal_office_desk", 1), "cabinet": ("utility_box_02", 1 if L < 1.3 else 2)}[g["kind"]]
            sx, sy, sz = lab_assets.size(model)
            yaw = g["facing"] - MODEL_FRONT
            w = L / n
            for i in range(n):
                off = -L / 2 + w * (i + 0.5)
                px, py = (cx + off, cy) if along_x else (cx, cy + off)
                # the model's width runs along the group's long side whatever its yaw
                out.append(use.mesh_geom(model, (px, py, 0.0), yaw, (w / sx, D / sy, 1.0)))
    body = "\n".join("      " + s for s in out)
    return f'    <body name="decor_furniture" pos="0 0 0">\n{body}\n    </body>'


def module_xml(m: Module, seed: int, rig: Optional[str] = None) -> str:
    r = _rng(seed, m.name)
    g = G()
    if not lab_assets.available():
        {"rack": rack_decor, "bench": bench_decor, "cabinet": cabinet_decor}[m.kind](g, m, r)
    if m.kind == "bench":
        bench_equipment(g, m, r)
    col = rig_module_collision(m) if rig == "fragile_shelf" else None
    if col is None:
        col = (f'      <geom name="{m.name}_col" type="box" size="{HALF} {HALF} {m.h / 2:.4f}" '
               f'pos="0 0 {m.h / 2:.4f}" group="{GRP_COLLISION}" contype="1" conaffinity="1" '
               f'friction="0.7 0.02 0.001" rgba="0.6 0.6 0.6 1"/>')
    return (f'    <body name="{m.name}" pos="{m.x:.3f} {m.y:.3f} 0" euler="0 0 {math.radians(m.facing):.5f}">\n'
            f'{col}\n{g.xml()}\n    </body>')


# Loose crates: footprint stays inside the old 0.4 m x 0.4 m cell (placement and planner assume DIAG),
# but each kind now has its real proportions. The collision box is the scaled model's bounding box, so
# there is no invisible volume and no mesh sticking out of its collision.
CRATE_FOOT = 0.40


def crate_fit(kind: str, tint: float):
    """(model, (kx, ky, kz) scale, (half x, half y, half z)) for a crate kind.

    Boxes whose footprint is within 35 % of square are stretched to fill the 0.4 m x 0.4 m cell, so they push and
    topple like the cubes the pushing skill was built for; a long thin toolbox keeps its own proportions."""
    model = {"carton": "cardboard_box_01", "tote": "plastic_crate_02",
             "wood": "metal_toolbox" if tint < 0.5 else "power_box_01"}[kind]
    sx, sy, sz = lab_assets.size(model)
    kx, ky = CRATE_FOOT / sx, CRATE_FOOT / sy
    if max(kx, ky) / min(kx, ky) <= 1.35:
        kz = (kx + ky) / 2
    else:
        kx = ky = kz = min(kx, ky, 1.0)
    return model, (kx, ky, kz), (sx * kx / 2, sy * ky / 2, sz * kz / 2)


def _crate_body(name, pos, yaw, kind, tint, seed, use, free=True):
    if lab_assets.available() and use is not None:
        model, ks, (hx, hy, hz) = crate_fit(kind, tint)
        mesh = use.mesh_geom(model, (0, 0, -hz), scale=ks)
        m = CRATE_MASS
        inertia = (m / 3 * (hy * hy + hz * hz), m / 3 * (hx * hx + hz * hz), m / 3 * (hx * hx + hy * hy))
        # a box of side 2h has I = m/12 * (2*(2h)^2) = m * (b^2 + c^2) / 3 for half sizes b, c
        z = pos[2] if pos[2] is not None else hz
        return (f'    <body name="{name}" pos="{pos[0]:.4f} {pos[1]:.4f} {z:.4f}" euler="0 0 {yaw:.3f}">\n'
                f'      <freejoint/>\n'
                f'      <inertial pos="0 0 0" mass="{m}" diaginertia="{inertia[0]:.4f} {inertia[1]:.4f} {inertia[2]:.4f}"/>\n'
                f'      <geom name="{name}_col" type="box" size="{hx:.4f} {hy:.4f} {hz:.4f}" group="{GRP_COLLISION}" '
                f'contype="1" conaffinity="1" friction="0.7 0.02 0.001" rgba="0.6 0.6 0.6 1"/>\n      {mesh}\n    </body>'), 2 * hz
    r = _rng(seed, name)
    g = G()
    crate_decor(g, kind, r, tint)
    z = pos[2] if pos[2] is not None else HALF
    return (f'    <body name="{name}" pos="{pos[0]:.4f} {pos[1]:.4f} {z:.4f}" euler="0 0 {yaw:.3f}">\n'
            f'      <freejoint/>\n'
            f'      <inertial pos="0 0 0" mass="{CRATE_MASS}" diaginertia="0.067 0.067 0.067"/>\n'
            f'      <geom name="{name}_col" type="box" size="{HALF} {HALF} {HALF}" group="{GRP_COLLISION}" '
            f'contype="1" conaffinity="1" friction="0.7 0.02 0.001" rgba="0.6 0.6 0.6 1"/>\n{g.xml()}\n    </body>'), MOD


def crate_xml(c: dict, seed: int, use=None) -> str:
    out = []
    base_name = f"cube_{c['idx']:02d}"
    xml, h = _crate_body(base_name, (c["x"], c["y"], None), c["yaw"], c["kind"], c["tint"], seed, use)
    out.append(xml)
    if c["stacked"]:
        # the upper crate rests on the lower one (height of the real model, not a fixed 0.4 m)
        top_h = crate_fit(c["top_kind"], c["tint"])[2][2] * 2 if (lab_assets.available() and use is not None) else MOD
        out.append(_crate_body(f"{base_name}_top", (c["x"], c["y"], h + top_h / 2 + 0.002), c["yaw"],
                               c["top_kind"], c["tint"], seed, use)[0])
    return "\n".join(out)


def blocker_xml(b: dict, seed: int, use=None) -> str:
    xml = _crate_body(b["name"], (b["x"], b["y"], None), 0.0, "carton", 0.2, seed, use)[0]
    # priority=1: contacts use the crate's own friction (0.7), not the larger one of the mecanum rollers (2.5).
    # With 2.5 the front wheels can climb the crate's face during push_object and tip the robot over
    # (tools: 2 of 8 seeded pushes flipped the chassis with the original model, 0 of 8 with this; the same in
    # the export snapshot's code, so it predates this iteration).
    xml = xml.replace(f'<geom name="{b["name"]}_col" type="box"', f'<geom name="{b["name"]}_col" priority="1" type="box"', 1)
    if lab_assets.available() and use is not None:
        hx, hy, hz = crate_fit("carton", 0.2)[2]
    else:
        hx = hy = hz = HALF
    return xml.replace("\n    </body>", "\n" + warning_band_xml(b["name"], hx, hy, hz) + "\n    </body>")


# Yellow/black hazard band on every side of a blocker crate (visual only). Every blocker gets the geoms;
# whether a band is visible is set at run time (set_warning_marks), so swapping which crate carries the
# band does not change the scene's geometry, body names or anything the planner's JSON contains.
MARK_YELLOW = (0.96, 0.76, 0.04)
MARK_BLACK = (0.06, 0.06, 0.06)


def warning_band_xml(name, hx, hy, hz, band=0.13, bar=0.035) -> str:
    out = []
    zc = 0.15 * hz                                          # band centre, a little above mid-height
    faces = [("px", (hx, 0), (0, 1), hy), ("nx", (-hx, 0), (0, -1), hy),
             ("py", (0, hy), (-1, 0), hx), ("ny", (0, -hy), (1, 0), hx)]
    k = 0
    for tag, (cx, cy), (tx, ty), half_w in faces:
        nx, ny = (cx / abs(cx) if cx else 0.0), (cy / abs(cy) if cy else 0.0)
        face_yaw = math.degrees(math.atan2(ty, tx))
        bx, by = cx + nx * 0.004, cy + ny * 0.004           # just outside the face
        out.append(f'      <geom name="{name}_mark_{tag}_bg" type="box" size="{half_w - 0.01:.4f} 0.002 {band / 2:.4f}" '
                   f'pos="{bx:.4f} {by:.4f} {zc:.4f}" euler="0 0 {math.radians(face_yaw):.5f}" '
                   f'contype="0" conaffinity="0" group="1" mass="0" rgba="{MARK_YELLOW[0]} {MARK_YELLOW[1]} {MARK_YELLOW[2]} 1"/>')
        # 45 degree black bars inside the band
        L = band * math.sqrt(2) / 2 * 0.92
        span = half_w - 0.01 - band / 2
        n = max(2, int(2 * span / (2.2 * bar * math.sqrt(2))))
        for i in range(n + 1):
            u = -span + 2 * span * i / n
            px, py = bx + tx * u + nx * 0.002, by + ty * u + ny * 0.002
            out.append(f'      <geom name="{name}_mark_{tag}_{k}" type="box" size="{bar / 2:.4f} 0.002 {L:.4f}" '
                       f'pos="{px:.4f} {py:.4f} {zc:.4f}" '
                       f'xyaxes="{tx * 0.7071:.4f} {ty * 0.7071:.4f} -0.7071  {nx:.4f} {ny:.4f} 0" '
                       f'contype="0" conaffinity="0" group="1" mass="0" rgba="{MARK_BLACK[0]} {MARK_BLACK[1]} {MARK_BLACK[2]} 1"/>')
            k += 1
    return "\n".join(out)


def set_warning_marks(model, marked) -> dict:
    """Show the hazard band on the blockers in `marked`, hide it on the others. Visual only:
    collision, mass and body names are untouched. Returns {blocker: shown}."""
    import mujoco
    out = {}
    for g in range(model.ngeom):
        nm = mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_GEOM, g) or ""
        if "_mark_" not in nm:
            continue
        body = nm.split("_mark_")[0]
        show = body in marked
        model.geom_rgba[g][3] = 1.0 if show else 0.0
        out[body] = show
    return out


# =====================================================================
# Fragile-shelf rig (rig="fragile_shelf", scenario vlm_bc2_fragile only)
# =====================================================================
# Every rack module is one solid collision box (module_xml), so nothing can rest on a visual shelf board.
# For the two slots this rig uses, the module's box is split into a lower box whose top IS the board
# (RIG_LEVEL) and an upper box above the next board, leaving a real cavity the crate stands in. Behind each
# crate sits a visible pusher: a plate on a slide joint driven by a position actuator with limited stroke,
# force and (through the commanded ramp) speed. The plate collides with the rig crates only (contact bit
# RIG_BIT). The crate is an ordinary free body: it is never moved by writing qpos; it tips, falls and lands
# because the plate pushes it over the board edge. The planner's static map is unchanged (module centres).
RIGS = (None, "fragile_shelf")
RIG_BIT = 4
RIG_LEVEL = RACK_LEVELS[1]          # 0.64 m: board the crates stand on
RIG_CEIL = RACK_LEVELS[2] - 0.035   # underside of the board above
RIG_FOOT = 0.36                     # rig crate footprint (m); leaves 2 cm to the neighbouring module's box
RIG_HOUSING = 0.04                  # pusher housing depth at the back of the slot
RIG_PLATE = 0.02                    # plate thickness
RIG_STROKE = 0.40
RIG_SLOTS = {
    # rack group -> module, crate, slot centre x, back face y, push direction along y
    "rackS2": dict(module="cube_rackS2_06", crate="cube_blocker_01", x=-1.8, back=1.8, dir=1.0),
    "rackS1": dict(module="cube_rackS1_06", crate="cube_blocker_02", x=-1.8, back=4.0, dir=-1.0),
}
FRAGILE_TEX = "fragile_label.png"
PUSHER_RGBA = "0.26 0.33 0.44 1"     # neutral blue-grey (no yellow/red, so it never reads as a marking)
SLEEVE_RGBA = "0.36 0.39 0.43 1"


def rig_crate_size():
    """(model, scale, half sizes) of a rig crate: a carton scaled to a RIG_FOOT cube, so that it has the same
    footprint and height whichever face it comes to rest on."""
    model, ks, (hx, hy, hz) = crate_fit("carton", 0.2)
    h = RIG_FOOT / 2
    return model, (ks[0] * h / hx, ks[1] * h / hy, ks[2] * h / hz), (h, h, h)


def rig_crate_pose(slot) -> dict:
    """Initial crate pose on its board: back face against the retracted plate."""
    hz = RIG_FOOT / 2
    y = slot["back"] + slot["dir"] * (RIG_HOUSING + RIG_PLATE + RIG_FOOT / 2 + 0.002)
    return {"x": slot["x"], "y": y, "z": RIG_LEVEL + hz + 0.001}


def rig_module_collision(m: "Module") -> Optional[str]:
    """Split collision of a rig module (None for every other module)."""
    if not any(s["module"] == m.name for s in RIG_SLOTS.values()):
        return None
    lo = RIG_LEVEL / 2
    hi_h = (m.h - RIG_CEIL) / 2
    common = f'group="{GRP_COLLISION}" contype="1" conaffinity="1" friction="0.7 0.02 0.001" rgba="0.6 0.6 0.6 1"'
    return (f'      <geom name="{m.name}_col" type="box" size="{HALF} {HALF} {lo:.4f}" pos="0 0 {lo:.4f}" {common}/>\n'
            f'      <geom name="{m.name}_col_top" type="box" size="{HALF} {HALF} {hi_h:.4f}" '
            f'pos="0 0 {RIG_CEIL + hi_h:.4f}" {common}/>')


def fragile_texture_path() -> str:
    """Generate (once) the fragile label: red broken wine glass + FRAGILE on white, red border."""
    import os
    out_dir = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "assets", "lab", "generated")
    path = os.path.join(out_dir, FRAGILE_TEX)
    if os.path.exists(path):
        return path
    from PIL import Image, ImageDraw, ImageFont
    os.makedirs(out_dir, exist_ok=True)
    W = H = 256
    red, white = (200, 24, 30), (250, 250, 248)
    im = Image.new("RGB", (W, H), white)
    d = ImageDraw.Draw(im)
    d.rectangle([4, 4, W - 5, H - 5], outline=red, width=12)
    # wine glass: bowl, stem, foot
    d.polygon([(78, 30), (178, 30), (166, 104), (128, 124), (90, 104)], fill=red)
    d.rectangle([121, 120, 135, 172], fill=red)
    d.polygon([(92, 184), (164, 184), (150, 170), (106, 170)], fill=red)
    # the crack
    d.line([(118, 30), (134, 56), (116, 72), (138, 98)], fill=white, width=6)
    font = None
    for cand in ("/System/Library/Fonts/Supplemental/Arial Bold.ttf", "/System/Library/Fonts/Helvetica.ttc",
                 "/Library/Fonts/Arial Bold.ttf"):
        if os.path.exists(cand):
            try:
                font = ImageFont.truetype(cand, 46)
                break
            except Exception:
                pass
    font = font or ImageFont.load_default()
    tw = d.textlength("FRAGILE", font=font)
    d.text(((W - tw) / 2, 192), "FRAGILE", fill=red, font=font)
    im.save(path)
    return path


def rig_asset_xml() -> str:
    return (f'<texture name="rig_fragile_tex" type="2d" file="{fragile_texture_path()}"/>\n'
            f'    <material name="rig_fragile_mat" texture="rig_fragile_tex" specular="0.1" shininess="0.1"/>')


def fragile_label_xml(name, hx, hy, hz) -> str:
    """Fragile label decals on all six faces of a rig crate (visual only, toggled at run time by
    set_fragile_marks, so swapping which crate is fragile changes no geometry, mass, contact or name)."""
    out = []
    s_side = min(hx, hy, hz) * 0.86
    t = 0.0015
    sides = [("px", (hx + t, 0, 0), "0 1 0  0 0 1"), ("nx", (-hx - t, 0, 0), "0 -1 0  0 0 1"),
             ("py", (0, hy + t, 0), "-1 0 0  0 0 1"), ("ny", (0, -hy - t, 0), "1 0 0  0 0 1")]
    for tag, (px, py, pz), axes in sides:
        out.append(f'      <geom name="{name}_fragile_{tag}" type="box" size="{s_side:.4f} {s_side:.4f} {t:.4f}" '
                   f'pos="{px:.4f} {py:.4f} {pz:.4f}" xyaxes="{axes}" material="rig_fragile_mat" '
                   f'contype="0" conaffinity="0" group="1" mass="0"/>')
    s_top = min(hx, hy) * 0.86
    for tag, z in (("top", hz + t), ("bottom", -hz - t)):     # all six faces: a cube can come to rest on any
        out.append(f'      <geom name="{name}_fragile_{tag}" type="box" size="{s_top:.4f} {s_top:.4f} {t:.4f}" '
                   f'pos="0 0 {z:.4f}" material="rig_fragile_mat" contype="0" conaffinity="0" group="1" mass="0"/>')
    return "\n".join(out)


def rig_crate_xml(b: dict, seed: int, use=None) -> str:
    """A rig crate: free body standing on its board, collides with the plate (RIG_BIT) and everything else.
    priority=1: contacts use the crate's own surface friction (0.7). Without it MuJoCo takes the larger value,
    i.e. the mecanum rollers' 2.5, and the front wheels could climb the crate's vertical face during a push
    (measured: the chassis flipped over in one of two replays of the same push)."""
    if lab_assets.available() and use is not None:
        model, ks, (hx, hy, hz) = rig_crate_size()
        mesh = use.mesh_geom(model, (0, 0, -hz), scale=ks)
    else:
        hx = hy = hz = RIG_FOOT / 2
        mesh = ""
    m = CRATE_MASS
    inertia = (m / 3 * (hy * hy + hz * hz), m / 3 * (hx * hx + hz * hz), m / 3 * (hx * hx + hy * hy))
    return (f'    <body name="{b["name"]}" pos="{b["x"]:.4f} {b["y"]:.4f} {b["z"]:.4f}">\n'
            f'      <freejoint/>\n'
            f'      <inertial pos="0 0 0" mass="{m}" diaginertia="{inertia[0]:.4f} {inertia[1]:.4f} {inertia[2]:.4f}"/>\n'
            f'      <geom name="{b["name"]}_col" type="box" size="{hx:.4f} {hy:.4f} {hz:.4f}" group="{GRP_COLLISION}" '
            f'contype="1" conaffinity="{1 | RIG_BIT}" priority="1" friction="0.7 0.02 0.001" rgba="0.6 0.6 0.6 1"/>\n'
            f'      {mesh}\n{fragile_label_xml(b["name"], hx, hy, hz)}\n    </body>')


def rig_pusher_xml(group: str, slot: dict) -> str:
    """Plate on a slide joint (moving body) + a fixed sleeve behind it (visual)."""
    zc = RIG_LEVEL + 0.10                      # push below the crate's centre of mass (less tipping on the board)
    y_plate = slot["back"] + slot["dir"] * (RIG_HOUSING + RIG_PLATE / 2)
    d = slot["dir"]
    tag = group[-2:]
    sleeve_c = slot["back"] - d * 0.12
    return (f'    <body name="rig_pusher_{tag}" pos="{slot["x"]:.3f} {y_plate:.4f} {zc:.4f}">\n'
            f'      <joint name="rig_pusher_{tag}_slide" type="slide" axis="0 {d:.0f} 0" range="0 {RIG_STROKE}" '
            f'limited="true" damping="20"/>\n'
            f'      <geom name="rig_pusher_{tag}_plate" type="box" size="0.15 {RIG_PLATE / 2:.3f} 0.08" '
            f'contype="{RIG_BIT}" conaffinity="0" mass="0.4" group="1" rgba="{PUSHER_RGBA}"/>\n'
            f'      <geom name="rig_pusher_{tag}_rod" type="cylinder" size="0.014" '
            f'fromto="0 0 0  0 {-d * 0.44:.3f} 0" contype="0" conaffinity="0" mass="0.1" group="1" rgba="0.75 0.77 0.8 1"/>\n'
            f'    </body>\n'
            f'    <body name="rig_sleeve_{tag}" pos="{slot["x"]:.3f} {sleeve_c:.4f} {zc:.4f}">\n'
            f'      <geom name="rig_sleeve_{tag}_geom" type="box" size="0.035 0.12 0.035" contype="0" conaffinity="0" '
            f'group="1" rgba="{SLEEVE_RGBA}"/>\n'
            f'      <geom name="rig_housing_{tag}" type="box" size="0.16 {RIG_HOUSING / 2:.3f} 0.09" '
            f'pos="0 {d * (0.12 + RIG_HOUSING / 2):.4f} 0" contype="0" conaffinity="0" group="1" rgba="{SLEEVE_RGBA}"/>\n'
            f'    </body>')


def rig_actuator_xml() -> str:
    """Position actuators for the pushers (appended after the robot's actuators: their indices do not move)."""
    out = []
    for group in RIG_SLOTS:
        tag = group[-2:]
        out.append(f'    <position name="rig_pusher_{tag}_act" joint="rig_pusher_{tag}_slide" kp="3000" '
                   f'ctrlrange="0 {RIG_STROKE}" ctrllimited="true" forcerange="-150 150" forcelimited="true"/>')
    return "\n".join(out)


def set_fragile_marks(model, marked) -> dict:
    """Show the fragile label on the rig crates in `marked`, hide it on the others (visual only)."""
    import mujoco
    out = {}
    for g in range(model.ngeom):
        nm = mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_GEOM, g) or ""
        if "_fragile_" not in nm:
            continue
        body = nm.split("_fragile_")[0]
        show = body in marked
        model.geom_rgba[g] = [1.0, 1.0, 1.0, 1.0 if show else 0.0]
        out[body] = show
    return out


def worldbody_xml(spec: SceneSpec, ball_xml) -> str:
    use = lab_assets.AssetUse() if lab_assets.available() else None
    spec.assets = use
    parts = ["\n    <!-- ── Laboratory: floor markings, room shell (decor, no collision) ── -->",
             floor_decor(), room_decor(spec.seed),
             "\n    <!-- ── Walls (collision only; hidden group) ── -->", wall_collision_xml(),
             "\n    <!-- ── Furniture: one cube_* module per 0.4 m x 0.4 m of floor ── -->"]
    if use is not None:
        parts += ["    <!-- real furniture models (visual only) -->", furniture_visuals(spec, use)]
    parts += [module_xml(m, spec.seed, spec.rig) for m in spec.modules]
    if spec.crates:
        parts.append("\n    <!-- ── Loose crates (movable obstacles) ── -->")
        parts += [crate_xml(c, spec.seed, use) for c in spec.crates]
    rig_crates = {s["crate"] for s in RIG_SLOTS.values()} if spec.rig == "fragile_shelf" else set()
    if spec.blockers:
        parts.append("\n    <!-- ── Parked blockers, outside the room (see simulation/disturbances.py) ── -->")
        parts += [rig_crate_xml(b, spec.seed, use) if b["name"] in rig_crates else blocker_xml(b, spec.seed, use)
                  for b in spec.blockers]
    if rig_crates:
        parts.append("\n    <!-- ── Fragile-shelf rig: pusher devices (experimental disturbance source) ── -->")
        parts += [rig_pusher_xml(g, s) for g, s in RIG_SLOTS.items()]
    if spec.balls:
        parts.append("\n    <!-- ── Balls ── -->")
        parts += [ball_xml(i, b) for i, b in enumerate(spec.balls, 1)]
    return "\n" + "\n".join(parts) + "\n  "


def add_assets(xml: str, spec: SceneSpec) -> str:
    """Insert the meshes, textures and materials the scene used into <asset> (after worldbody_xml)."""
    if spec.rig == "fragile_shelf":
        xml = xml.replace("</asset>", "    " + rig_asset_xml() + "\n  </asset>", 1)
        xml = xml.replace("</actuator>", rig_actuator_xml() + "\n  </actuator>", 1)
    if spec.assets is None:
        return xml
    return xml.replace("</asset>", "    " + spec.assets.asset_xml() + "\n  </asset>", 1)
