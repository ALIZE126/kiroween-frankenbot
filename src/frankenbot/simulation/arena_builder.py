"""Assemble the user's laboratory with an independently authored robot.

Only the lab layout is distributed. The historical robot and arena builder
are deliberately absent. Assets resolve relative to this installed package.
"""
from pathlib import Path
from xml.sax.saxutils import quoteattr

from . import lab_scene

CAMERA_NAMES = ["overview", "follow_cam", "chassis_fp", "gripper_cam"]
CAMERA_LABELS = {name: name.replace("_", " ") for name in CAMERA_NAMES}
DEFAULT_CUBES, DEFAULT_BALLS, MAX_CUBES, MAX_BALLS = 8, 3, 12, 20
_DEFAULT_BLOCKERS = 0
_DEFAULT_RIG = None


def set_default_layout(name):
    if name != "lab":
        raise ValueError("this extraction contains the user's lab layout only")


def set_default_blockers(n):
    global _DEFAULT_BLOCKERS
    _DEFAULT_BLOCKERS = max(0, int(n))


def set_default_rig(name):
    global _DEFAULT_RIG
    _DEFAULT_RIG = name


def _bins():
    parts = []
    for color, y, rgb in [("red", -.14, ".85 .15 .12"), ("green", 0, ".15 .65 .32"), ("blue", .14, ".2 .4 .9")]:
        parts.append(f'<body name="bin_{color}" pos="-0.10 {y} 0.12">')
        for pos, size in [("-.02 0 0", ".13 .06 .006"), ("-.15 0 .06", ".006 .06 .06"),
                          (".11 0 .06", ".006 .06 .06"), ("-.02 -.06 .06", ".13 .006 .06"),
                          ("-.02 .06 .06", ".13 .006 .06")]:
            parts.append(f'<geom type="box" pos="{pos}" size="{size}" rgba="{rgb} 1"/>')
        parts.append('</body>')
    return "\n".join(parts)


def _ball_xml(index, ball):
    name = f"ball_{index:02d}_{ball['color_name']}"
    return (f'<body name={quoteattr(name)} pos="{ball["x"]} {ball["y"]} 0.023">'
            f'<freejoint/><geom name="geom_{name}" type="sphere" size="0.022" mass="0.012" '
            f'rgba="{ball["rgba"]}" contype="1" conaffinity="3" friction="0.9 0.01 0.001"/></body>')


def build_xml(seed=42, n_cubes=8, n_balls=3, layout=None, n_blockers=None, rig=None):
    if layout not in (None, "lab"):
        raise ValueError("only the extracted lab layout is available")
    spec = lab_scene.generate(seed, n_cubes, n_balls,
                              _DEFAULT_BLOCKERS if n_blockers is None else n_blockers,
                              rig=_DEFAULT_RIG if rig is None else rig)
    template = (Path(__file__).parent.parent / "assets/robot.xml").read_text()
    xml = template.replace("<!-- BINS -->", _bins())
    xml = lab_scene.apply_look(xml)
    xml = xml.replace("</worldbody>", lab_scene.worldbody_xml(spec, _ball_xml) + "</worldbody>")
    xml = lab_scene.add_assets(xml, spec)
    welds = "".join(f'<weld name="weld_ball_{i:02d}_{b["color_name"]}" body1="gripper_base" '
                    f'body2="ball_{i:02d}_{b["color_name"]}" active="false" solref="0.005 1"/>'
                    for i, b in enumerate(spec.balls, 1))
    return xml.replace("</mujoco>", f"<equality>{welds}</equality></mujoco>")
