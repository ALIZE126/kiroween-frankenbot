"""CC0 mesh and texture assets for the lab (assets/lab, see assets/lab/LICENSES.md).

Everything here is VISUAL. Collision geometry stays in lab_scene.py (simple boxes in the hidden group), so the
planner, the hidden collision boxes and the cube_* naming never depend on a mesh.

If assets/lab is missing, or LAB_PROCEDURAL=1 is set, `available()` is False and lab_scene falls back to the
original procedural primitives. Paths in the XML are absolute so any working directory works.
"""
from __future__ import annotations

import json
import os
from dataclasses import dataclass, field
from typing import Dict, Optional, Tuple

ASSET_DIR = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "assets", "lab")
_REG: Optional[dict] = None


def registry() -> dict:
    global _REG
    if _REG is None:
        with open(os.path.join(ASSET_DIR, "registry.json")) as f:
            _REG = json.load(f)
    return _REG


def available() -> bool:
    if os.environ.get("LAB_PROCEDURAL") == "1":
        return False
    return os.path.exists(os.path.join(ASSET_DIR, "registry.json"))


def size(name: str) -> Tuple[float, float, float]:
    return tuple(registry()["models"][name]["size_m"])


def _p(rel: str) -> str:
    return os.path.join(ASSET_DIR, rel)


@dataclass
class AssetUse:
    """Meshes (per distinct scale) and surface textures a scene ends up using."""
    meshes: Dict[str, str] = field(default_factory=dict)       # asset name -> <mesh .../>
    models: set = field(default_factory=set)                   # models whose texture/material are needed

    def mesh_geom(self, model: str, pos, yaw_deg: float = 0.0, scale=(1.0, 1.0, 1.0), cls: str = "decor",
                  material: Optional[str] = None) -> str:
        """A visual mesh geom. `pos` is where the model's bottom centre goes (body-local)."""
        sx, sy, sz = scale
        key = f"m_{model}_{sx:.3f}_{sy:.3f}_{sz:.3f}".replace(".", "p")
        if key not in self.meshes:
            self.meshes[key] = (f'<mesh name="{key}" file="{_p(registry()["models"][model]["mesh"])}" '
                                f'scale="{sx:.4f} {sy:.4f} {sz:.4f}"/>')
        self.models.add(model)
        eu = f' euler="0 0 {yaw_deg * 3.14159265 / 180:.5f}"' if yaw_deg else ""
        return (f'<geom class="{cls}" type="mesh" mesh="{key}" material="{material or "lab_m_" + model}" '
                f'pos="{pos[0]:.4f} {pos[1]:.4f} {pos[2]:.4f}"{eu}/>')

    def asset_xml(self) -> str:
        lines = []
        for model in sorted(self.models):
            reg = registry()["models"][model]
            lines.append(f'<texture name="lab_t_{model}" type="2d" file="{_p(reg["texture"])}"/>')
            lines.append(f'<material name="lab_m_{model}" texture="lab_t_{model}" specular="0.12" shininess="0.25"/>')
        lines += self.meshes.values()
        return "\n    ".join(lines)


def surface_asset_xml() -> str:
    """Floor, wall and metal textures as materials (always available once the assets exist)."""
    reg = registry()["textures"]
    return "\n    ".join([
        f'<texture name="lab_t_floor" type="2d" file="{_p(reg["floor"]["texture"])}"/>',
        f'<texture name="lab_t_wall" type="2d" file="{_p(reg["wall"]["texture"])}"/>',
        f'<texture name="lab_t_metal" type="2d" file="{_p(reg["metal"]["texture"])}"/>',
        # tile sizes are real-world: floor 1.25 m, wall 2 m, metal 1 m (texrepeat is per metre with texuniform)
        '<material name="lab_floor_tex" texture="lab_t_floor" texuniform="true" texrepeat="0.8 0.8" '
        'specular="0.35" shininess="0.5" reflectance="0.06"/>',
        '<material name="lab_wall_tex" texture="lab_t_wall" texuniform="true" texrepeat="0.5 0.5" '
        'specular="0.04" shininess="0.1"/>',
        '<material name="lab_metal_tex" texture="lab_t_metal" texuniform="true" texrepeat="1 1" '
        'specular="0.5" shininess="0.5"/>',
    ])
