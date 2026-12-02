"""Camera frames for the orchestrator (HALO feeds its orchestrator the
robot's egocentric image; here we render the model's named cameras).

Rendering uses MuJoCo's offscreen Renderer and must run on the thread
that steps the simulation (the GL context belongs to the creating
thread). PNG encoding is pure stdlib, so there is no Pillow dependency.

Any rendering problem disables vision and logs why; it never raises
into the control loop.
"""

from __future__ import annotations

import struct
import threading
import time
import zlib
from dataclasses import dataclass
from typing import Dict, List, Sequence

import mujoco
import numpy as np

# What each camera shows, sent to the model alongside the images.
CAMERA_HELP = {
    "overview": "fixed third-person view of the whole arena from outside; "
                "balls are only a few pixels wide and often invisible",
    "chassis_fp": "first-person view from the robot body, looking forward",
    "gripper_cam": "wrist camera on the gripper; shows the floor and ball only "
                   "when the arm is lowered, otherwise mostly sky",
    "follow_cam": "third-person view from behind the robot",
}

PURPOSES = ("next", "recovery", "speculative")


@dataclass
class Frame:
    camera: str
    label: str
    png: bytes
    width: int
    height: int
    sim_time: float


def encode_png(rgb: np.ndarray) -> bytes:
    """8-bit RGB array (H, W, 3) -> PNG bytes (stdlib only)."""
    h, w, c = rgb.shape
    if c != 3 or rgb.dtype != np.uint8:
        raise ValueError("expected uint8 RGB image")
    rows = np.zeros((h, 1 + w * 3), dtype=np.uint8)      # filter byte 0 per row
    rows[:, 1:] = rgb.reshape(h, w * 3)

    def chunk(tag: bytes, data: bytes) -> bytes:
        body = tag + data
        return (struct.pack(">I", len(data)) + body
                + struct.pack(">I", zlib.crc32(body) & 0xFFFFFFFF))

    return (b"\x89PNG\r\n\x1a\n"
            + chunk(b"IHDR", struct.pack(">IIBBBBB", w, h, 8, 2, 0, 0, 0))
            + chunk(b"IDAT", zlib.compress(rows.tobytes(), 6))
            + chunk(b"IEND", b""))


class FrameGrabber:
    def __init__(self, model, data, cameras: Dict[str, Sequence[str]],
                 width: int = 448, height: int = 280):
        for purpose, names in cameras.items():
            if purpose not in PURPOSES:
                raise ValueError(f"unknown vision purpose {purpose!r}")
            for name in names:
                if mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_CAMERA, name) < 0:
                    avail = [mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_CAMERA, i)
                             for i in range(model.ncam)]
                    raise ValueError(f"camera {name!r} not in model (available: {avail})")
        if not (16 <= width <= model.vis.global_.offwidth
                and 16 <= height <= model.vis.global_.offheight):
            raise ValueError(f"image size {width}x{height} outside the model's offscreen "
                             f"buffer ({model.vis.global_.offwidth}x{model.vis.global_.offheight})")
        self.model, self.data = model, data
        self.cameras = {p: list(cameras.get(p, [])) for p in PURPOSES}
        self.width, self.height = int(width), int(height)
        self.enabled = True
        self.error = None
        self._renderer = None
        self._thread = None

    def capture(self, purpose: str) -> List[Frame]:
        if not self.enabled:
            return []
        names = self.cameras.get(purpose, [])
        if not names:
            return []
        try:
            if self._renderer is None:
                self._thread = threading.get_ident()
                self._renderer = mujoco.Renderer(self.model, self.height, self.width)
            elif threading.get_ident() != self._thread:
                raise RuntimeError("renderer used from a different thread than it was created on")
            frames = []
            t = float(self.data.time)
            for name in names:
                self._renderer.update_scene(self.data, camera=name)
                img = np.ascontiguousarray(self._renderer.render())
                frames.append(Frame(camera=name, label=f"{name} (sim t={t:.1f}s)",
                                    png=encode_png(img), width=self.width,
                                    height=self.height, sim_time=t))
            return frames
        except Exception as e:     # GL problems, wrong thread, ...
            self.enabled = False
            self.error = f"{type(e).__name__}: {e}"
            print(f"[vision] disabled: {self.error}")
            return []

    def close(self):
        if self._renderer is not None:
            try:
                self._renderer.close()
            except Exception:
                pass
            self._renderer = None

    def describe(self) -> str:
        return (f"{self.width}x{self.height}, next={self.cameras['next']}, "
                f"recovery={self.cameras['recovery']}, speculative={self.cameras['speculative']}")
