"""Camera input for the High-Level Agent (the VLM behind --brain planner).

One RGB frame from the robot-mounted `vlm_front` camera goes with a `plan` or `escalation` request.
It is rendered by MuJoCo's offscreen renderer from the simulation state, never from the dashboard
or the viewer window, so it carries no task queue, counters or debug text.

Threading: capture() must run on the thread that steps the simulation (it owns the GL context and
reads mjData). It returns an immutable FrameSnapshot holding PNG bytes and metadata; the network
thread only ever sees that snapshot.

Labels: the only things drawn into the image are the neutral object id and a thin white outline of the
visible pixels of each movable crate and floor ball that is actually visible in the frame (visibility from a segmentation render of the
same camera, so an occluded object is never labelled). The anchor point comes from simulator
positions; the label says nothing about what the object is or whether it may be moved.
"""

from __future__ import annotations

import itertools
import threading
import time
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple

import mujoco
import numpy as np

from frankenbot.agent.vision import encode_png

DEFAULT_CAMERA = "vlm_front"
MIN_VISIBLE_PX = 120            # fewer visible pixels than this: the object is not labelled


class VisionError(RuntimeError):
    pass


@dataclass(frozen=True)
class FrameSnapshot:
    frame_id: str
    camera: str
    sim_time: float
    wall_time: float
    state_version: int
    task_version: int
    width: int
    height: int
    png: bytes = field(repr=False)
    labels: Tuple[str, ...] = ()                     # ids drawn into the image
    visible_px: Tuple[Tuple[str, int], ...] = ()     # (object id, visible pixel count)
    stats: Tuple[Tuple[str, float], ...] = ()        # brightness checks

    def meta(self) -> Dict:
        """What logs, the dashboard and the prompt may see (never the bytes)."""
        return {"frame_id": self.frame_id, "camera": self.camera, "sim_time": round(self.sim_time, 2),
                "state_version": self.state_version, "task_version": self.task_version,
                "size": [self.width, self.height], "png_bytes": len(self.png),
                "labelled_objects": list(self.labels), "visible_px": dict(self.visible_px),
                "image_stats": dict(self.stats)}


class VLMCamera:
    _ids = itertools.count(1)

    def __init__(self, model, data, camera: str = DEFAULT_CAMERA, width: int = 960, height: int = 540):
        if mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_CAMERA, camera) < 0:
            avail = [mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_CAMERA, i) for i in range(model.ncam)]
            raise VisionError(f"camera {camera!r} not in the model (available: {avail})")
        if not (64 <= width <= model.vis.global_.offwidth and 64 <= height <= model.vis.global_.offheight):
            raise VisionError(f"{width}x{height} exceeds the offscreen buffer "
                              f"{model.vis.global_.offwidth}x{model.vis.global_.offheight}")
        self.model, self.data = model, data
        self.camera, self.width, self.height = camera, int(width), int(height)
        self._renderer = None
        self._seg = None
        self._thread = None
        self.last_error: Optional[str] = None
        self.n_captured = 0
        # ideal-local: observer(geom_ids, focal_px, frame_id) ingests this frame's visibility into the robot's
        # WorldState and returns {sim body: track id} for what it saw; labels then show track ids only.
        # focus_handle(track id) -> sim body, to crop around objects named by track id.
        self.observer = None
        self.focus_handle = None
        self._body_geoms = self._labelled_bodies()

    def _labelled_bodies(self) -> Dict[str, List[int]]:
        """Movable crates and balls -> their geoms (for visibility counting)."""
        m = self.model
        out: Dict[str, List[int]] = {}
        for b in range(m.nbody):
            nm = mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_BODY, b) or ""
            movable = nm.startswith("cube_") and not nm.endswith("_top") and m.body_dofnum[b] == 6
            if movable or nm.startswith("ball_"):
                out[nm] = [g for g in range(m.ngeom) if m.geom_bodyid[g] == b]
        return out

    def describe(self) -> str:
        return f"camera={self.camera} {self.width}x{self.height}"

    def capture(self, state_version: int, task_version: int, focus=()) -> List[FrameSnapshot]:
        """Render one frame; if `focus` names objects visible in it, add a 3x crop of the same image
        around them (no new rendering, so the crop shows nothing the frame does not). Raises VisionError
        with the reason if the frame is unusable."""
        frame, img, boxes, text = self._capture(state_version, task_version)
        out = [frame]
        if self.focus_handle is not None:
            focus = [self.focus_handle(x) or x for x in focus]
        sel = [boxes[n] for n in focus if n in boxes]
        if sel:
            x0 = min(b[0] for b in sel); y0 = min(b[1] for b in sel)
            x1 = max(b[2] for b in sel); y1 = max(b[3] for b in sel)
            pad, q = 30, 16          # snapped to a 16 px grid: a few pixels of surface detail do not move the crop
            x0, y0 = max(0, (x0 - pad) // q * q), max(0, (y0 - pad - 20) // q * q)
            x1, y1 = min(self.width, -(-(x1 + pad) // q) * q), min(self.height, -(-(y1 + pad) // q) * q)
            crop = img[y0:y1, x0:x1]
            k = int(max(1, min(3, 640 // max(1, crop.shape[1]))))
            crop = np.ascontiguousarray(np.repeat(np.repeat(crop, k, axis=0), k, axis=1))
            out.append(FrameSnapshot(
                frame_id=frame.frame_id + "c", camera=f"{self.camera} crop of {frame.frame_id} x{k} px[{x0}:{x1},{y0}:{y1}]",
                sim_time=frame.sim_time, wall_time=frame.wall_time, state_version=frame.state_version,
                task_version=frame.task_version, width=crop.shape[1], height=crop.shape[0], png=encode_png(crop),
                labels=tuple(text.get(n, n) for n in focus if n in boxes), visible_px=frame.visible_px, stats=frame.stats))
        return out

    def _capture(self, state_version: int, task_version: int):
        if self._thread is None:
            self._thread = threading.get_ident()
        elif threading.get_ident() != self._thread:
            raise VisionError("capture() called from a thread other than the one that created the renderer")
        try:
            if self._renderer is None:
                self._renderer = mujoco.Renderer(self.model, self.height, self.width)
                self._seg = mujoco.Renderer(self.model, self.height, self.width)
                self._seg.enable_segmentation_rendering()
            sim_t = float(self.data.time)
            # visibility (segmentation of the same camera, same state)
            self._seg.update_scene(self.data, camera=self.camera)
            seg = self._seg.render()
            geom_ids = np.where(seg[..., 1] == int(mujoco.mjtObj.mjOBJ_GEOM), seg[..., 0], -1)
            counts = np.bincount(geom_ids[geom_ids >= 0].ravel(), minlength=self.model.ngeom)
            visible, anchors, boxes, masks = [], {}, {}, {}
            for name, gs in self._body_geoms.items():
                n = int(sum(counts[g] for g in gs if g < len(counts)))
                if n >= MIN_VISIBLE_PX:
                    visible.append((name, n))
                    mask = np.isin(geom_ids, gs)
                    rows, cols = np.nonzero(mask)
                    masks[name] = mask
                    boxes[name] = (int(cols.min()), int(rows.min()), int(cols.max()) + 1, int(rows.max()) + 1)
            fid = f"f{next(self._ids):04d}"
            text = {n: n for n, _ in visible}
            if self.observer is not None:
                f_px = (self.height / 2) / np.tan(np.radians(float(self.model.cam_fovy[
                    mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_CAMERA, self.camera)])) / 2)
                text = self.observer(geom_ids, f_px, fid)
                visible = [(n, c) for n, c in visible if n in text]
            anchors = self._place_labels([n for n, _ in visible], masks, boxes, text)
            # colour frame with labels on the visible objects
            self._renderer.update_scene(self.data, camera=self.camera)
            scn = self._renderer.scene
            labels = []
            for name, _n in visible:
                if scn.ngeom >= scn.maxgeom:
                    break
                u0, v0 = anchors[name]
                p = self._ray_point(u0, v0)
                bx = boxes[name]
                boxes[name] = (min(bx[0], int(u0)), min(bx[1], int(v0) - self.TEXT_H),
                               max(bx[2], int(u0 + self._text_w(text[name])) + 2), max(bx[3], int(v0)))
                g = scn.geoms[scn.ngeom]
                mujoco.mjv_initGeom(g, mujoco.mjtGeom.mjGEOM_SPHERE, np.array([0.001, 0.0, 0.0]), p,
                                    np.eye(3).flatten(), np.array([1, 1, 1, 0], dtype=np.float32))
                g.label = text[name]
                scn.ngeom += 1
                labels.append(name)
            img = np.ascontiguousarray(self._renderer.render())
            for name in labels:
                _outline(img, masks[name])
            labels = [text[n] for n in labels]
            visible = [(text[n], c) for n, c in visible]
        except VisionError:
            raise
        except Exception as e:
            self.last_error = f"{type(e).__name__}: {e}"
            raise VisionError(f"render failed: {self.last_error}") from None
        if img.shape != (self.height, self.width, 3):
            raise VisionError(f"unexpected image shape {img.shape}")
        mean, std = float(img.mean()), float(img.std())
        if mean < 8 or std < 4:
            raise VisionError(f"image looks empty (mean={mean:.1f}, std={std:.1f})")
        self.n_captured += 1
        return FrameSnapshot(
            frame_id=fid, camera=self.camera, sim_time=sim_t, wall_time=time.time(),
            state_version=int(state_version), task_version=int(task_version), width=self.width,
            height=self.height, png=encode_png(img), labels=tuple(labels), visible_px=tuple(visible),
            stats=(("mean", round(mean, 1)), ("std", round(std, 1)))), img, boxes, text

    # MuJoCo draws a label with its top-left corner TEXT_H px above the projected point and its text
    # 10.8 px per character wide (measured on this renderer, 960x540)
    CHAR_PX = 10.8
    TEXT_H = 25

    def _text_w(self, name: str) -> float:
        return len(name) * self.CHAR_PX

    def _place_labels(self, names, masks, boxes, text=None) -> Dict[str, Tuple[float, float]]:
        """For each object, the label position (u, v) next to or inside its own visible region whose text
        box covers no pixel of another labelled object and no other label. Candidates in order: inside its
        upper part, above, below, left, right; the least-overlapping one is used if none is clean."""
        placed: Dict[str, Tuple[float, float]] = {}
        taken = []
        others_all = {n: masks[n] for n in names}
        for n in sorted(names, key=lambda k: boxes[k][1]):        # top-most first
            x0, y0, x1, y1 = boxes[n]
            w, h = self._text_w((text or {}).get(n, n)), self.TEXT_H
            cx = (x0 + x1) / 2
            cands = [(cx - w / 2, y0 + h + 2), (cx - w / 2, y0 - 2), (cx - w / 2, y1 + h + 2),
                     (x0 - w - 6, (y0 + y1) / 2 + h / 2), (x1 + 6, (y0 + y1) / 2 + h / 2)]
            best = None
            for k, (u, v) in enumerate(cands):
                u = float(np.clip(u, 2, self.width - w - 2))
                v = float(np.clip(v, h + 2, self.height - 2))
                bu0, bv0, bu1, bv1 = int(u), int(v - h), int(u + w), int(v)
                score = 0
                for o, mk in others_all.items():
                    if o != n:
                        score += int(mk[bv0:bv1, bu0:bu1].sum())
                for (tu0, tv0, tu1, tv1) in taken:
                    if bu0 < tu1 and tu0 < bu1 and bv0 < tv1 and tv0 < bv1:
                        score += 10_000
                if best is None or score < best[0]:
                    best = (score, k, u, v, (bu0, bv0, bu1, bv1))
                if score == 0:
                    break
            placed[n] = (best[2], best[3])
            taken.append(best[4])
        return placed

    def _ray_point(self, u: float, v: float) -> np.ndarray:
        """A 3D point 0.4 m in front of the camera that projects to pixel (u, v)."""
        cid = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_CAMERA, self.camera)
        f = (self.height / 2) / np.tan(np.radians(float(self.model.cam_fovy[cid])) / 2)
        ray_cam = np.array([(u - self.width / 2) / f, -(v - self.height / 2) / f, -1.0])
        R = np.array(self.data.cam_xmat[cid]).reshape(3, 3)
        ray = R @ (ray_cam / np.linalg.norm(ray_cam))
        return np.array(self.data.cam_xpos[cid]) + 0.4 * ray

    def _top_z(self, name: str) -> float:
        bid = self.model.body(name).id
        z = float(self.data.xpos[bid][2])
        for g in self._body_geoms.get(name, []):
            if self.model.geom_contype[g]:
                return z + float(self.model.geom_size[g][2])
        return z + 0.05

    def close(self):
        for r in (self._renderer, self._seg):
            if r is not None:
                try:
                    r.close()
                except Exception:
                    pass
        self._renderer = self._seg = None


OUTLINE_RGB = (255, 255, 255)


def _outline(img: np.ndarray, mask: np.ndarray, width: int = 2) -> None:
    """Draw the boundary of an object's visible pixels (from the segmentation render of the same frame),
    so each id label is tied to one region. Neutral: same colour for every object, nothing about what the
    object is or may do."""
    inner = mask.copy()
    for _ in range(width):
        e = inner.copy()
        e[1:, :] &= inner[:-1, :]; e[:-1, :] &= inner[1:, :]
        e[:, 1:] &= inner[:, :-1]; e[:, :-1] &= inner[:, 1:]
        inner = e
    img[mask & ~inner] = OUTLINE_RGB


def image_content(text: str, frames: List[FrameSnapshot]) -> list:
    """OpenAI-compatible multimodal user content: the JSON text, then each frame with its id."""
    import base64
    content = [{"type": "text", "text": text}]
    for f in frames:
        what = ("an enlarged crop of the previous image (same moment, same pixels)" if " crop of " in f.camera
                else "same moment as the JSON observation")
        content.append({"type": "text", "text": f"image frame_id={f.frame_id} camera={f.camera} "
                                                f"sim_t={f.sim_time:.1f}s ({what})"})
        content.append({"type": "image_url",
                        "image_url": {"url": "data:image/png;base64," + base64.b64encode(f.png).decode("ascii")}})
    return content
