"""Live decision dashboard for the hierarchical agent.

A tiny stdlib HTTP server bound to 127.0.0.1 serves one static page
(dashboard.html) plus a JSON endpoint (/state) that the page polls. It
shows the orchestrator -> skills -> controllers architecture with the
active node highlighted, the LLM decision pipeline, the decision log and
the last raw LLM exchange.

Why a browser page: the MuJoCo 3.2 passive viewer has no text-overlay
API and Tk may be unavailable (see --no-gui), so this is the portable
way to put live text next to the 3D window.

Security notes
  * binds to loopback only; requests whose Host header is not
    localhost/127.0.0.1 are rejected (DNS-rebinding guard)
  * the payload never contains the API key; camera frames are served
    from /frame/<n> (images we rendered ourselves, not model output)
  * the page renders every dynamic value with textContent, because LLM
    replies are untrusted text
"""

from __future__ import annotations

import json
import secrets
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

_PAGE = Path(__file__).with_name("dashboard.html")
_PLANNER_PAGE = Path(__file__).with_name("planner_dashboard.html")
_PRESENTATION_PAGE = Path(__file__).with_name("presentation.html")
MAX_MESSAGE_CHARS = 400
MAX_BODY_BYTES = 4096
_ALLOWED_HOSTS = {"localhost", "127.0.0.1"}


def _payload(snapshot, last):
    """JSON-safe dict for /state. `last` keeps the final state visible
    after the autonomy session ends and the live snapshot is cleared."""
    if snapshot is None:
        if last is None:
            return {"live": False, "ready": False}, last
        return dict(last, live=False), last
    agent = snapshot.get("agent")
    body = {
        "ready": True,
        "live": (snapshot.get("runtime") or {}).get("status", "running") == "running",
        "state_name": snapshot.get("state_name"),
        "robot_xy": snapshot.get("robot_xy"),
        "agent": agent,       # None for the legacy FSM
        "scenario": snapshot.get("scenario"),
        "presentation": snapshot.get("presentation"),   # presentation-v1 snapshot (agent/presentation.py)
        "stale": bool(snapshot.get("stale")),
        "runtime": snapshot.get("runtime"),
        "model_exchange": snapshot.get("model_exchange"),
        "input_request": snapshot.get("input_request"),
        "physical": snapshot.get("physical"),
        "challenge": snapshot.get("challenge"),
        "recovery_decision": snapshot.get("recovery_decision"),
    }
    return body, body


class DashboardServer:
    def __init__(self, snapshot_provider, port=8765, on_message=None, scene_provider=None, presentation_home=False,
                 on_control=None):
        """on_message(text) -> (ok: bool, info: str) receives operator text from the page (planner brain)."""
        self._provider = snapshot_provider
        self._on_message = on_message
        self._scene_provider = scene_provider
        self._presentation_home = presentation_home
        self._on_control = on_control
        self.token = secrets.token_urlsafe(16)    # the page embeds it; a cross-site form cannot read it
        self._last_msg = 0.0
        self._last = None
        self._frames = []          # PNG bytes of the images the LLM last saw
        self._frame_cache = {}
        self._lock = threading.Lock()
        self._port = port
        self._httpd = None
        self.url = None

    def _state_json(self) -> bytes:
        with self._lock:
            try:
                snap = self._provider()
            except Exception:
                snap = None
            body, self._last = _payload(snap, self._last)
            if snap is not None and snap.get("frames") is not None:
                self._frames = [png for _label, png in snap["frames"]]
                for label, png in snap["frames"]:
                    self._frame_cache[label.split(" ", 1)[0]] = png
                while len(self._frame_cache) > 16:
                    self._frame_cache.pop(next(iter(self._frame_cache)))
        return json.dumps(body, default=str).encode("utf-8")

    def _post_message(self, text):
        if self._on_message is None:
            return False, "this run does not accept messages"
        with self._lock:
            now = time.time()
            if now - self._last_msg < 0.3:
                return False, "too fast"
            self._last_msg = now
        return self._on_message(text)

    def _frame(self, index):
        with self._lock:
            return self._frames[index] if 0 <= index < len(self._frames) else None

    def _input_frame(self, frame_id):
        with self._lock:
            return self._frame_cache.get(frame_id)

    def start(self):
        server = self

        class Handler(BaseHTTPRequestHandler):
            def log_message(self, *args):      # keep the console clean
                pass

            def _send(self, code, ctype, data: bytes):
                self.send_response(code)
                self.send_header("Content-Type", ctype)
                self.send_header("Content-Length", str(len(data)))
                self.send_header("Cache-Control", "no-store")
                self.send_header("X-Content-Type-Options", "nosniff")
                self.send_header(
                    "Content-Security-Policy",
                    "default-src 'none'; script-src 'unsafe-inline'; "
                    "style-src 'unsafe-inline'; connect-src 'self'; img-src 'self'")
                self.end_headers()
                self.wfile.write(data)

            def do_GET(self):
                host = (self.headers.get("Host") or "").rsplit(":", 1)[0].strip("[]")
                if host not in _ALLOWED_HOSTS:
                    self._send(403, "text/plain; charset=utf-8", b"forbidden")
                    return
                path = self.path.split("?", 1)[0]
                if path in ("/", "/index.html"):
                    page = _PRESENTATION_PAGE if server._presentation_home else _PAGE
                    html = page.read_text(encoding="utf-8").replace("__TOKEN__", server.token)
                    self._send(200, "text/html; charset=utf-8", html.encode("utf-8"))
                elif path == "/scene.png":
                    png = server._scene_provider() if server._scene_provider else None
                    self._send(200 if png else 404, "image/png" if png else "text/plain", png or b"no scene available")
                elif path == "/planner":
                    html = _PLANNER_PAGE.read_text(encoding="utf-8").replace("__TOKEN__", server.token)
                    self._send(200, "text/html; charset=utf-8", html.encode("utf-8"))
                elif path == "/presentation":
                    html = _PRESENTATION_PAGE.read_text(encoding="utf-8").replace("__TOKEN__", server.token)
                    self._send(200, "text/html; charset=utf-8", html.encode("utf-8"))
                elif path == "/state":
                    self._send(200, "application/json", server._state_json())
                elif path.startswith("/input/") and path.endswith(".png"):
                    import urllib.parse
                    png = server._input_frame(urllib.parse.unquote(path[7:-4]))
                    self._send(200 if png else 404, "image/png" if png else "text/plain", png or b"frame unavailable")
                elif path.startswith("/frame/") and path[7:].isdigit():
                    png = server._frame(int(path[7:]))
                    if png is None:
                        self._send(404, "text/plain; charset=utf-8", b"no such frame")
                    else:
                        self._send(200, "image/png", png)
                else:
                    self._send(404, "text/plain; charset=utf-8", b"not found")

            def _json(self, code, obj):
                self._send(code, "application/json", json.dumps(obj).encode("utf-8"))

            def do_POST(self):
                host = (self.headers.get("Host") or "").rsplit(":", 1)[0].strip("[]")
                if host not in _ALLOWED_HOSTS:
                    self._send(403, "text/plain; charset=utf-8", b"forbidden")
                    return
                route = self.path.split("?", 1)[0]
                if route not in ("/message", "/control"):
                    self._json(404, {"ok": False, "error": "not found"})
                    return
                origin = self.headers.get("Origin")
                if origin is not None:
                    oh = origin.split("://", 1)[-1].rsplit(":", 1)[0].strip("[]")
                    if oh not in _ALLOWED_HOSTS:
                        self._json(403, {"ok": False, "error": "bad origin"})
                        return
                if not secrets.compare_digest(self.headers.get("X-Dashboard-Token") or "", server.token):
                    self._json(403, {"ok": False, "error": "bad token"})
                    return
                if (self.headers.get("Content-Type") or "").split(";")[0].strip() != "application/json":
                    self._json(415, {"ok": False, "error": "json required"})
                    return
                try:
                    n = int(self.headers.get("Content-Length") or 0)
                except ValueError:
                    n = -1
                if not 0 < n <= MAX_BODY_BYTES:
                    self._json(413, {"ok": False, "error": "bad length"})
                    return
                try:
                    payload = json.loads(self.rfile.read(n))
                    text = payload.get("text")
                except (ValueError, AttributeError):
                    self._json(400, {"ok": False, "error": "bad json"})
                    return
                if route == "/control":
                    action = payload.get("action")
                    if action not in ("start", "pause", "resume", "reset", "camera:auto", "camera:grip", "camera:arena"):
                        self._json(400, {"ok": False, "error": "unknown control action"})
                        return
                    if server._on_control is None:
                        self._json(409, {"ok": False, "error": "controls unavailable"})
                        return
                    ok, info = server._on_control(action)
                    self._json(200 if ok else 409, {"ok": ok, "error": None if ok else info})
                    return
                if not isinstance(text, str) or not text.strip() or len(text) > MAX_MESSAGE_CHARS:
                    self._json(400, {"ok": False, "error": f"text must be 1-{MAX_MESSAGE_CHARS} characters"})
                    return
                ok, info = server._post_message(text.strip())
                self._json(200 if ok else 409, {"ok": ok, "error": None if ok else info})

        last_err = None
        for port in range(self._port, self._port + 10):
            try:
                self._httpd = ThreadingHTTPServer(("127.0.0.1", port), Handler)
                break
            except OSError as e:
                last_err = e
        if self._httpd is None:
            raise OSError(f"no free port in {self._port}-{self._port + 9}: {last_err}")

        self._httpd.daemon_threads = True
        threading.Thread(target=self._httpd.serve_forever,
                         name="DashboardServer", daemon=True).start()
        self.url = f"http://127.0.0.1:{self._httpd.server_address[1]}/"
        return self.url

    def stop(self):
        if self._httpd is not None:
            self._httpd.shutdown()
            self._httpd.server_close()
            self._httpd = None
