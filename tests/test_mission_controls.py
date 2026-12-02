import json
import urllib.error
import urllib.request

from frankenbot.runtime import SimulationSession
from frankenbot.simulation.dashboard import DashboardServer


def test_idle_session_sends_no_requests_until_start(tmp_path):
    with SimulationSession(render=False, log_dir=tmp_path, wait_for_start=True) as session:
        assert session.snapshot()["runtime"]["status"] == "ready"
        assert session.snapshot()["agent"]["stats"]["planner_calls"] == 0
        session.start_mission()
        session.step()
        session.publish()
        assert session.snapshot()["agent"]["stats"]["planner_calls"] == 1
        session.set_paused(True)
        before = session.data.time
        session.step()
        assert session.data.time == before
        assert session.snapshot()["runtime"]["status"] == "paused"
        session.set_paused(False)
        session.step()
        assert session.data.time > before


def test_controls_require_token_and_only_accept_known_actions():
    actions = []
    server = DashboardServer(lambda: None, port=0, presentation_home=True,
                             on_control=lambda action: (actions.append(action) or (True, "queued")))
    try:
        url = server.start()
        page = urllib.request.urlopen(url).read().decode()
        assert server.token in page and "__TOKEN__" not in page
        request = urllib.request.Request(url + "control", data=b'{"action":"start"}',
                  headers={"Content-Type": "application/json", "X-Dashboard-Token": server.token})
        assert json.load(urllib.request.urlopen(request))["ok"] is True
        assert actions == ["start"]
        request = urllib.request.Request(url + "control", data=b'{"action":"reset"}',
                                         headers={"Content-Type": "application/json"})
        try:
            urllib.request.urlopen(request)
            assert False, "missing token must be rejected"
        except urllib.error.HTTPError as error:
            assert error.code == 403
    finally:
        server.stop()


def test_reset_returns_to_ready_without_inferencing(tmp_path):
    from frankenbot.mission_control import MissionControl
    with MissionControl(render=False, log_dir=tmp_path, backend="rule") as app:
        app.submit("start")
        app.tick()
        assert app.session.started
        app.submit("reset")
        app.tick()
        assert app.generation == 1
        assert app.snapshot()["runtime"]["status"] == "ready"
        assert app.snapshot()["agent"]["stats"]["planner_calls"] == 0


def test_camera_failure_does_not_send_a_text_only_vlm_request(tmp_path, monkeypatch):
    from frankenbot.agent.planner_vision import VisionError
    config = tmp_path / "local.ini"
    config.write_text("[llm]\nbase_url=http://127.0.0.1:1/v1\nmodel=test\n")
    with SimulationSession(render=False, log_dir=tmp_path, backend="llm", vision=True,
                           config=config, wait_for_start=True) as s:
        def fail_camera(*args, **kwargs):
            raise VisionError("camera disconnected")
        monkeypatch.setattr(s.brain.camera, "capture", fail_camera)
        s.start_mission()
        s.step()
        s.publish()
        assert s.snapshot()["agent"]["stats"]["llm_calls"] == 0
        assert "camera" in s.snapshot()["agent"]["question"].lower()


def test_reset_cancels_old_planner_repair_requests(tmp_path, monkeypatch):
    import threading
    import time
    from frankenbot.agent.llm_client import ChatClient, ChatResult
    from frankenbot.mission_control import MissionControl
    entered, release = threading.Event(), threading.Event()
    calls = []
    def blocked_reply(self, messages):
        calls.append(messages)
        entered.set()
        assert release.wait(5)
        return ChatResult("invalid JSON", .01, 1)
    monkeypatch.setattr(ChatClient, "chat", blocked_reply)
    config = tmp_path / "local.ini"
    config.write_text("[llm]\nbase_url=http://127.0.0.1:1/v1\nmodel=test\n")
    with MissionControl(render=False, log_dir=tmp_path, backend="llm", vision=False, config=config) as app:
        try:
            app.submit("start")
            app.tick()
            assert entered.wait(3)
            old = app.session.brain.planner
            app.submit("reset")
            app.tick()
            release.set()
            for _ in range(300):
                if not old.pending():
                    break
                time.sleep(.01)
            assert len(calls) == 1
            assert app.snapshot()["runtime"]["status"] == "ready"
        finally:
            release.set()
