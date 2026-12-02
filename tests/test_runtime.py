"""Independent physics outcomes, packaged data and live HTTP contracts."""
import json
import math
import urllib.error
import urllib.request

import mujoco
import numpy as np
import pytest

from frankenbot.runtime import SimulationSession
from frankenbot.simulation.dashboard import DashboardServer


def test_scene_and_agent_run_without_credentials(tmp_path):
    """Missing assets or wrong controller mapping must not produce a false success."""
    with SimulationSession(log_dir=tmp_path, render=False) as session:
        assert len(session.tracker.get_balls()) == 3
        assert session.model.nmesh > 0
        for _ in range(1000):
            session.step()
        state = session.snapshot()
        assert state["agent"]["kind"] == "planner"
        assert state["runtime"]["backend"] == "rule"
        assert state["presentation"]["schema_version"] == "presentation-v1"
        json.dumps(state, default=str)
        assert np.isfinite(session.data.qpos).all()
        assert session.data.time > 1


def test_default_mission_puts_three_balls_in_correct_bins(tmp_path):
    """Completion means physics positions in the right bins, not an agent message."""
    with SimulationSession(log_dir=tmp_path, render=False) as session:
        while not session.complete and session.data.time < 180:
            session.step()
        result = session.result()
        assert session.complete, "a closed mission must terminate a one-shot run"
        assert result["goal_met"], result
        assert result["n_correct"] == 3
        assert result["wrong_bin"] == []
        assert session.snapshot()["agent"]["stats"]["llm_calls"] == 0


def test_grid_routes_around_obstacles_and_rejects_a_sealed_goal():
    from frankenbot.navigation.grid_planner import GridPlanner
    grid = GridPlanner()
    obstacles = [np.array([0., 0., .2])]
    path = grid.plan_path(np.array([-1., 0., 0.]), np.array([1., 0., 0.]), obstacles)
    assert path
    assert any(abs(p[1]) > .5 for p in path)
    for a, b in zip(path, path[1:]):
        assert grid.straight_line_clear(a, b, obstacles)
    assert grid.plan_path([-1., 0., 0.], [0., 0., 0.], obstacles) == []
    assert grid.last_plan["success"] is False


def test_base_and_gripper_really_move_under_physics(tmp_path):
    with SimulationSession(log_dir=tmp_path, render=False) as s:
        s.base.forward(1.)
        s.arm.reach_pick_pose()
        for _ in range(1000):
            mujoco.mj_step(s.model, s.data)
        assert .05 < s.base.get_robot_position()[0] < .5
        tip = s.data.site_xpos[s.model.site("gripper_tip").id]
        assert tip[2] == pytest.approx(.022, abs=.012)
        s.base.stop()
        s.base.rotate_left(1.)
        for _ in range(500):
            mujoco.mj_step(s.model, s.data)
        assert .1 < s.base.get_robot_yaw() < math.pi


def test_live_dashboard_serves_real_scene_and_state(tmp_path):
    with SimulationSession(log_dir=tmp_path, render=True) as session:
        session.publish()
        server = DashboardServer(session.snapshot, port=0, scene_provider=lambda: session.scene_png,
                                 presentation_home=True)
        try:
            url = server.start()
            with urllib.request.urlopen(url, timeout=5) as response:
                assert b"Frankenbot" in response.read()
            with urllib.request.urlopen(url + "scene.png", timeout=5) as response:
                assert response.read().startswith(b"\x89PNG\r\n\x1a\n")
            with urllib.request.urlopen(url + "state", timeout=5) as response:
                state = json.load(response)
                assert state["runtime"]["backend"] == "rule"
                assert state["ready"] is True
            req = urllib.request.Request(url + "state", headers={"Host": "evil.example"})
            with pytest.raises(urllib.error.HTTPError) as error:
                urllib.request.urlopen(req, timeout=5)
            assert error.value.code == 403
        finally:
            server.stop()


def test_lowered_gripper_can_close_without_scraping_floor(tmp_path):
    with SimulationSession(log_dir=tmp_path, render=False) as s:
        s.arm.reach_pick_pose()
        s.arm.open_gripper()
        for _ in range(600):
            mujoco.mj_step(s.model, s.data)
        s.arm.close_gripper()
        for _ in range(350):
            mujoco.mj_step(s.model, s.data)
        for name in ("finger_left", "finger_right"):
            assert s.data.qpos[s.model.joint(name).qposadr[0]] < .004


def test_ball_still_welded_above_bin_is_not_a_physical_success(tmp_path):
    with SimulationSession(log_dir=tmp_path, render=False) as s:
        while s.data.time < 120:
            running = s.brain.running
            if (running is not None and running.skill == "place_in_bin"
                    and running.args.get("object_id") == "ball_01_red"):
                break
            s.step()
        assert s.brain.world.holding == "ball_01_red"
        # Advance control into the swing, then allow physics to settle without
        # triggering release. This reproduces an interrupted deposit.
        for _ in range(350):
            s.step()
        for _ in range(500):
            mujoco.mj_step(s.model, s.data)
        assert s.data.eq_active[s.model.equality("weld_ball_01_red").id]
        assert s.result()["goal_met"] is False
        assert s.result()["n_correct"] == 2


def test_custom_instruction_requires_explicit_independent_goals(tmp_path):
    with pytest.raises(ValueError, match="targets"):
        SimulationSession(log_dir=tmp_path, render=False, instruction="only green")
    with SimulationSession(log_dir=tmp_path, render=False, instruction="only green; leave red and blue",
                           targets=("green",), leave=("red", "blue")) as s:
        assert s.scenario.targets == ("green",)
        assert s.scenario.untouched == ("red", "blue")
        assert s.result()["evaluation"]["targets"] == ["green"]
