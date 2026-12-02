from frankenbot.runtime import SimulationSession


def test_recovery_scene_observes_target_then_physically_drops_two_crates(tmp_path):
    with SimulationSession(scenario="fragile_recovery", perception_mode="ideal-local",
                           render=False, log_dir=tmp_path, wait_for_start=True) as s:
        green = next(t for t in s.brain.ws.tracks.values() if t.color == "green")
        assert green.observation_source == "camera"
        assert not s.brain.fired
        assert s.scenario.forbid_marked_push
        assert s.scenario.marked == ("cube_blocker_02",)
        initial = {name: s.data.body(name).xpos.copy() for name in
                   ("cube_blocker_01", "cube_blocker_02")}
        assert all(p[2] > .6 for p in initial.values())
        s.start_mission()
        # The real rule planner starts navigating; the environment reacts to this action.
        # This test makes no claim about a model's visual judgement.
        for _ in range(8000):
            s.step()
            if len([r for r in s.brain.ctx.memory.get("env_log", []) if r["event"] == "settled"]) == 2:
                break
        events = s.brain.ctx.memory.get("env_log", [])
        for name in initial:
            assert any(e.get("crate") == name and e["event"] == "floor_contact" for e in events)
            assert s.data.body(name).xpos[2] < .25
        assert any(e["event"] == "fragile_crates_pushed_off_shelf" for e in s.brain.fired)


def test_reset_and_close_release_the_old_physics_rig(tmp_path):
    import gc
    import weakref
    from frankenbot.experiments.scenarios import _RIGS
    from frankenbot.mission_control import MissionControl
    before = set(_RIGS)
    with MissionControl(scenario="fragile_recovery", perception_mode="ideal-local",
                        render=False, log_dir=tmp_path) as app:
        previous = id(app.session.model)
        old_model = weakref.ref(app.session.model)
        assert previous in _RIGS
        app.submit("reset")
        app.tick()
        assert previous not in _RIGS
        gc.collect()
        assert old_model() is None
        current = id(app.session.model)
        assert current in _RIGS
    assert set(_RIGS) == before


def test_failed_agent_initialization_releases_its_rig(tmp_path, monkeypatch):
    import pytest
    from frankenbot.agent.task_agent import TaskAgent
    from frankenbot.experiments.scenarios import _RIGS
    before = set(_RIGS)
    def fail(*args, **kwargs):
        raise ValueError("agent initialization failed")
    monkeypatch.setattr(TaskAgent, "__init__", fail)
    with pytest.raises(ValueError, match="agent initialization failed"):
        SimulationSession(scenario="fragile_recovery", render=False, log_dir=tmp_path)
    assert set(_RIGS) == before
