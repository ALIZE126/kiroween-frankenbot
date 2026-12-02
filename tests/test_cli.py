import json
import os
import subprocess
import sys


def test_headless_cli_runs_outside_project_and_checks_real_success(tmp_path):
    output = tmp_path / "result.json"
    completed = subprocess.run([sys.executable, "-m", "frankenbot", "verify", "--out", str(output)],
                               cwd=tmp_path, text=True, capture_output=True, timeout=90)
    assert completed.returncode == 0, completed.stdout + completed.stderr
    result = json.loads(output.read_text())
    assert result["goal_met"] is True
    assert result["n_correct"] == 3
    assert not (tmp_path / "config/agent_config.ini").exists()


def test_cli_rejects_nonpositive_simulation_time_without_starting(tmp_path):
    p = subprocess.run([sys.executable, "-m", "frankenbot", "verify", "--max-seconds", "0"],
                       cwd=tmp_path, text=True, capture_output=True, timeout=10)
    assert p.returncode == 2
    assert "positive" in p.stderr


def test_time_limit_is_reported_as_incomplete(tmp_path):
    output = tmp_path / "incomplete.json"
    p = subprocess.run([sys.executable, "-m", "frankenbot", "verify", "--max-seconds", ".01",
                        "--out", str(output)], cwd=tmp_path, text=True, capture_output=True, timeout=15)
    assert p.returncode == 1
    result = json.loads(output.read_text())
    assert result["goal_met"] is False
    assert result["termination"] == "time_limit"


def test_timeout_near_deposit_cannot_return_success(tmp_path):
    output = tmp_path / "cutoff.json"
    p = subprocess.run([sys.executable, "-m", "frankenbot", "verify", "--max-seconds", "53.5",
                        "--out", str(output)], cwd=tmp_path, text=True, capture_output=True, timeout=30)
    assert p.returncode == 1, p.stdout
    assert json.loads(output.read_text())["termination"] == "time_limit"
