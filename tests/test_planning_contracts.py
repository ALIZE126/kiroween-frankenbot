from pathlib import Path
import subprocess
import sys


def test_extracted_planning_and_observation_contracts():
    script = Path(__file__).with_name("check_planning_contracts.py")
    result = subprocess.run([sys.executable, str(script)], text=True, capture_output=True, timeout=30)
    assert result.returncode == 0, result.stdout + result.stderr
