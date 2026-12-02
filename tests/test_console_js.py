from pathlib import Path
import shutil
import subprocess

import pytest


@pytest.mark.skipif(not shutil.which("node"), reason="Node is optional for browser-renderer contract checks")
def test_pending_input_and_previous_response_are_explicitly_distinguished():
    from frankenbot.simulation import dashboard
    script = Path(__file__).with_name("check_console_js.js")
    result = subprocess.run(["node", str(script), str(dashboard._PRESENTATION_PAGE)], text=True,
                            capture_output=True, timeout=10)
    assert result.returncode == 0, result.stdout + result.stderr
