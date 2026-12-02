import json
import urllib.request

from frankenbot.simulation.dashboard import DashboardServer


def test_input_frames_keep_their_identity_after_a_new_request():
    snap = {"frames": [("frameA camera t=0", b"first actual input")]}
    server = DashboardServer(lambda: snap, port=0)
    try:
        url = server.start()
        json.load(urllib.request.urlopen(url + "state"))
        snap["frames"] = [("frameB camera t=1", b"second actual input")]
        json.load(urllib.request.urlopen(url + "state"))
        assert urllib.request.urlopen(url + "input/frameA.png").read() == b"first actual input"
        assert urllib.request.urlopen(url + "input/frameB.png").read() == b"second actual input"
    finally:
        server.stop()
