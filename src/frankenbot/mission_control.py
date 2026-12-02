"""Process browser commands on the physics thread and retain completed runs."""
import queue

from .runtime import SimulationSession


class MissionControl:
    def __init__(self, **settings):
        self.settings = dict(settings, wait_for_start=True)
        self.commands = queue.Queue(maxsize=20)
        self.session = SimulationSession(**self.settings)
        self.generation = 0

    def submit(self, action):
        if action not in ("start", "pause", "resume", "reset", "camera:auto", "camera:grip", "camera:arena"):
            return False, "unknown action"
        try:
            self.commands.put_nowait(action)
        except queue.Full:
            return False, "please wait for the previous command"
        return True, "queued"

    def tick(self):
        while not self.commands.empty():
            action = self.commands.get_nowait()
            if action == "reset":
                self.session.close()
                self.session = SimulationSession(**self.settings)
                self.generation += 1
            elif action == "start" and not self.session.complete:
                self.session.start_mission()
            elif action in ("pause", "resume"):
                self.session.set_paused(action == "pause")
            elif action.startswith("camera:"):
                self.session.camera_mode = action.split(":", 1)[1]
                self.session.publish()
        if not self.session.complete and not self.session.stop_reason:
            self.session.step()

    def snapshot(self):
        return self.session.snapshot()

    def close(self):
        self.session.close()

    def __enter__(self):
        return self

    def __exit__(self, *_):
        self.close()
