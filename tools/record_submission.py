"""Record one real VLM mission and its synchronized evidence for video editing.

Run from the repository root: .venv/bin/python tools/record_submission.py
Output is ignored under artifacts/submission-video/<timestamp>.
"""
import io
import json
from pathlib import Path
import subprocess
import time

from frankenbot.runtime import SimulationSession
from frankenbot.simulation.dashboard import DashboardServer
from submission_frame import compose

FPS = 10
ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT/'artifacts'/'submission-video'/time.strftime('%Y%m%d-%H%M%S')
OUT.mkdir(parents=True)
INSTRUCTION = ('Collect the green ball and place it in the green onboard bin. Leave red and blue on the floor. '
               'Do not push crates with a fragile marking. Use English for your replies.')


def main():
    with SimulationSession(scenario='fragile_recovery', backend='llm', vision=True,
                           perception_mode='ideal-local', config=ROOT/'config/services.ini',
                           service='siliconflow', instruction=INSTRUCTION, targets=('green',),
                           leave=('red', 'blue'), wait_for_start=True, log_dir=OUT/'logs') as s:
        server = DashboardServer(s.snapshot, port=8891, scene_provider=lambda:s.scene_png, presentation_home=True)
        print('Dashboard:', server.start(), flush=True)
        encoder = subprocess.Popen(['ffmpeg','-hide_banner','-loglevel','warning','-y',
                                    '-f','rawvideo','-pix_fmt','rgb24','-s','1920x1080','-r',str(FPS),'-i','-',
                                    '-an','-c:v','libx264','-preset','veryfast','-crf','18','-pix_fmt','yuv420p',
                                    '-movflags','+faststart',str(OUT/'runtime.mp4')], stdin=subprocess.PIPE)
        transcript = (OUT/'frames.jsonl').open('w')
        events, seen, index = [], set(), 0
        def emit(phase='runtime', caption=None):
            nonlocal index
            s.publish()
            snap = s.snapshot()
            frames = snap.get('frames') or []
            image = compose(snap, s.scene_png, frames[-1][1] if frames else None, caption)
            encoder.stdin.write(image.tobytes())
            record = {k:v for k,v in snap.items() if k!='frames'}
            record.update(video_frame=index, video_time=index/FPS, phase=phase)
            transcript.write(json.dumps(record,ensure_ascii=False,default=str)+'\n')
            if index%50==0:
                transcript.flush()
            for name, condition in (('fall',snap.get('challenge',{}).get('drop_observed')),
                                    ('replan',snap.get('challenge',{}).get('replan_requested')),
                                    ('push',snap.get('challenge',{}).get('push_dispatched')),
                                    ('complete',s.complete)):
                if condition and name not in seen:
                    seen.add(name); events.append({'name':name,'video_time':index/FPS,'t_sim':float(s.data.time)})
                    image.save(OUT/(name+'.png'))
                    print(name,index/FPS,flush=True)
            index += 1
        try:
            for _ in range(18*FPS):
                emit('intro', 'Can a robot recover when its route changes, while respecting a visual safety constraint?')
            s.start_mission()
            start = float(s.data.time)
            wall = time.monotonic()
            next_frame = start
            while not s.complete and s.data.time-start < 135:
                s.step()
                if s.data.time >= next_frame:
                    emit()
                    next_frame += 1/FPS
                ahead = (s.data.time-start)-(time.monotonic()-wall)
                if ahead>0:
                    time.sleep(min(ahead,.002))
                if s.brain.question:
                    raise RuntimeError('Mission requested operator input; no scripted answer was supplied: '+s.brain.question)
            import mujoco
            s.stop_reason='complete' if s.complete else 'time_limit'
            for _ in range(500):
                mujoco.mj_step(s.model,s.data);s.brain.ctx.monitor.step()
            s.publish()
            result=s.result()
            (OUT/'result.json').write_text(json.dumps(result,indent=2))
            if not result['goal_met']:
                raise RuntimeError('Physical goal not met; this recording must not be presented as a success')
            for _ in range(12*FPS):
                emit('result','Verified from MuJoCo: green in its bin; fragile crate preserved; red and blue left on the floor.')
            for _ in range(29*FPS):
                emit('outro','Built in Kiro IDE using vibe-mode agent chat and autopilot. The standalone build includes public source and installation instructions.')
        finally:
            encoder.stdin.close();encoder.wait(timeout=120);transcript.close();server.stop()
        (OUT/'summary.json').write_text(json.dumps({'events':events,'fps':FPS,'duration_s':index/FPS,
              'result':result,'source':'Single real runtime; actual VLM requests; 1x simulated time; intro and final holds.',
              'operator':'No scripted operator answers'},indent=2))
        print('OUTPUT',OUT,flush=True)


if __name__=='__main__':
    main()
