# Submission video

Public YouTube video: https://youtu.be/LnPbB_is_JE (published 2026-12-03).

The 2026-12-03 recording is one real `fragile_recovery` run with SiliconFlow Qwen/Qwen3-VL-32B-Instruct, English instructions, simulation-assisted local perception and no scripted operator answers. It lasts 131.3 seconds. It is a programmatic runtime export, not a browser screen capture. Every source frame combines simulation rendering, actual VLM input and the snapshot captured on the same simulation thread.

The video plays at 1× simulated time, with an introductory hold and holds on the final verified state. API latency values remain measured wall-clock latencies. It uses English synthetic narration from the macOS Samantha voice and sentence/phrase captions whose timing is estimated within each measured narration clip. It does not imitate the owner's voice.

Recorded events (video time): crates start falling 39.3 s; blocked-route escalation requested 42.8 s; selected push dispatched 61.3 s; completed physical state 90.3 s. The unmarked crate moved 1.11 m, the marked crate did not move, green ended in its bin, and red/blue remained on the floor. The input image, accepted decision and visual assessment have separate request/frame identifiers, including the text-only completion call.

Local artifacts: `artifacts/submission-video/20261203-182935/`. The directory contains the final MP4, original runtime video, frame snapshots, decision logs and actual input PNGs, physical result, narration text/audio timing and subtitles. These generated files are excluded from Git. No credential is included in the export.

Reproduction:

```bash
.venv/bin/python tools/record_submission.py
# Missing narration clips are generated with macOS say (Samantha).
.venv/bin/python tools/finish_submission_video.py artifacts/submission-video/<run>
```

Validation performed: successful physical benchmark, complete audio/video decode, 1920×1080 H.264 at 30 fps (source capture 10 fps), AAC narration and English subtitle track; inspected representative recovery and result frames. These checks do not constitute a claim of full real-time viewing/listening of every frame.
