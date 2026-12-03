# Kiroween 2026 submission

Deadline: 2026-12-05 06:00 (UTC+8). Devpost: Project overview → Project details → Additional info → **Submit**. Saving a draft is not submitting.

## Requirements
1. **Public GitHub repo:** https://github.com/ALIZE126/kiroween-frankenbot (MIT, `.kiro/` at root). Done.
2. **Test entry:** https://github.com/ALIZE126/kiroween-frankenbot/releases/tag/v0.1.0 plus the testing instructions below. No 127.0.0.1 links.
3. **Video:** https://youtu.be/LnPbB_is_JE — published **Public** on 2026-12-03, 131.3 seconds, showing a real run with English narration and captions.
4. **Project details:** below.
5. **Kiro usage:** below.
6. **Pre-existing work and dates:** below.
7. **Screenshots:** up to 15, each ≤ 5 MB, 3:2. Start from `artifacts/devpost-screenshots/`.

---

## Project overview
- **Name:** Frankenbot
- **Elevator pitch:** Watch a robot see, plan and recover: a live VLM, hierarchical agents and MuJoCo physics stitched into one lab where every decision and its physical result are visible.
- **Category:** Frankenstein
- **Built with:** python, mujoco, numpy, javascript, qwen3-vl, siliconflow, amazon-bedrock, kiro
- **Links:** GitHub https://github.com/ALIZE126/kiroween-frankenbot · Release https://github.com/ALIZE126/kiroween-frankenbot/releases/tag/v0.1.0 · YouTube https://youtu.be/LnPbB_is_JE

## Project details

**Inspiration**
VLM-driven robots are hard to trust: you see them move, but not what the model saw or decided, or whether the task really succeeded.

**What it does**
A robot in a MuJoCo lab must put the green ball in its bin and leave red and blue alone. Shelf pushers knock two crates into its path, and one is marked fragile. The VLM looks at the real camera frames and chooses to push the unmarked crate. The robot then replans and completes the task. A dashboard shows the live simulation next to the exact VLM input, its response, the execution layers and the physical result.

**How we built it**
- **Agents:** hierarchical (task agent, skill agent, orchestrator).
- **Simulation:** MuJoCo 3.2.6 with a custom lab scene.
- **VLM:** OpenAI-compatible APIs or Amazon Bedrock.
- **Dashboard:** a browser interface.
- **Scoring:** success is checked from simulator state, independently of the agent.

**Challenges**
- Giving the LLM a real role in planning and recovery, not just a fixed pipeline.
- Choosing the right skill granularity.
- Keeping every model response tied to the frame it actually saw.

**Accomplishments**
In a live SiliconFlow run, the robot delivered green, pushed the unmarked crate aside, left the fragile crate untouched and left red and blue on the floor. All of this was verified from physics.

**Innovation**
A VLM's visual judgment changes a physical plan, and the viewer can trace that decision end to end.

**What we learned**
Kiro was intuitive to use and helped us turn ideas into a working end-to-end system quickly. It also helped us make the robot more agentic, with observation, decision-making and recovery instead of a fixed pick-and-place sequence.

**What's next**
Image-only perception and more recovery scenarios.

**Limits**
Perception is simulation-assisted: object poses come from the simulator, and the VLM judges the markings from real frames. The robot is a simplified planar platform with a weld grasp.

## Kiro usage
> Frankenbot was developed in Kiro IDE (2026-11-10 to 2026-12-03) in vibe mode with autopilot. Kiro designed and built the hierarchical agent, skills, VLM camera input, lab scene and dashboard. It also ran the simulator and debugged from the logs. The architecture came out of conversations with Kiro, starting from Apple's HALO orchestration idea. `.kiro/steering` rules guide Kiro in this repository; Kiro also prepared the submission here.

## Pre-existing work
> Frankenbot was extracted from the owner's robotics research workspace, where its code was written in Kiro IDE from 2026-11-10 to 2026-12-03. That workspace was based on an unlicensed third-party MuJoCo repository. None of its files are included; its robot, controller and planner were replaced with new code (see `docs/source-manifest.json`). The visual assets are CC0 (Poly Haven).

## Testing instructions (judge-only field)
> ```
> pip install https://github.com/ALIZE126/kiroween-frankenbot/releases/download/v0.1.0/kiroween_frankenbot-0.1.0-py3-none-any.whl
> frankenbot verify          # offline physics check, no key needed (rule backend)
> curl -L --fail https://raw.githubusercontent.com/ALIZE126/kiroween-frankenbot/v0.1.0/config/services.example.ini -o services.ini
> export SILICONFLOW_API_KEY=<judge key>
> frankenbot demo --config services.ini --service siliconflow
> ```
> Requirements: Python 3.11+ and OpenGL. The demo opens in your local browser; click **Start mission**.
>
> Judge key: `<capped key>`

## Video (≤ 3 min)
1. **The problem.**
2. **Start mission:** show the VLM input and response.
3. **Crates fall:** the VLM picks the unmarked crate.
4. **Physical result:** green delivered, fragile crate untouched.
5. **How it was built in Kiro.**
