# Frankenbot

**A robot you can watch think — hierarchical agents, MuJoCo physics, and live decision evidence.**

Frankenbot combines a high-level task planner, a skill-level recovery agent, a simulated laboratory, and an inspectable browser interface. It is being prepared for the **Frankenstein** category of Kiroween 2026.

## Run in three steps

Use Python **3.11 or newer**. On this development Mac, `python3.12` is available; the system `python3` may be too old.

```bash
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install .
frankenbot demo
```

On Windows, use `py -3.12 -m venv .venv` and `.venv\Scripts\activate` before the same install and run commands.

Open the URL printed in the terminal (normally **http://127.0.0.1:8765/**). The browser shows the live 3D laboratory, decision layers, execution status, and independently verified task progress. The server tries the next nine ports if the requested one is busy. The default run uses **deterministic rules, no API key, and no model calls**. This is a simulation, not a prerecorded animation. The final state stays visible until Ctrl+C. Restart the command to replay.

```bash
frankenbot demo --no-browser --speed 2
frankenbot verify --out artifacts/result.json
```

`verify` runs real physics without a display or renderer, writes measured results, and exits with code 0 only if the scenario goal is actually met. A failed or timed-out task exits with code 1. Both commands work outside the checkout after installation. `--max-seconds` limits simulated time; `demo --exit-on-complete` closes after one run.

On this Mac, double-click **run_demo.command** after setup for the same browser demo. No Tk or native MuJoCo viewer is required. Browser rendering needs an available OpenGL context; on a displayless Linux host, use `frankenbot verify`, or configure MuJoCo's EGL/OSMesa backend for `demo`.

## What is stitched together

- **High-level TaskAgent:** plans and validates a queue of subtasks, applies dependencies, handles escalations and checks whether the task is finished.
- **Skill-level agent:** navigates, grasps, lifts, deposits, scans, and reports explicit failures and bounded local recoveries.
- **MuJoCo laboratory:** the contributor's laboratory layout, CC0 furniture assets, movable crates, colored balls, and controlled disturbance scenarios.
- **Decision visualization:** a rendered frame and immutable telemetry from the same simulation, showing which layer is active, what happened, and whether the observed goal was verified. `/planner` exposes the full plan, model exchange and operator-message interface.

## Optional LLM / VLM

The offline rule backend sorts all balls and **does not interpret arbitrary natural-language constraints**. Use an LLM for that. No cloud service is called unless `--backend llm` is selected.

```bash
cp config/agent_config.example.ini config/agent_config.ini
# Set your endpoint and model in this ignored local file.
# Supply the API key using AGENT_LLM_API_KEY (or the ignored INI).
frankenbot demo --backend llm --config config/agent_config.ini \
  --instruction "Collect the green ball first, then the red one. Leave blue alone." \
  --targets green,red --leave blue --order green,red
```

Custom instructions require explicit `--targets` so physical evaluation stays independent of the model. `--leave` lists colors that must remain on the floor; `--order` states a delivery sequence. The launch-time benchmark stays fixed even if operator messages update the agent task. Results include these evaluation criteria.

For a model that supports images:

```bash
frankenbot demo --backend llm --vision --config config/agent_config.ini
```

A model sees rendered camera input only when `--vision` is enabled. Its actual input images are shown separately from the live scene; model-generated markup is displayed as plain text. The default `oracle` perception uses simulator state. `--perception-mode ideal-local` is a camera visibility and memory experiment assisted by the simulator, **not RGB-D localization**. Model-backed behavior remains dependent on the selected endpoint and has not been validated against a live provider in this extraction.

The scene and recovery catalogue can be inspected in `src/frankenbot/experiments/scenarios.py`. Many advanced scenarios require an LLM/VLM and the original research robot's dynamics; they are included as research material, not certified demonstrations of the replacement robot. The validated default is `plain`.

## Development and tests

```bash
python -m pip install -e ".[dev]"
python -m pytest
python -m build
```

Source lives in `src/frankenbot`: `agent/` contains extracted decision logic, `simulation/` contains the contributor's laboratory and dashboards, `navigation/` and `manipulation/` contain the compatible simulator adapters. `runtime.py` owns physics, rendering and published snapshots; `cli.py` supplies the standalone entry point. Assets are bundled in the wheel.

## Scope, provenance and limitations

This extraction carries **only local additions identified by the contributor as their own**, plus newly written distribution code. No file present in the historical unlicensed upstream baseline was copied. The old robot XML, wheel/arm controllers, A*, tracker, FSM, arena builder, native viewer and Git history are excluded. See `THIRD_PARTY_NOTICES.md` and the original file hashes in `docs/source-manifest.json`.

The replacement robot is deliberately simplified: **velocity-actuated planar X/Y/yaw base, a Cartesian arm, and a proximity-checked weld for grasp attachment**. It is not a faithful mecanum drivetrain, an articulated-arm benchmark, a learned grasp policy, or a real-world robot validation. Agent completion and physical success are separate signals; `verify` checks actual body positions relative to bins.

The `.kiro/` directory contains specifications and steering prepared by Codex. **Actual Kiro development evidence is still pending.** These files do not imply Kiro built the extraction. Pre-existing work, the actual development dates and Kiro contributions must be disclosed accurately before submission. See `docs/KIRO_USAGE.md` and `docs/SUBMISSION.md`.

Code: MIT. Included Poly Haven visual assets: CC0, with their individual credits retained.
