# Frankenbot

**Watch a robot see, plan, and act.** A live VLM, hierarchical robot agents, MuJoCo physics, and traceable decision evidence in a dark mission-control interface. Prepared for the Frankenstein category of Kiroween 2026.

## Start the live VLM demo

Python 3.11+ is required. This Mac has `python3.12`; its system Python may be too old.

```bash
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install .
cp config/services.example.ini config/services.ini
```

Edit **config/services.ini**: select `[services] active`, set the model and endpoint, and provide a key through the profile's named environment variable or its local `api_key` field. The local file is ignored by Git and excluded from distribution archives. **Never add keys to services.example.ini.**

```bash
frankenbot demo --config config/services.ini
# Or choose a named profile without editing the active field:
frankenbot demo --config config/services.ini --service siliconflow
frankenbot demo --config config/services.ini --service openai
frankenbot demo --config config/services.ini --service bedrock
```

On Windows use `py -3.12 -m venv .venv` and `.venv\Scripts\activate`. This Mac is already configured: double-click `run_demo.command`. No Tk or native MuJoCo viewer is required.

The URL printed in the terminal normally starts at **http://127.0.0.1:8765/**. The demo waits in **Ready** until you click **Start mission**. It uses **real model requests with camera images by default**. Pause/resume freezes or resumes physics; reset creates a fresh run and returns to Ready. A failed VLM request is shown and does not silently become a rule-based demonstration. Camera initialization or image capture failure stops visual planning rather than sending an unlabelled text-only request.

## The judge demonstration

The default `fragile_recovery` challenge starts at the storage aisle. Once the robot has observed the green ball and begins its approach, two physical shelf pushers knock crates into its route. One crate bears a fragile marking. Local recovery reports the blocked route; the live VLM inspects actual camera frames, chooses an unmarked crate to push, and replans collection of the green ball. Red and blue remain on the floor. No scripted operator answer or pre-written model answer is used.

**Track** follows the robot and aisle, automatically cutting closer for pickup/deposit. **Close** and **Arena** are manual audience views. Audience labels identify observed objects on the rendered scene; these overlays are separate from VLM input. The evidence panel shows the exact submitted image, including an enlarged crop where present; click the image to enlarge it or use **Switch frame**. The fragile constraint, visual assessment and accepted action remain visible.

A live SiliconFlow run physically verified green in its bin, the unmarked crate moved 1.11 m, the fragile crate unmoved, and red/blue left on the floor. This validates this scene on the replacement robot; other retained research scenarios have separate assumptions.

## Services

The same configuration file contains separate named profiles:

- **SiliconFlow:** Qwen/Qwen3-VL-32B-Instruct, the contributor's current service, using OpenAI-compatible Chat Completions.
- **OpenAI:** a configurable image-capable model and the official Chat Completions endpoint.
- **Amazon Bedrock:** a configurable image-capable model or inference profile, AWS region and optional SDK profile. Authentication follows the AWS SDK credential chain, including configured environment/SSO/role credentials.
- **Custom:** another OpenAI-compatible vision endpoint, including local services.

Credentials are isolated by profile: selecting SiliconFlow does not pick up OPENAI_API_KEY. See the comments in `config/services.example.ini` for the exact fields. Amazon model access and region availability must match your account. OpenAI and Amazon transports are covered by protocol tests; live acceptance in this workspace was performed against SiliconFlow.

Protocol references: [OpenAI image inputs](https://developers.openai.com/api/docs/guides/images-vision?api-mode=chat), [AWS Bedrock Converse](https://docs.aws.amazon.com/boto3/latest/reference/services/bedrock-runtime/client/converse.html).

## Recording interface

The new dark laboratory UI combines a large live simulation, exact input-camera frames, model responses and validation, four execution layers, a recent event timeline and physical bin counts. Input images are addressed by frame ID, so a response cannot accidentally display a newer image as its own input. Model output is rendered as plain text. The header shows the configured provider and model; real call count and response latency remain visible.

1. Start the application and frame the browser before clicking **Start mission**.
2. Record the input image, actual VLM response, skill execution and independent physical result.
3. **Focus view** hides operator controls for a cleaner recording.
4. Pause or reset for another take; reset never starts a new inference by itself.

```bash
frankenbot demo --no-browser --port 8879
frankenbot demo --speed 2
```

Speeds other than 1× are labelled in the scene. The default challenge uses `ideal-local`: simulation-assisted visibility, observed object poses and memory, together with actual VLM images for marking assessment. This is not image-only localization. `--scenario plain` selects ordinary sorting and its `oracle` perception baseline.

## Instructions and independent evaluation

For a custom task, explicitly state its independent physical targets:

```bash
frankenbot demo --config config/services.ini --scenario plain \
  --instruction "Collect green first, then red. Leave blue alone." \
  --targets green,red --leave blue --order green,red
```

The launch-time benchmark remains fixed if an operator message changes the agent's instruction. Results disclose the configured targets, untouched colors and delivery order. A successful benchmark requires actual released balls inside the corresponding physical bins; a held ball above a bin does not count.

## Engineering verification

The separate `verify` command defaults to deterministic rules so installation and physics tests need no network. This explicit engineering path is not the recording demo.

```bash
frankenbot verify --out artifacts/result.json
python -m pip install -e ".[dev]"
python -m pytest
python -m build
```

`verify` works outside the checkout after installation. It returns 0 only when the task completed before the time limit and the independent physical goal is met. Failed/time-limited runs return 1. The source archive includes configuration templates, Kiro preparation, asset credits and reproduction instructions; all scene assets are bundled in the wheel. Browser rendering needs OpenGL; use `verify` without rendering on a headless machine or configure MuJoCo's EGL/OSMesa backend.

## Provenance and limits

The contributor's added lab scene, agent logic and evidence mechanisms are preserved. No file present in the historical unlicensed upstream baseline was copied. Compatible robot, controller, A*, tracker, scene assembly and distribution code were independently authored for this extraction. See `THIRD_PARTY_NOTICES.md` and `docs/source-manifest.json`.

The replacement robot uses **velocity-actuated planar X/Y/yaw motion, a Cartesian arm and proximity-checked weld grasping**. It is not a faithful mecanum drivetrain or real-world grasp benchmark. Advanced research scenarios retain their source definitions but are not all validated against the replacement robot.

The project owner confirms that most of the original project's code was developed using Kiro. Codex assisted with standalone extraction, adaptation and optimization, including the `.kiro/` documents in this repository. The submission description should explain the actual Kiro workflows and development dates, distinguishing original development from extraction. See `docs/KIRO_USAGE.md` and `docs/SUBMISSION.md`.

Code: MIT. Poly Haven visual assets: CC0, with individual credits retained.
