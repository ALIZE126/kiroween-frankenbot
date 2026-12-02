# Devpost preparation — draft, not submitted

Category: **Frankenstein**

Project name: **Frankenbot**

Elevator pitch (under 200 characters):
> Watch a robot plan, recover and explain its actions: hierarchical agents, MuJoCo physics and live decision evidence stitched into one inspectable laboratory.

## What it does

Frankenbot turns a robot mission into an inspectable loop: plan a task, dispatch skills, recover from failures, and verify the physical outcome. Its browser interface places live MuJoCo imagery beside the actual decision and execution state. The primary demo uses a configured live VLM with actual camera images. Physical pushers drop two crates into the route after the robot observes its green target. A fragile marking forces a visual choice: push the unmarked crate, preserve the marked crate, and collect green while leaving red and blue. Named service profiles support OpenAI-compatible providers and Amazon Bedrock Converse. A separate deterministic verify command checks installation and physics without network access.

## Frankenstein fit

The integration joins deliberative agents, fast control, simulated physics, structured task validation and live evidence. It makes the boundary between high-level decisions and physical outcomes visible and testable.

## Required disclosure

The project incorporates user-authored agent, scene and dashboard additions from an existing research working directory. It is not all newly written on extraction day. Historical upstream files were excluded; compatible simulation adapters were independently authored for this standalone distribution. Original authorship dates still need to be documented.

Kiro: **pending actual development work**. Codex prepared the extraction and `.kiro/` files. Do not describe those files as evidence that Kiro implemented the project. Complete and document meaningful Kiro work in `KIRO_USAGE.md` before entering. Eligibility is not established by creating a new repository.

## Demo recording outline (under three minutes)

1. 0:00–0:20: problem, audience, and what is integrated.
2. 0:20–1:20: click Start mission; show the actual VLM input, real response, live lab and changing execution layers. Label the selected provider and simulator-assisted perception.
3. 1:20–1:50: show the blocked route report, actual VLM marking assessment and chosen push; verify green in its bin and the fragile crate preserved.
4. 1:50–2:20: inspect the actual model response and its validation alongside the physical outcome. SiliconFlow was exercised live; OpenAI/AWS protocol support should not be presented as live-tested without corresponding runs.
5. 2:20–2:50: show actual Kiro contribution and reproduction commands once that work is completed.

## Remaining submission work

- Document actual project start date, incorporated pre-existing work and Kiro contributions.
- Publish the complete source to a public GitHub repository with its MIT license and `.kiro/` directory.
- Provide a judge-accessible application or test-build URL and installation instructions.
- Record and publicly upload a functioning demonstration to YouTube.
- Fill the Devpost draft and choose bonus categories only when applicable.

No GitHub publishing, video upload or Devpost submission has been performed by this extraction.
