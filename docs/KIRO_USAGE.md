# How Kiro was used

## Evidence
The figures below come from the owner's local Kiro IDE records, read on 2026-12-03. The sources are the workspace storage entry, plus the agent session metadata and message log for the original research workspace. Conversation content is not included in this repository.

- **Product:** Kiro IDE, agent chat in vibe mode with autopilot enabled.
- **Dates:** Kiro first opened the original workspace on 2026-11-10. The main session ran from 2026-11-10 to 2026-12-03. Active days were 11-10, 11-11, 11-19, 11-20, 12-01, 12-02 and 12-03.
- **Volume:** 77 user prompts, 1,613 tool calls and 211 file edits.
- **Tool calls:** mostly shell commands (968) and file reads (298). There were also web search/fetch calls (18) and artifact creation (8).

## What Kiro built
- **11-10:** studied Apple's ml-halo for its high-level orchestration idea. Turned a hard-coded pick-and-place flow into a hierarchical LLM agent (task agent, orchestrator, skills, world model) with API configuration. Drew architecture diagrams. Replaced the random-obstacle arena with an indoor lab/warehouse scene. Defined the skill granularity.
- **11-11:** grasp constraints, a more realistic lab scene, and an LLM-versus-rule comparison scenario in which an obstacle must be moved first.
- **11-19 to 11-20:** minimal VLM camera input, push-candidate selection, local perception, the skill agent and world state. Crates now fall from shelves instead of appearing. Architecture and skill-granularity documentation.
- **12-01 to 12-02:** VLM decision scenarios with global and local perception, a presentation UI redesign from the owner's mock-ups, and closer camera framing for recording.
- **12-03:** walkthroughs of skill-agent diagnosis (path_blocked), navigation and grasping.

## Submission preparation in this repository (Kiro IDE, 2026-12-03)
A separate Kiro IDE session in this standalone repository did the following, with the `.kiro/steering` rules loaded:
- checked the repository against the Kiroween requirements;
- compiled the usage evidence above;
- wrote the submission package (`docs/SUBMISSION.md`) and updated the provenance notes;
- ran the test suite and the `verify` physics check;
- produced the 3:2 screenshots.

## Kiro features
- **Used:** vibe-mode agent chat, autopilot, shell execution, file editing, web search/fetch and artifacts.
- **Steering:** the `.kiro/steering/` product and tech rules were added on 2026-12-02 when the project became a standalone repository. Kiro IDE loads them as workspace steering when working in this repository.
- **Specs:** the `.kiro/specs/frankenbot/` documents were also added on 2026-12-02. They describe the extracted project and are not records of the earlier sessions.
- **Not used during the original development:** specs, hooks, steering, MCP servers and powers.
