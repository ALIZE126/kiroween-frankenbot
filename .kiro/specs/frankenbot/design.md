# Design

Extracted TaskAgent and SkillAgent drive newly authored simulator adapters. A new Cartesian gripper and planar base use MuJoCo actuators, collisions and constrained grasp attachment. The user's lab generator supplies furniture, movable crates and balls.

One simulation thread owns physics, sensing, rendering and instruction delivery. The HTTP thread reads copied telemetry and immutable PNG bytes. The existing presentation adapter supplies runtime-grounded status to the dashboard. A separate mission monitor checks actual bin contents.

The main demonstration uses a configured live VLM with actual image inputs, through an OpenAI-compatible endpoint or Amazon Bedrock Converse. A separate rule-based verify command provides deterministic engineering checks. The owner confirms Kiro developed most original project code; Codex assisted with extraction and optimization. See docs/KIRO_USAGE.md for the contribution distinction.
