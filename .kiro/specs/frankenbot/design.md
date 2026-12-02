# Design

Extracted TaskAgent and SkillAgent drive newly authored simulator adapters. A new Cartesian gripper and planar base use MuJoCo actuators, collisions and constrained grasp attachment. The user's lab generator supplies furniture, movable crates and balls.

One simulation thread owns physics, sensing, rendering and instruction delivery. The HTTP thread reads copied telemetry and immutable PNG bytes. The existing presentation adapter supplies runtime-grounded status to the dashboard. A separate mission monitor checks actual bin contents.

The default rule planner is a deterministic accessibility path to the demo. Optional LLM/VLM uses an OpenAI-compatible endpoint configured by the user. Kiro contribution evidence remains pending actual Kiro work.
