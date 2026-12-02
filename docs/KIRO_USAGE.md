# Kiro development and extraction

The project owner confirmed on 2026-12-02 that most of the original robotics project's code was developed using Kiro. Kiro development therefore predates this standalone extraction; it is not pending future implementation.

The original project combines hierarchical agents, a custom MuJoCo laboratory, disturbance scenarios and decision visualization. This submission extracts that work into a standalone application. Codex assisted with extraction, independently authored replacement simulation adapters, service configuration, interface redesign, demonstration framing and verification.

The `.kiro/` documents in this extracted repository were prepared with Codex on 2026-12-02. They describe the extracted project; they are not the historical records of the owner's earlier Kiro sessions.

Suggested submission wording:

> Most of the original project's code was developed using Kiro. Frankenbot brings its hierarchical agents, custom MuJoCo environment and decision visualization into a standalone application. Codex assisted with extracting and adapting the project, improving the interface, configuring live VLM services and verifying the demonstration.

For the feature-specific Kiro explanation, describe the interfaces and workflows actually used. The owner has not yet specified IDE versus CLI/Web/Crew, or particular hooks, specs, steering, MCP, PBT or powers; no use of those individual features is asserted here. Record the actual development dates and distinguish incorporated work from submission-period additions.
