# Sources and licenses

## User-authored additions

The contributor identified the added hierarchical agents, lab scene, scenarios and dashboard in their local robotics project as their own work, and confirmed that most of the original project's code was developed using Kiro. The exact extracted file list and original SHA-256 hashes are in `docs/source-manifest.json`. Imports were moved into the `frankenbot` namespace. Codex assisted with standalone extraction, adaptation and optimization. Original development dates and feature-specific Kiro workflows should be documented in the submission.

## Historical upstream reference — excluded

The source working directory was based on `murtazadroid/Autonomous-Mobile-Manipulation-Robot-in-MuJoCo`, baseline `f085137`. That snapshot has no license file. No file present in that baseline was copied into this project. In particular, its robot XML, controllers, object tracker, grid planner, scene builder, native viewer and FSM are excluded. New independent adapters implement the interfaces consumed by the user's added agents. Some inherited comments describe the old model; the runtime limitations in README take precedence.

## Visual assets

`src/frankenbot/assets/lab` contains Poly Haven CC0 assets. Their sources and authors are retained in `assets/lab/LICENSES.md` and `registry.json`. These assets retain CC0 terms, independently of the project MIT license.

## Dependencies

MuJoCo (Apache-2.0), NumPy (BSD-3-Clause), Pillow (HPND and included third-party notices) and their transitive dependencies are installed separately from their distributions. Their own license notices apply. No API credentials, source-repository Git history, local configuration, business logs or historical recordings are included.
