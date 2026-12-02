---
inclusion: always
---
# Development

Python 3.11+, MuJoCo 3.2.6, NumPy, Pillow, stdlib HTTP server. Source lives in src/frankenbot. Use relative packaged assets; no paths to the source research project. Default demo is deterministic and offline.

Install: python -m pip install -e ".[dev]"
Test: python -m pytest
Verify actual physics: frankenbot verify
Start browser demonstration: frankenbot demo

Keep credentials in environment variables or ignored config/agent_config.ini, never CLI flags or committed fixtures. The dashboard stays on 127.0.0.1 and renders model output as text. Do not fabricate competition dates, Kiro runs, API outputs or benchmark results.
