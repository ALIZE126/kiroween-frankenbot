"""Per-decision record: input summary, LLM output, chosen skills, execution feedback, timing.

One JSON object per line in logs/<run_id>.jsonl, plus a bounded in-memory
copy for the dashboard. Records are appended as they happen; the feedback of
a skill call is written as its own 'skill' record when it finishes, linked to
the decision that scheduled it by `decision_seq`.
"""

from __future__ import annotations

import json
import os
import threading
import time
from collections import deque
from typing import Dict, List, Optional


class DecisionLog:
    def __init__(self, directory: Optional[str] = "logs", run_id: Optional[str] = None, keep: int = 80):
        self.run_id = run_id or time.strftime("%Y%m%d-%H%M%S")
        self.path = None
        self._lock = threading.Lock()
        self.recent = deque(maxlen=keep)
        self.seq = 0
        if directory:
            os.makedirs(directory, exist_ok=True)
            self.path = os.path.join(directory, f"{self.run_id}.jsonl")

    def add(self, kind: str, **fields) -> Dict:
        with self._lock:
            self.seq += 1
            rec = {"seq": self.seq, "kind": kind, "wall": round(time.time(), 2), "mono": round(time.monotonic(), 3), **fields}
            self.recent.append(rec)
            if self.path:
                with open(self.path, "a", encoding="utf-8") as f:
                    f.write(json.dumps(rec, default=str, ensure_ascii=False) + "\n")
            return rec

    def snapshot(self) -> List[Dict]:
        with self._lock:
            return list(self.recent)

    def by_kind(self, kind: str) -> List[Dict]:
        return [r for r in self.snapshot() if r["kind"] == kind]
