"""Cloud LLM client (OpenAI-compatible chat completions), synchronous.

Always called from a worker thread by the task planner, never from the
simulation loop. The reply is treated as untrusted text: it is parsed as JSON
and validated against the skill registry by the caller, and nothing in it is
ever executed.
"""

from __future__ import annotations

import json
import re
import time
import urllib.error
import urllib.parse
import urllib.request
from dataclasses import dataclass
from typing import Dict, List, Optional


class LLMError(RuntimeError):
    pass


@dataclass
class ChatResult:
    text: str
    latency_s: float
    prompt_chars: int


def _close_brackets(s: str) -> Optional[str]:
    """`s` with the closing brackets it is missing at the end (the model sometimes stops one '}' short).
    Returns None if the brackets are not merely unclosed but mismatched."""
    stack, in_str, esc = [], False, False
    for ch in s:
        if in_str:
            if esc:
                esc = False
            elif ch == "\\":
                esc = True
            elif ch == '"':
                in_str = False
            continue
        if ch == '"':
            in_str = True
        elif ch in "{[":
            stack.append("}" if ch == "{" else "]")
        elif ch in "}]":
            if not stack or stack.pop() != ch:
                return None
    if in_str or not stack:
        return None
    return s + "".join(reversed(stack))


def extract_json(text: str) -> Dict:
    """First JSON object in a reply; tolerates ```json fences, <think> blocks and missing closing brackets
    at the very end (the content is still validated by the caller)."""
    text = re.sub(r"<think>.*?</think>", "", text, flags=re.S)
    text = re.sub(r"```(?:json)?", "", text)
    start, end = text.find("{"), text.rfind("}")
    if start < 0 or end <= start:
        raise LLMError("no JSON object in the reply")
    try:
        obj = json.loads(text[start:end + 1])
    except ValueError as e:
        fixed = _close_brackets(text[start:].strip())
        try:
            obj = json.loads(fixed) if fixed else None
        except ValueError:
            obj = None
        if obj is None:
            raise LLMError(f"reply is not valid JSON: {e}") from None
    if not isinstance(obj, dict):
        raise LLMError("reply JSON is not an object")
    return obj


class ChatClient:
    def __init__(self, base_url: str, model: str, api_key: Optional[str] = None, timeout_s: float = 60.0):
        if urllib.parse.urlparse(base_url).scheme not in ("http", "https"):
            raise ValueError(f"LLM base_url must be http(s), got {base_url!r}")
        self.base_url, self.model, self.timeout_s = base_url, model, timeout_s
        self._key = api_key                      # never logged or returned

    def describe(self) -> str:
        return f"{self.base_url} model={self.model} key={'set' if self._key else 'none'} timeout={self.timeout_s:g}s"

    def chat(self, messages: List[Dict]) -> ChatResult:
        body = {"model": self.model, "temperature": 0, "messages": messages}
        headers = {"Content-Type": "application/json"}
        if self._key:
            headers["Authorization"] = f"Bearer {self._key}"
        url = self.base_url.rstrip("/")
        if not url.endswith("/chat/completions"):
            url += "/chat/completions"
        data = json.dumps(body).encode("utf-8")
        req = urllib.request.Request(url, data=data, headers=headers, method="POST")
        t0 = time.time()
        try:
            with urllib.request.urlopen(req, timeout=self.timeout_s) as resp:
                payload = json.loads(resp.read().decode("utf-8"))
        except urllib.error.HTTPError as e:
            try:
                detail = e.read().decode("utf-8", "replace")[:200]     # error text only, never our request
            except Exception:
                detail = ""
            raise LLMError(f"HTTP {e.code}" + (f": {detail}" if detail else "")) from None
        except urllib.error.URLError as e:
            raise LLMError(f"connection failed: {e.reason}") from None
        except (TimeoutError, OSError) as e:
            raise LLMError(f"timed out after {self.timeout_s:g}s" if isinstance(e, TimeoutError) or "timed out" in str(e)
                           else f"connection error: {e}") from None
        try:
            text = payload["choices"][0]["message"]["content"] or ""
        except (KeyError, IndexError, TypeError):
            raise LLMError("unexpected response shape") from None
        return ChatResult(text, time.time() - t0, len(data))
