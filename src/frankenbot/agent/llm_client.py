"""Cloud LLM client (OpenAI-compatible chat completions), synchronous.

Always called from a worker thread by the task planner, never from the
simulation loop. The reply is treated as untrusted text: it is parsed as JSON
and validated against the skill registry by the caller, and nothing in it is
ever executed.
"""

from __future__ import annotations

import json
import base64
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
    def __init__(self, base_url: str, model: str, api_key: Optional[str] = None, timeout_s: float = 60.0,
                 *, provider="openai-compatible", region="us-east-1", aws_profile=None, max_tokens=4096):
        parsed = urllib.parse.urlsplit(base_url)
        if provider not in ("openai-compatible", "bedrock"):
            raise ValueError("unsupported VLM provider")
        if provider != "bedrock" and parsed.scheme not in ("http", "https"):
            raise ValueError("LLM base_url must use http(s)")
        if parsed.username or parsed.password or parsed.query or parsed.fragment:
            raise ValueError("service URL must not contain credentials, query parameters or fragments")
        self.base_url, self.model, self.timeout_s = base_url, model, timeout_s
        self._key = api_key                      # never logged or returned
        self.provider, self.region, self.aws_profile = provider, region, aws_profile
        self.max_tokens = max_tokens
        self._bedrock = None

    def describe(self) -> str:
        destination = self.region if self.provider == "bedrock" else self.base_url
        return f"{self.provider} {destination} model={self.model} timeout={self.timeout_s:g}s"

    def chat(self, messages: List[Dict]) -> ChatResult:
        if self.provider == "bedrock":
            return self._chat_bedrock(messages)
        body = {"model": self.model, "temperature": 0, "messages": messages, "max_tokens": self.max_tokens}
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
                if self._key:
                    detail = detail.replace(self._key, "[redacted]")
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

    def _chat_bedrock(self, messages):
        """Translate the shared multimodal message contract to AWS Converse."""
        from botocore.exceptions import BotoCoreError, ClientError
        import boto3
        from botocore.config import Config
        request = {"modelId": self.model, "messages": [],
                   "inferenceConfig": {"maxTokens": self.max_tokens, "temperature": 0.0}}
        systems = []
        for message in messages:
            content = message["content"]
            if message["role"] in ("system", "developer"):
                if not isinstance(content, str):
                    raise LLMError("Bedrock system instructions must be text")
                systems.append({"text": content})
                continue
            blocks = []
            for part in ([{"type": "text", "text": content}] if isinstance(content, str) else content):
                if part["type"] == "text":
                    blocks.append({"text": part["text"]})
                elif part["type"] == "image_url":
                    uri = part["image_url"]["url"]
                    match = re.fullmatch(r"data:image/(png|jpeg|webp|gif);base64,([A-Za-z0-9+/=]+)", uri)
                    if not match:
                        raise LLMError("Bedrock requires an inline image rendered by this application")
                    blocks.append({"image": {"format": match[1], "source": {"bytes": base64.b64decode(match[2], validate=True)}}})
                else:
                    raise LLMError("unsupported Bedrock message content")
            request["messages"].append({"role": message["role"], "content": blocks})
        if systems:
            request["system"] = systems
        t0 = time.time()
        try:
            if self._bedrock is None:
                self._bedrock = boto3.session.Session(profile_name=self.aws_profile or None).client(
                    "bedrock-runtime", region_name=self.region,
                    config=Config(read_timeout=self.timeout_s, connect_timeout=min(10, self.timeout_s),
                                  retries={"max_attempts": 0}))
            response = self._bedrock.converse(**request)
            text = "".join(block.get("text", "") for block in response["output"]["message"]["content"])
            if not text:
                raise LLMError("Bedrock returned no text response")
        except ClientError as error:
            code = error.response.get("Error", {}).get("Code", "unknown")
            raise LLMError(f"Bedrock request failed: {code}") from None
        except BotoCoreError as error:
            raise LLMError(f"Bedrock authentication/transport failed: {type(error).__name__}") from None
        except (KeyError, TypeError):
            raise LLMError("unexpected Bedrock response shape") from None
        size = sum(len(str(m["content"])) for m in messages)
        return ChatResult(text, time.time() - t0, size)
