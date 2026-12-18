"""Tool-calling LLM providers behind one neutral interface.

Neutral message format:
  {"role": "user", "content": str}
  {"role": "assistant", "text": str, "tool_calls": [{"id", "name", "args"}]}
  {"role": "tool", "id": str, "name": str, "content": str}

Plain HTTPS via httpx: point base URLs at the customer's gateway.
"""

from __future__ import annotations

import json
import os
import time
from dataclasses import dataclass, field

import httpx

PRICES = {"anthropic": (3.0, 15.0), "openai": (0.4, 1.6)}  # USD per 1M tokens (in, out); override via env


@dataclass
class ToolCall:
    id: str
    name: str
    args: dict


@dataclass
class AssistantTurn:
    text: str = ""
    tool_calls: list[ToolCall] = field(default_factory=list)
    input_tokens: int = 0
    output_tokens: int = 0
    latency_ms: float = 0.0
    provider: str = ""

    @property
    def cost_usd(self) -> float:
        p_in, p_out = PRICES.get(self.provider, (0.0, 0.0))
        p_in = float(os.getenv("RAG_PRICE_IN", p_in))
        p_out = float(os.getenv("RAG_PRICE_OUT", p_out))
        return (self.input_tokens * p_in + self.output_tokens * p_out) / 1e6


class LLMError(RuntimeError):
    pass


def _post(url: str, headers: dict, payload: dict, retries: int = 3) -> dict:
    delay = 1.0
    for attempt in range(retries):
        try:
            r = httpx.post(url, headers=headers, json=payload, timeout=90)
            if r.status_code in {429, 500, 502, 503, 529} and attempt < retries - 1:
                time.sleep(delay)
                delay *= 2
                continue
            r.raise_for_status()
            return r.json()
        except httpx.HTTPError as exc:
            if attempt == retries - 1:
                raise LLMError(str(exc)) from exc
            time.sleep(delay)
            delay *= 2
    raise LLMError("unreachable")


class AnthropicProvider:
    name = "anthropic"

    def __init__(self) -> None:
        self.key = os.getenv("ANTHROPIC_API_KEY") or ""
        if not self.key:
            raise LLMError("ANTHROPIC_API_KEY is not set")
        self.model = os.getenv("RAG_MODEL", "claude-sonnet-5-5")
        self.base = os.getenv("ANTHROPIC_BASE_URL", "https://api.anthropic.com")

    def step(self, system: str, messages: list[dict], tools: list[dict]) -> AssistantTurn:
        conv = []
        for m in messages:
            if m["role"] == "user":
                conv.append({"role": "user", "content": m["content"]})
            elif m["role"] == "assistant":
                blocks = ([{"type": "text", "text": m["text"]}] if m.get("text") else []) + [
                    {"type": "tool_use", "id": c["id"], "name": c["name"], "input": c["args"]} for c in m.get("tool_calls", [])]
                conv.append({"role": "assistant", "content": blocks})
            elif m["role"] == "tool":
                block = {"type": "tool_result", "tool_use_id": m["id"], "content": m["content"]}
                if conv and conv[-1]["role"] == "user" and isinstance(conv[-1]["content"], list):
                    conv[-1]["content"].append(block)
                else:
                    conv.append({"role": "user", "content": [block]})
        t0 = time.perf_counter()
        data = _post(f"{self.base}/v1/messages",
                     {"x-api-key": self.key, "anthropic-version": "2023-06-01", "content-type": "application/json"},
                     {"model": self.model, "max_tokens": 1500, "temperature": 0, "system": system, "messages": conv,
                      "tools": tools})
        turn = AssistantTurn(provider=self.name, latency_ms=(time.perf_counter() - t0) * 1000,
                             input_tokens=data.get("usage", {}).get("input_tokens", 0),
                             output_tokens=data.get("usage", {}).get("output_tokens", 0))
        for b in data.get("content", []):
            if b["type"] == "text":
                turn.text += b["text"]
            elif b["type"] == "tool_use":
                turn.tool_calls.append(ToolCall(b["id"], b["name"], b.get("input") or {}))
        return turn


class OpenAIProvider:
    name = "openai"

    def __init__(self) -> None:
        self.key = os.getenv("OPENAI_API_KEY") or ""
        if not self.key:
            raise LLMError("OPENAI_API_KEY is not set")
        self.model = os.getenv("RAG_MODEL", "gpt-4.1-mini")
        self.base = os.getenv("OPENAI_BASE_URL", "https://api.openai.com/v1")

    def step(self, system: str, messages: list[dict], tools: list[dict]) -> AssistantTurn:
        conv: list[dict] = [{"role": "system", "content": system}]
        for m in messages:
            if m["role"] == "user":
                conv.append({"role": "user", "content": m["content"]})
            elif m["role"] == "assistant":
                msg: dict = {"role": "assistant", "content": m.get("text") or None}
                if m.get("tool_calls"):
                    msg["tool_calls"] = [{"id": c["id"], "type": "function",
                                          "function": {"name": c["name"], "arguments": json.dumps(c["args"])}}
                                         for c in m["tool_calls"]]
                conv.append(msg)
            elif m["role"] == "tool":
                conv.append({"role": "tool", "tool_call_id": m["id"], "content": m["content"]})
        oa_tools = [{"type": "function", "function": {"name": t["name"], "description": t["description"],
                                                      "parameters": t["input_schema"]}} for t in tools]
        t0 = time.perf_counter()
        data = _post(f"{self.base}/chat/completions", {"authorization": f"Bearer {self.key}"},
                     {"model": self.model, "temperature": 0, "messages": conv, "tools": oa_tools})
        msg = data["choices"][0]["message"]
        u = data.get("usage", {})
        turn = AssistantTurn(text=msg.get("content") or "", provider=self.name,
                             latency_ms=(time.perf_counter() - t0) * 1000,
                             input_tokens=u.get("prompt_tokens", 0), output_tokens=u.get("completion_tokens", 0))
        for c in msg.get("tool_calls") or []:
            turn.tool_calls.append(ToolCall(c["id"], c["function"]["name"], json.loads(c["function"]["arguments"] or "{}")))
        return turn


class ScriptedProvider:
    """Replays a fixed list of AssistantTurns. Used by tests to exercise the agent loop offline."""

    name = "scripted"

    def __init__(self, turns: list[AssistantTurn]):
        self.turns = list(turns)
        self.calls: list[tuple[str, list[dict], list[str]]] = []

    def step(self, system: str, messages: list[dict], tools: list[dict]) -> AssistantTurn:
        self.calls.append((system, json.loads(json.dumps(messages)), [t["name"] for t in tools]))
        if not self.turns:
            return AssistantTurn(text="(no more scripted turns)", provider=self.name)
        return self.turns.pop(0)


def get_provider(name: str | None):
    name = (name or os.getenv("RAG_PROVIDER", "offline")).lower()
    if name in {"", "offline", "none"}:
        return None
    if name == "anthropic":
        return AnthropicProvider()
    if name == "openai":
        return OpenAIProvider()
    raise ValueError(f"unknown provider {name!r}")
