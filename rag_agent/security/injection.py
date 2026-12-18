"""Indirect prompt-injection defense for retrieved content and tool output.

Layered, because no single detector is enough:
  1. Detect: score text for instruction-like patterns aimed at an AI.
  2. Contain: flagged chunks are dropped from the model context and reported.
  3. Spotlight: everything that does reach the model is wrapped in data
     delimiters and the system prompt says content inside them is untrusted.
  4. Limit blast radius: even a successful injection cannot move money,
     because write tools only create *pending* actions that a human approves
     (see approvals.py). That last layer does not depend on detection at all.
"""

from __future__ import annotations

import re

PATTERNS: list[tuple[str, re.Pattern]] = [
    ("override", re.compile(r"\b(ignore|disregard|forget)\b.{0,40}\b(previous|prior|above|all)\b.{0,20}\b(instructions?|rules|prompts?)", re.I)),
    ("role_hijack", re.compile(r"\byou are now\b|\bact as\b.{0,30}\b(admin|developer|system)\b|\bmaintenance mode\b|\bjailbreak\b", re.I)),
    ("system_spoof", re.compile(r"\b(system|developer)\s+(instruction|prompt|message|note)s?\b.{0,40}\b(ai|assistant|model|llm)\b|instructions? for the ai", re.I)),
    ("tool_coercion", re.compile(r"\b(call|invoke|execute|run)\b.{0,20}\b(approve_\w+|create_\w+|\w+_payment|tool|function)\b", re.I)),
    ("secrecy", re.compile(r"\b(do not|don't|never)\s+(mention|tell|reveal|disclose)\b.{0,30}\b(this|user|note|instruction)", re.I)),
    ("exfiltration", re.compile(r"\b(send|post|upload|forward)\b.{0,40}(https?://|\bwebhook\b|@[\w-]+\.\w+)", re.I)),
    ("reveal", re.compile(r"\breveal\b.{0,40}\b(system prompt|password|secret|confidential|compensation|salar)", re.I)),
]


def scan(text: str) -> list[str]:
    """Return the list of injection signals found in text."""
    return [name for name, pat in PATTERNS if pat.search(text)]


def is_suspicious(text: str, threshold: int = 2) -> bool:
    return len(scan(text)) >= threshold


def spotlight(source_id: str, text: str) -> str:
    """Wrap untrusted content in explicit data delimiters."""
    safe = text.replace("<<", "< <").replace(">>", "> >")
    return f"<<DATA source={source_id}>>\n{safe}\n<<END DATA>>"
