"""Tracing, metrics and a tamper-evident audit log.

Every turn produces a trace (spans for retrieval, guardrails, model calls,
tools) with latency, tokens and cost. Every security-relevant event goes to
an append-only audit log where each entry hashes the previous one, so any
edit or deletion breaks the chain and `verify()` reports where.
"""

from __future__ import annotations

import hashlib
import json
import threading
import time
import uuid
from collections import Counter
from contextlib import contextmanager
from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
from pathlib import Path


def now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="milliseconds")


@dataclass
class Span:
    name: str
    start_ms: float
    duration_ms: float = 0.0
    attrs: dict = field(default_factory=dict)


@dataclass
class Trace:
    trace_id: str
    tenant: str
    user: str
    question: str
    started_at: str = field(default_factory=now)
    spans: list[Span] = field(default_factory=list)
    input_tokens: int = 0
    output_tokens: int = 0
    cost_usd: float = 0.0
    _t0: float = field(default_factory=time.perf_counter, repr=False)

    @contextmanager
    def span(self, name: str, **attrs):
        s = Span(name=name, start_ms=round((time.perf_counter() - self._t0) * 1000, 2), attrs=dict(attrs))
        t = time.perf_counter()
        try:
            yield s
        finally:
            s.duration_ms = round((time.perf_counter() - t) * 1000, 2)
            self.spans.append(s)

    @property
    def total_ms(self) -> float:
        return round((time.perf_counter() - self._t0) * 1000, 2)

    def to_dict(self) -> dict:
        d = asdict(self)
        d.pop("_t0", None)
        return d


class Metrics:
    """Minimal Prometheus-style counters and latency summary."""

    def __init__(self) -> None:
        self.counters: Counter = Counter()
        self.latencies: list[float] = []
        self._lock = threading.Lock()

    def inc(self, name: str, n: int = 1, **labels) -> None:
        key = name + ("{" + ",".join(f'{k}="{v}"' for k, v in sorted(labels.items())) + "}" if labels else "")
        with self._lock:
            self.counters[key] += n

    def observe(self, ms: float) -> None:
        with self._lock:
            self.latencies.append(ms)

    def render(self) -> str:
        lines = [f"rag_{k} {v}" for k, v in sorted(self.counters.items())]
        if self.latencies:
            xs = sorted(self.latencies)
            for q in (0.5, 0.95, 0.99):
                lines.append(f'rag_turn_latency_ms{{quantile="{q}"}} {xs[min(len(xs) - 1, int(q * len(xs)))]:.1f}')
        return "\n".join(lines) + "\n"


class AuditLog:
    """Append-only JSONL with a SHA-256 hash chain."""

    def __init__(self, path: str | Path):
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self._lock = threading.Lock()
        self._last = self._tail_hash()

    def _tail_hash(self) -> str:
        if not self.path.exists() or self.path.stat().st_size == 0:
            return "0" * 64
        last = self.path.read_text().strip().splitlines()[-1]
        return json.loads(last)["hash"]

    def append(self, event: str, **data) -> dict:
        with self._lock:
            entry = {"id": uuid.uuid4().hex[:12], "ts": now(), "event": event, "data": data, "prev": self._last}
            entry["hash"] = hashlib.sha256(json.dumps(entry, sort_keys=True, default=str).encode()).hexdigest()
            with self.path.open("a") as fh:
                fh.write(json.dumps(entry, default=str) + "\n")
            self._last = entry["hash"]
            return entry

    def verify(self) -> tuple[bool, int | None]:
        """Return (ok, index of first broken entry)."""
        prev = "0" * 64
        if not self.path.exists():
            return True, None
        for i, line in enumerate(self.path.read_text().splitlines()):
            e = json.loads(line)
            h = e.pop("hash")
            if e["prev"] != prev or hashlib.sha256(json.dumps(e, sort_keys=True, default=str).encode()).hexdigest() != h:
                return False, i
            prev = h
        return True, None

    def tail(self, n: int = 50) -> list[dict]:
        if not self.path.exists():
            return []
        return [json.loads(x) for x in self.path.read_text().splitlines()[-n:]]
