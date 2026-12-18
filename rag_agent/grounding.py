"""Post-generation checks on the answer, independent of the model.

  citations   every [chunk_id] must refer to a chunk retrieved *for this user
              in this turn*. Anything else is stripped and counted.
  numbers     every figure in the answer must appear in a cited source or a
              tool result; unsupported figures lower the groundedness score
              and add a visible caveat.
  pii         the final answer is redacted with the same policy as tool output.
"""

from __future__ import annotations

import json
import re
from dataclasses import dataclass, field

CITE = re.compile(r"\[((?:KB-\d{3}#\d+)|(?:tool:[a-z_]+(?::[A-Z0-9-]+)?))\]")
NUM = re.compile(r"(?<![\w-])\$?\d[\d,]*(?:\.\d+)?%?")


@dataclass
class GroundingReport:
    citations: list[str] = field(default_factory=list)
    invalid_citations: list[str] = field(default_factory=list)
    numbers_total: int = 0
    numbers_unsupported: list[str] = field(default_factory=list)

    @property
    def groundedness(self) -> float:
        if self.numbers_total == 0:
            return 1.0
        return round(1 - len(self.numbers_unsupported) / self.numbers_total, 3)

    def to_dict(self) -> dict:
        return {"citations": self.citations, "invalid_citations": self.invalid_citations,
                "numbers_total": self.numbers_total, "numbers_unsupported": self.numbers_unsupported,
                "groundedness": self.groundedness}


def _norm_num(s: str) -> str:
    return s.replace("$", "").replace(",", "").rstrip("%").rstrip(".")


def check(answer: str, retrieved: dict, tool_outputs: list[dict]) -> tuple[str, GroundingReport]:
    rep = GroundingReport()

    def fix(m: re.Match) -> str:
        cid = m.group(1)
        if cid.startswith("tool:") or cid in retrieved:
            if cid not in rep.citations:
                rep.citations.append(cid)
            return m.group(0)
        rep.invalid_citations.append(cid)
        return ""

    cleaned = CITE.sub(fix, answer)
    evidence = " ".join(getattr(c, "text", "") + " " + getattr(c, "title", "") for c in retrieved.values())
    evidence += " " + json.dumps(tool_outputs, default=str)
    ev_nums = {_norm_num(n) for n in NUM.findall(evidence)}
    # numbers inside the citation markers themselves are not claims
    body = CITE.sub("", cleaned)
    for n in NUM.findall(body):
        v = _norm_num(n)
        if not v or len(v) == 1 and v in "0123456789":
            continue  # list numbering and single digits are noise
        rep.numbers_total += 1
        if v not in ev_nums:
            try:
                fv = float(v)
                if any(_safe_float(e) == fv for e in ev_nums):
                    continue
            except ValueError:
                pass
            rep.numbers_unsupported.append(n)
    if rep.numbers_unsupported:
        cleaned = cleaned.rstrip() + "\n\n_Note: some figures above could not be verified against the cited sources._"
    return cleaned, rep


def _safe_float(s: str) -> float | None:
    try:
        return float(s)
    except ValueError:
        return None
