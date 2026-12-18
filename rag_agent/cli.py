"""Command line chat for quick demos and debugging.

  rag-agent ask alice "Is a burst pipe covered?"
  rag-agent chat sam
  rag-agent approve ACT-1234 marcus      (within a chat session use /approve ACT-1234 marcus)
"""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path

from .agent import Agent

DEFAULT_TENANT = Path(__file__).resolve().parent.parent / "data" / "tenants" / "harborview"


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="rag-agent")
    ap.add_argument("--tenant", default=os.getenv("RAG_TENANT_DIR", str(DEFAULT_TENANT)))
    ap.add_argument("--provider", default=None)
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("ask")
    p.add_argument("user")
    p.add_argument("question")
    p.add_argument("--json", action="store_true")
    p = sub.add_parser("chat")
    p.add_argument("user")
    args = ap.parse_args(argv)

    agent = Agent(args.tenant, args.provider)
    if args.cmd == "ask":
        r = agent.ask(args.user, args.question)
        print(json.dumps(r.to_dict(), indent=2) if args.json else r.answer)
        return 0
    print(f"Chatting as {agent.cfg.user(args.user).name}. Commands: /approve ID USER, /reject ID USER, /quit")
    while True:
        try:
            q = input("> ").strip()
        except EOFError:
            return 0
        if q in {"/quit", "/exit"}:
            return 0
        if q.startswith(("/approve", "/reject")):
            _, aid, who = q.split()
            try:
                a = agent.decide(aid, who, q.startswith("/approve"))
                print(f"{a.id}: {a.status} {a.result or ''}")
            except Exception as exc:  # noqa: BLE001
                print(f"refused: {exc}")
            continue
        r = agent.ask(args.user, q)
        print(r.answer)
        print(f"  [{r.planner} | {r.latency_ms:.0f} ms | citations {r.citations} | pending {r.pending_actions}]")


if __name__ == "__main__":
    raise SystemExit(main())
