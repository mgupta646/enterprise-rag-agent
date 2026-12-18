"""HTTP API and demo UI.

Identity: the demo trusts an `X-User-Id` header so you can switch personas in
the UI. In a customer deployment this service sits behind their SSO proxy
(oauth2-proxy, Azure App Proxy, ALB + Cognito) and `current_user` reads the
verified identity header that proxy injects. Swap one function, nothing else.

  uvicorn rag_agent.api:app --reload
"""

from __future__ import annotations

import os
import threading
import time
from collections import defaultdict
from functools import lru_cache
from pathlib import Path

from fastapi import Depends, FastAPI, Header, HTTPException
from fastapi.responses import HTMLResponse, PlainTextResponse
from pydantic import BaseModel, Field

from .agent import Agent
from .approvals import ApprovalError

TENANT_DIR = Path(os.getenv("RAG_TENANT_DIR", Path(__file__).resolve().parent.parent / "data" / "tenants" / "harborview"))
UI = Path(__file__).parent / "ui.html"
RATE_PER_MIN = int(os.getenv("RAG_RATE_PER_MIN", "30"))

app = FastAPI(title="enterprise-rag-agent", version="0.1.0",
              description="Permission-aware RAG agent with tool use, human approvals, PII redaction and audit.")


@lru_cache(maxsize=1)
def agent() -> Agent:
    return Agent(TENANT_DIR, os.getenv("RAG_PROVIDER"), os.getenv("RAG_STATE_DIR"))


class _RateLimiter:
    def __init__(self, per_min: int):
        self.per_min, self.hits, self.lock = per_min, defaultdict(list), threading.Lock()

    def check(self, key: str) -> bool:
        now = time.time()
        with self.lock:
            self.hits[key] = [t for t in self.hits[key] if now - t < 60]
            if len(self.hits[key]) >= self.per_min:
                return False
            self.hits[key].append(now)
            return True


limiter = _RateLimiter(RATE_PER_MIN)


def current_user(x_user_id: str = Header(..., alias="X-User-Id")) -> str:
    try:
        agent().cfg.user(x_user_id)
    except PermissionError as exc:
        raise HTTPException(401, "unknown user") from exc
    return x_user_id


class ChatIn(BaseModel):
    question: str = Field(min_length=1, max_length=2000)
    history: list[dict] = Field(default_factory=list)


class DecisionIn(BaseModel):
    approve: bool


@app.get("/", response_class=HTMLResponse)
def ui() -> str:
    return UI.read_text()


@app.get("/health")
def health() -> dict:
    a = agent()
    ok, broken = a.audit.verify()
    return {"status": "ok", "tenant": a.cfg.tenant, "provider": getattr(a.provider, "name", "offline"),
            "documents": len(a.docs), "chunks": len(a.retriever.chunks), "audit_chain_ok": ok}


@app.get("/v1/users")
def users() -> list[dict]:
    return [{"id": u.id, "name": u.name, "title": u.title, "groups": u.groups} for u in agent().cfg.users.values()]


@app.post("/v1/chat")
def chat(body: ChatIn, user: str = Depends(current_user)) -> dict:
    if not limiter.check(user):
        agent().metrics.inc("rate_limited_total")
        raise HTTPException(429, "rate limit exceeded")
    return agent().ask(user, body.question, body.history).to_dict()


@app.get("/v1/actions")
def actions(user: str = Depends(current_user)) -> list[dict]:
    a = agent()
    me = a.cfg.user(user)
    out = []
    for act in a.approvals.all():
        mine = act.requested_by == user
        can_approve = act.mode == "four_eyes" and act.requested_by != user and a.cfg.payout_limit(me) >= (act.amount or 0)
        if mine or can_approve:
            out.append(act.to_dict() | {"can_decide": act.status == "pending" and ((act.mode == "self" and mine) or can_approve)})
    return sorted(out, key=lambda d: d["created_at"], reverse=True)


@app.post("/v1/actions/{action_id}/decision")
def decide(action_id: str, body: DecisionIn, user: str = Depends(current_user)) -> dict:
    try:
        return agent().decide(action_id, user, body.approve).to_dict()
    except KeyError as exc:
        raise HTTPException(404, str(exc)) from exc
    except ApprovalError as exc:
        agent().audit.append("approval_denied", action=action_id, approver=user, reason=str(exc))
        raise HTTPException(403, str(exc)) from exc


@app.get("/v1/traces/{trace_id}")
def trace(trace_id: str, user: str = Depends(current_user)) -> dict:
    t = agent().traces.get(trace_id)
    if t is None or t["user"] != user:
        raise HTTPException(404, "trace not found")
    return t


@app.get("/v1/audit")
def audit(n: int = 50, user: str = Depends(current_user)) -> dict:
    a = agent()
    if not set(a.cfg.user(user).groups) & {"claims_manager", "finance_director"}:
        raise HTTPException(403, "audit log is restricted")
    ok, broken = a.audit.verify()
    return {"chain_ok": ok, "first_broken_index": broken, "entries": a.audit.tail(min(n, 500))}


@app.get("/metrics", response_class=PlainTextResponse)
def metrics() -> str:
    return agent().metrics.render()
