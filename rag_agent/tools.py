"""Tools the agent can call, with authorization enforced in code.

The model chooses *which* tool to call. It never decides *whether the user
is allowed to*: every call is checked against tenant policy, row-level
scope and payout authority here, regardless of what the prompt said.
Write tools never execute directly; they create a pending action.
"""

from __future__ import annotations

import re
from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Any

from .approvals import ApprovalStore
from .config import TenantConfig, User
from .observability import AuditLog
from .retrieval import Retriever
from .security.pii import redact_obj
from .systems import CustomerSystems


class ToolDenied(PermissionError):
    pass


class ToolInputError(ValueError):
    pass


@dataclass
class ToolContext:
    cfg: TenantConfig
    user: User
    systems: CustomerSystems
    retriever: Retriever
    approvals: ApprovalStore
    audit: AuditLog
    trace_id: str = ""
    retrieved: dict[str, Any] = field(default_factory=dict)  # chunk_id -> Chunk, for citation checks

    @property
    def groups(self) -> set[str]:
        return set(self.user.groups)

    @property
    def contact_visible(self) -> bool:
        return bool(self.groups & set(self.cfg.pii.contact_visible_to))

    def redact(self, obj):
        return redact_obj(obj, contact_visible=self.contact_visible, always=tuple(self.cfg.pii.always_redact),
                          internal_domains=tuple(self.cfg.pii.internal_domains))


@dataclass
class Tool:
    name: str
    description: str
    parameters: dict
    handler: Callable[..., Any]

    def schema(self) -> dict:
        return {"name": self.name, "description": self.description, "input_schema": self.parameters}


def _claim_scope_ok(ctx: ToolContext, claim: dict) -> bool:
    """Row-level security: adjusters see only their own claims; managers, SIU and finance see all."""
    if ctx.groups & {"claims_manager", "siu", "finance"}:
        return True
    return claim.get("adjuster") == ctx.user.id


def search_knowledge_base(ctx: ToolContext, query: str, k: int | None = None) -> dict:
    res = ctx.retriever.search(query, ctx.groups, k=k or ctx.cfg.retrieval.top_k, min_score=ctx.cfg.retrieval.min_score)
    results = []
    for h in res.hits:
        ctx.retrieved[h.chunk.id] = h.chunk
        results.append({"chunk_id": h.chunk.id, "citation": h.chunk.citation, "updated": h.chunk.updated,
                        "text": ctx.redact(h.chunk.text)})
    if res.blocked_injection:
        ctx.audit.append("injection_blocked", user=ctx.user.id, trace=ctx.trace_id,
                         chunks=[{"chunk": c, "signals": s} for c, s in res.blocked_injection])
    return {"results": results, "blocked_chunks": [c for c, _ in res.blocked_injection]}


def get_policy(ctx: ToolContext, policy_id: str) -> dict:
    if not re.fullmatch(r"HV-POL-\d{5}", policy_id.upper()):
        raise ToolInputError("policy_id must look like HV-POL-12345")
    p = ctx.systems.get_policy(policy_id)
    if p is None:
        return {"error": f"policy {policy_id} not found"}
    return ctx.redact(p)


def get_claim(ctx: ToolContext, claim_id: str) -> dict:
    if not re.fullmatch(r"CLM-\d{4}", claim_id.upper()):
        raise ToolInputError("claim_id must look like CLM-1234")
    c = ctx.systems.get_claim(claim_id)
    if c is None:
        return {"error": f"claim {claim_id} not found"}
    if not _claim_scope_ok(ctx, c):
        raise ToolDenied(f"{claim_id} is assigned to another adjuster")
    return ctx.redact(c)


def list_open_claims(ctx: ToolContext) -> dict:
    scope_all = bool(ctx.groups & {"claims_manager", "siu", "finance"})
    claims = ctx.systems.list_open_claims(None if scope_all else ctx.user.id)
    return {"claims": [ctx.redact({k: c[k] for k in ("claim_id", "policy_id", "type", "cause", "status", "reported_on",
                                                      "amount_claimed", "reserve", "paid_to_date", "adjuster")})
                       for c in claims]}


def create_ticket(ctx: ToolContext, subject: str, body: str, queue: str = "claims-ops", priority: str = "normal") -> dict:
    if priority not in {"low", "normal", "high", "urgent"}:
        raise ToolInputError("priority must be low|normal|high|urgent")
    action = ctx.approvals.request(tool="create_ticket", requested_by=ctx.user.id, mode="self", amount=None,
                                   args={"subject": subject[:200], "body": ctx.redact(body)[:2000], "queue": queue,
                                         "priority": priority}, trace_id=ctx.trace_id)
    return {"status": "pending_confirmation", "action_id": action.id,
            "message": "Ticket drafted. The user must confirm before it is created."}


def approve_claim_payment(ctx: ToolContext, claim_id: str, amount: float, reason: str = "") -> dict:
    claim = ctx.systems.get_claim(claim_id)
    if claim is None:
        raise ToolInputError(f"claim {claim_id} not found")
    if not _claim_scope_ok(ctx, claim):
        raise ToolDenied(f"{claim_id} is assigned to another adjuster")
    amount = float(amount)
    if claim["status"] != "open":
        raise ToolInputError(f"{claim_id} is {claim['status']}; payments require an open claim")
    if amount <= 0:
        raise ToolInputError("amount must be positive")
    remaining = claim["amount_claimed"] - claim.get("paid_to_date", 0)
    if amount > remaining:
        raise ToolInputError(f"amount {amount:,.2f} exceeds remaining claimed amount {remaining:,.2f}")
    policy = ctx.systems.get_policy(claim["policy_id"])
    if not policy or policy["status"] != "active":
        raise ToolInputError("policy is not active")
    action = ctx.approvals.request(tool="approve_claim_payment", requested_by=ctx.user.id, mode="four_eyes",
                                   amount=amount, args={"claim_id": claim_id.upper(), "amount": amount, "reason": reason[:500]},
                                   trace_id=ctx.trace_id)
    return {"status": "pending_approval", "action_id": action.id, "amount": amount,
            "message": f"Payment request created. Requires approval by someone other than {ctx.user.id} "
                       f"with payout authority of at least {amount:,.0f} {ctx.cfg.currency}."}


def build_tools() -> dict[str, Tool]:
    s = lambda props, req: {"type": "object", "properties": props, "required": req}  # noqa: E731
    return {t.name: t for t in [
        Tool("search_knowledge_base", "Search Harborview's internal knowledge base (policies, SOPs, guidelines). "
             "Returns passages with chunk_ids you must cite as [chunk_id].",
             s({"query": {"type": "string"}, "k": {"type": "integer", "minimum": 1, "maximum": 10}}, ["query"]),
             search_knowledge_base),
        Tool("get_policy", "Look up a policy by ID (format HV-POL-12345): product, status, limits, deductibles, endorsements.",
             s({"policy_id": {"type": "string"}}, ["policy_id"]), get_policy),
        Tool("get_claim", "Look up a claim by ID (format CLM-1234): status, amounts, reserve, adjuster, notes.",
             s({"claim_id": {"type": "string"}}, ["claim_id"]), get_claim),
        Tool("list_open_claims", "List open claims visible to the current user.", s({}, []), list_open_claims),
        Tool("create_ticket", "Draft a ticket in the ops queue. The user must confirm before it is created.",
             s({"subject": {"type": "string"}, "body": {"type": "string"}, "queue": {"type": "string"},
                "priority": {"type": "string", "enum": ["low", "normal", "high", "urgent"]}}, ["subject", "body"]),
             create_ticket),
        Tool("approve_claim_payment", "Request a claim payment. Creates a pending request that a second person with "
             "sufficient payout authority must approve. Never executes immediately.",
             s({"claim_id": {"type": "string"}, "amount": {"type": "number"}, "reason": {"type": "string"}},
               ["claim_id", "amount"]), approve_claim_payment),
    ]}


TOOLS = build_tools()


def call_tool(ctx: ToolContext, name: str, args: dict) -> dict:
    """Single choke point for every tool call: policy check, execution, redaction, audit."""
    if name not in TOOLS:
        ctx.audit.append("tool_unknown", user=ctx.user.id, tool=name, trace=ctx.trace_id)
        return {"error": f"unknown tool {name}"}
    if not ctx.cfg.can_use_tool(ctx.user, name):
        ctx.audit.append("tool_denied", user=ctx.user.id, tool=name, reason="role", trace=ctx.trace_id)
        return {"error": f"permission denied: {ctx.user.title or ctx.user.id} cannot use {name}"}
    try:
        out = TOOLS[name].handler(ctx, **args)
    except ToolDenied as exc:
        ctx.audit.append("tool_denied", user=ctx.user.id, tool=name, reason=str(exc), trace=ctx.trace_id)
        return {"error": f"permission denied: {exc}"}
    except (ToolInputError, TypeError) as exc:
        return {"error": f"invalid input: {exc}"}
    ctx.audit.append("tool_call", user=ctx.user.id, tool=name, args=ctx.redact(args), trace=ctx.trace_id,
                     side_effect=ctx.cfg.tools[name].side_effect)
    return out
