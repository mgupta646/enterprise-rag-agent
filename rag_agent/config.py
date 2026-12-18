"""Tenant configuration: one YAML per customer deployment."""

from __future__ import annotations

from pathlib import Path

import yaml
from pydantic import BaseModel, Field


class User(BaseModel):
    id: str
    name: str
    title: str = ""
    groups: list[str]


class ToolPolicy(BaseModel):
    side_effect: str = "read"  # read | write
    groups: list[str] = Field(default_factory=list)
    approval: str = "none"  # none | self (requester confirms) | four_eyes (a different authorized person approves)


class PIIPolicy(BaseModel):
    contact_visible_to: list[str] = Field(default_factory=list)
    always_redact: list[str] = Field(default_factory=lambda: ["ssn", "credit_card", "bank_account"])
    internal_domains: list[str] = Field(default_factory=list)


class RetrievalConfig(BaseModel):
    top_k: int = 5
    min_score: float = 0.0
    chunk_tokens: int = 180
    chunk_overlap: int = 30


class AgentConfig(BaseModel):
    max_steps: int = 6
    max_cost_usd_per_turn: float = 0.05


class TenantConfig(BaseModel):
    tenant: str
    display_name: str = ""
    currency: str = "USD"
    users: dict[str, User]
    pii: PIIPolicy = Field(default_factory=PIIPolicy)
    payout_authority: dict[str, float] = Field(default_factory=dict)
    tools: dict[str, ToolPolicy] = Field(default_factory=dict)
    retrieval: RetrievalConfig = Field(default_factory=RetrievalConfig)
    agent: AgentConfig = Field(default_factory=AgentConfig)
    root: Path = Path(".")

    @classmethod
    def load(cls, tenant_dir: str | Path) -> TenantConfig:
        tenant_dir = Path(tenant_dir)
        data = yaml.safe_load((tenant_dir / "tenant.yaml").read_text())
        data["users"] = {uid: {"id": uid, **u} for uid, u in data.get("users", {}).items()}
        data["root"] = tenant_dir
        return cls.model_validate(data)

    def user(self, user_id: str) -> User:
        try:
            return self.users[user_id]
        except KeyError as exc:
            raise PermissionError(f"unknown user {user_id!r}") from exc

    def payout_limit(self, user: User) -> float:
        return max((self.payout_authority.get(g, 0) for g in user.groups), default=0)

    def can_use_tool(self, user: User, tool: str) -> bool:
        pol = self.tools.get(tool)
        return pol is not None and bool(set(pol.groups) & set(user.groups))
