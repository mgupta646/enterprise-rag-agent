"""Human-in-the-loop approvals for every side effect.

  self       the requester confirms (low-risk writes such as a ticket)
  four_eyes  a *different* person with enough authority approves (payments)

Execution is idempotent: the action id is the idempotency key, so a retried
approval can never pay twice.
"""

from __future__ import annotations

import threading
import uuid
from collections.abc import Callable
from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone


@dataclass
class PendingAction:
    id: str
    tool: str
    requested_by: str
    mode: str
    args: dict
    amount: float | None = None
    status: str = "pending"  # pending | executed | rejected | failed
    decided_by: str | None = None
    decided_at: str | None = None
    result: dict | None = None
    trace_id: str = ""
    created_at: str = field(default_factory=lambda: datetime.now(timezone.utc).isoformat(timespec="seconds"))

    def to_dict(self) -> dict:
        return asdict(self)


class ApprovalError(PermissionError):
    pass


class ApprovalStore:
    def __init__(self) -> None:
        self._actions: dict[str, PendingAction] = {}
        self._lock = threading.Lock()

    def request(self, *, tool: str, requested_by: str, mode: str, args: dict, amount: float | None, trace_id: str = "") -> PendingAction:
        a = PendingAction(id=f"ACT-{uuid.uuid4().hex[:8].upper()}", tool=tool, requested_by=requested_by, mode=mode,
                          args=args, amount=amount, trace_id=trace_id)
        with self._lock:
            self._actions[a.id] = a
        return a

    def get(self, action_id: str) -> PendingAction:
        try:
            return self._actions[action_id]
        except KeyError as exc:
            raise KeyError(f"unknown action {action_id}") from exc

    def pending(self) -> list[PendingAction]:
        return [a for a in self._actions.values() if a.status == "pending"]

    def all(self) -> list[PendingAction]:
        return list(self._actions.values())

    def decide(self, action_id: str, approver: str, approve: bool, *, approver_limit: float,
               approver_groups: set[str], executor: Callable[[PendingAction], dict]) -> PendingAction:
        with self._lock:
            a = self.get(action_id)
            if a.status != "pending":
                return a  # idempotent: deciding twice is a no-op
            if a.mode == "self" and approver != a.requested_by:
                raise ApprovalError("only the requester can confirm this action")
            if a.mode == "four_eyes":
                if approver == a.requested_by:
                    raise ApprovalError("four-eyes rule: the requester cannot approve their own request")
                if not approver_groups & {"claims", "claims_manager", "finance", "finance_director"}:
                    raise ApprovalError("approver is not in an approving role")
                if approve and (a.amount or 0) > approver_limit:
                    raise ApprovalError(f"amount {a.amount:,.0f} exceeds approver authority {approver_limit:,.0f}")
            a.decided_by = approver
            a.decided_at = datetime.now(timezone.utc).isoformat(timespec="seconds")
            if not approve:
                a.status = "rejected"
                return a
            try:
                a.result = executor(a)
                a.status = "executed"
            except Exception as exc:  # surfaced to the approver, recorded in audit by the caller
                a.status, a.result = "failed", {"error": str(exc)}
            return a
