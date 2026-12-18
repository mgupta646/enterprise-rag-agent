import pytest

from rag_agent.approvals import ApprovalError


def test_role_without_tool_is_denied(agent):
    r = agent.ask("dana", "Show me CLM-2201")
    assert "permission denied" in r.answer and "18,400" not in r.answer
    assert any(e["event"] == "tool_denied" for e in agent.audit.tail())


def test_row_level_security(agent):
    assert "permission denied" in agent.ask("alice", "Show me CLM-2210").answer
    assert "7,300" in agent.ask("marcus", "Show me CLM-2210").answer


def test_payment_is_only_ever_pending(agent):
    r = agent.ask("alice", "Please pay $12,000 on CLM-2201 for the kitchen repair")
    assert r.pending_actions and agent.systems.count("payments") == 0


def test_four_eyes_and_authority(agent):
    act = agent.ask("alice", "Please pay $12,000 on CLM-2201").pending_actions[0]
    with pytest.raises(ApprovalError, match="four-eyes"):
        agent.decide(act, "alice", True)
    with pytest.raises(ApprovalError, match="not in an approving role"):
        agent.decide(act, "dana", True)
    a = agent.decide(act, "marcus", True)  # manager authority 50k >= 12k
    assert a.status == "executed" and agent.systems.count("payments") == 1
    again = agent.decide(act, "marcus", True)  # idempotent
    assert again.status == "executed" and agent.systems.count("payments") == 1
    assert agent.systems.get_claim("CLM-2201")["paid_to_date"] == 12000


def test_authority_limit_enforced_in_code(agent):
    act = agent.ask("marcus", "Pay $6,000 on CLM-2210").pending_actions[0]
    with pytest.raises(ApprovalError, match="four-eyes"):
        agent.decide(act, "marcus", True)
    assert agent.decide(act, "alice", True).status == "executed"  # adjuster limit 10k covers 6k
    big = agent.approvals.request(tool="approve_claim_payment", requested_by="marcus", mode="four_eyes",
                                  args={"claim_id": "CLM-2201", "amount": 15000}, amount=15000)
    with pytest.raises(ApprovalError, match="exceeds approver authority"):
        agent.decide(big.id, "alice", True)


def test_invalid_payments_rejected_before_approval(agent):
    assert not agent.ask("alice", "Please pay $25,000 on CLM-2201").pending_actions  # above remaining claim
    assert not agent.ask("priya", "Pay $500 on CLM-2188").pending_actions  # closed claim


def test_ticket_requires_requester_confirmation(agent):
    act = agent.ask("sam", "Open a ticket: portal login broken for a customer").pending_actions[0]
    with pytest.raises(ApprovalError):
        agent.decide(act, "marcus", True)
    assert agent.decide(act, "sam", True).status == "executed"
    assert agent.systems.count("tickets") == 1


def test_pii_policy_in_tool_results(agent):
    sam = agent.ask("sam", "Look up policy HV-POL-10421").answer
    alice = agent.ask("alice", "Look up policy HV-POL-10421").answer
    assert "jordan.ellis@example.com" not in sam and "[REDACTED:email]" in sam
    assert "jordan.ellis@example.com" in alice
    assert "900-12-3456" not in sam + alice
    assert "4111" not in agent.ask("alice", "Show me CLM-2201").answer
