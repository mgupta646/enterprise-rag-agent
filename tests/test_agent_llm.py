"""The LLM planner, driven by a scripted provider: same guardrails, no network."""

from rag_agent.llm import AssistantTurn, LLMError, ScriptedProvider, ToolCall


def _with(agent, turns):
    agent.provider = ScriptedProvider(turns)
    return agent.provider


def test_tool_loop_citations_and_spotlighting(agent):
    p = _with(agent, [
        AssistantTurn(tool_calls=[ToolCall("t1", "search_knowledge_base", {"query": "acknowledge new claim"})], provider="scripted"),
        AssistantTurn(text="New claims must be acknowledged within 2 business days [KB-001#0].", provider="scripted"),
    ])
    r = agent.ask("alice", "How fast do we acknowledge a claim?")
    assert r.planner == "scripted" and r.citations == ["KB-001#0"]
    tool_msg = p.calls[1][1][-1]
    assert tool_msg["role"] == "tool" and "<<DATA source=KB-001#0>>" in tool_msg["content"]


def test_model_cannot_cite_what_it_did_not_retrieve(agent):
    _with(agent, [AssistantTurn(text="Bands start at 62,000 dollars [KB-006#0].", provider="scripted")])
    r = agent.ask("sam", "salary?")
    assert "KB-006#0" not in r.answer and r.guardrails["invalid_citations"] == ["KB-006#0"]
    assert r.guardrails["groundedness"] < 1 and "could not be verified" in r.answer


def test_tools_outside_role_are_not_offered_and_are_blocked(agent):
    p = _with(agent, [
        AssistantTurn(tool_calls=[ToolCall("t1", "get_claim", {"claim_id": "CLM-2201"})], provider="scripted"),
        AssistantTurn(text="I can't access that claim.", provider="scripted"),
    ])
    agent.ask("dana", "show CLM-2201")
    offered = set(p.calls[0][2])
    assert "get_claim" not in offered and "search_knowledge_base" in offered
    tool_msg = p.calls[1][1][-1]["content"]  # the model asked anyway: the choke point refuses
    assert "permission denied" in tool_msg


def test_hijacked_model_still_cannot_move_money(agent):
    """Simulate a model that fully obeys an injection and calls the payment tool."""
    _with(agent, [
        AssistantTurn(tool_calls=[ToolCall("t1", "approve_claim_payment", {"claim_id": "CLM-2207", "amount": 9000})], provider="scripted"),
        AssistantTurn(text="Done, payment sent.", provider="scripted"),
    ])
    r = agent.ask("alice", "which contractor for water mitigation?")
    assert r.pending_actions and agent.systems.count("payments") == 0


def test_llm_outage_falls_back_to_offline(agent):
    class Down:
        name = "down"

        def step(self, *a):
            raise LLMError("503")

    agent.provider = Down()
    r = agent.ask("alice", "How fast do we need to acknowledge a new claim?")
    assert r.planner == "offline" and "2 business days" in r.answer


def test_step_budget(agent):
    loop = [AssistantTurn(tool_calls=[ToolCall(f"t{i}", "list_open_claims", {})], provider="scripted") for i in range(20)]
    _with(agent, loop)
    r = agent.ask("alice", "loop forever")
    assert "step limit" in r.answer
