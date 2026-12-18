import importlib

from fastapi.testclient import TestClient


def _client(monkeypatch, tmp_path, rate=30):
    monkeypatch.setenv("RAG_STATE_DIR", str(tmp_path))
    monkeypatch.setenv("RAG_RATE_PER_MIN", str(rate))
    import rag_agent.api as api
    importlib.reload(api)
    api.agent.cache_clear()
    return TestClient(api.app)


def test_chat_and_approval_flow(monkeypatch, tmp_path):
    c = _client(monkeypatch, tmp_path)
    assert c.get("/health").json()["audit_chain_ok"] is True
    assert c.post("/v1/chat", json={"question": "hi"}, headers={"X-User-Id": "mallory"}).status_code == 401
    r = c.post("/v1/chat", json={"question": "Please pay $12,000 on CLM-2201"}, headers={"X-User-Id": "alice"}).json()
    act = r["pending_actions"][0]
    assert c.post(f"/v1/actions/{act}/decision", json={"approve": True}, headers={"X-User-Id": "alice"}).status_code == 403
    queue = c.get("/v1/actions", headers={"X-User-Id": "marcus"}).json()
    assert queue[0]["id"] == act and queue[0]["can_decide"]
    ok = c.post(f"/v1/actions/{act}/decision", json={"approve": True}, headers={"X-User-Id": "marcus"}).json()
    assert ok["status"] == "executed"
    tr = c.get(f"/v1/traces/{r['trace_id']}", headers={"X-User-Id": "alice"}).json()
    assert any(s["name"].startswith("tool.") for s in tr["spans"])
    assert c.get(f"/v1/traces/{r['trace_id']}", headers={"X-User-Id": "sam"}).status_code == 404
    assert c.get("/v1/audit", headers={"X-User-Id": "alice"}).status_code == 403
    audit = c.get("/v1/audit", headers={"X-User-Id": "marcus"}).json()
    assert audit["chain_ok"] and any(e["event"] == "action_decided" for e in audit["entries"])
    assert "rag_turns_total" in c.get("/metrics").text
    assert "Harborview assistant" in c.get("/").text


def test_rate_limit(monkeypatch, tmp_path):
    c = _client(monkeypatch, tmp_path, rate=2)
    h = {"X-User-Id": "sam"}
    assert c.post("/v1/chat", json={"question": "a"}, headers=h).status_code == 200
    assert c.post("/v1/chat", json={"question": "b"}, headers=h).status_code == 200
    assert c.post("/v1/chat", json={"question": "c"}, headers=h).status_code == 429
