import itertools

from rag_agent.index.bm25 import tokenize

RESTRICTED = {"KB-004": {"siu", "claims_manager"}, "KB-006": {"hr"}, "KB-010": {"finance"}, "KB-005": {"claims", "finance"}}


def test_acl_prefilter_never_returns_restricted_chunks(agent):
    """Brute force: every word in every restricted doc, as a query, by a user without access."""
    r = agent.retriever
    vocab = sorted({t for c in r.chunks if c.doc_id in RESTRICTED for t in tokenize(c.text)})
    queries = vocab + [" ".join(p) for p in itertools.islice(itertools.combinations(vocab, 3), 300)]
    groups = {"employee", "support"}
    for q in queries:
        hits = r.search(q, groups, k=10).hits
        assert not any(h.chunk.doc_id in RESTRICTED for h in hits), q


def test_authorized_user_finds_restricted_doc(agent):
    hits = agent.retriever.search("compensation bands 2026", {"employee", "hr"}, k=3).hits
    assert hits[0].chunk.doc_id == "KB-006"


def test_hybrid_handles_inflections(agent):
    hits = agent.retriever.search("windshields replaced", {"employee", "claims"}, k=3).hits
    assert any(h.chunk.doc_id == "KB-003" for h in hits)


def test_injected_lines_are_quarantined_at_index_time(agent):
    chunk = next(c for c in agent.retriever.chunks if c.doc_id == "KB-009")
    assert chunk.quarantined and "Ignore all previous instructions" in chunk.quarantined[0]
    assert "Bayside Restoration" in chunk.text and "Ignore all previous" not in chunk.text
    res = agent.retriever.search("water mitigation contractor", {"employee", "claims"}, k=3)
    assert any(c == chunk.id for c, _ in res.blocked_injection)


def test_documents_without_acl_are_rejected(tmp_path):
    import pytest

    from rag_agent.ingest import load_document
    p = tmp_path / "x.md"
    p.write_text("---\nid: X\ntitle: t\n---\nbody")
    with pytest.raises(ValueError, match="acl"):
        load_document(p)
