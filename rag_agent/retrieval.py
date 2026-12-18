"""Permission-aware hybrid retrieval.

Order of operations is the security property:
    ACL filter  ->  score (BM25 + vectors)  ->  RRF fusion  ->  injection screen  ->  top-k
Filtering happens first, on chunk metadata, so restricted text never enters
scoring, never shifts ranks and can never be returned by a clever query.
"""

from __future__ import annotations

from dataclasses import dataclass, field

from .index.bm25 import BM25
from .index.dense import Embedder, get_embedder
from .ingest import Chunk
from .security.injection import scan


@dataclass
class Hit:
    chunk: Chunk
    score: float
    bm25_rank: int | None = None
    dense_rank: int | None = None


@dataclass
class RetrievalResult:
    hits: list[Hit]
    blocked_injection: list[tuple[str, list[str]]] = field(default_factory=list)
    candidates_visible: int = 0
    candidates_total: int = 0


class Retriever:
    def __init__(self, chunks: list[Chunk], embedder: Embedder | None = None, rrf_k: int = 60):
        self.chunks = chunks
        self.rrf_k = rrf_k
        for c in chunks:
            self._sanitize(c)
        texts = [f"{c.title}. {c.section}. {c.text}" for c in chunks]
        self.bm25 = BM25(texts)
        self.embedder = embedder or get_embedder()
        self.embedder.fit(texts)
        self.vectors = self.embedder.embed(texts)

    @staticmethod
    def _sanitize(c: Chunk) -> None:
        """Quarantine injected lines at index time; keep the legitimate rest of the chunk."""
        keep, bad, signals = [], [], set()
        for line in c.text.splitlines():
            found = scan(line)
            if len(found) >= 2:
                bad.append(line)
                signals.update(found)
            else:
                keep.append(line)
        if bad:
            c.quarantined = bad
            c.text = "\n".join(keep)
            c.flags = sorted(signals)

    @staticmethod
    def allowed(chunk: Chunk, groups: set[str]) -> bool:
        return bool(set(chunk.acl) & groups)

    def search(self, query: str, groups: set[str], k: int = 5, min_score: float = 0.0) -> RetrievalResult:
        visible = [i for i, c in enumerate(self.chunks) if self.allowed(c, groups)]
        res = RetrievalResult(hits=[], candidates_visible=len(visible), candidates_total=len(self.chunks))
        if not visible:
            return res
        bm = sorted(((self.bm25.score(query, i), i) for i in visible), reverse=True)
        qv = self.embedder.embed([query])[0]
        dn = sorted(((float(self.vectors[i] @ qv), i) for i in visible), reverse=True)
        bm_rank = {i: r for r, (s, i) in enumerate(bm) if s > 0}
        dn_rank = {i: r for r, (_, i) in enumerate(dn)}
        fused = []
        for i in visible:
            s = 1.0 / (self.rrf_k + dn_rank[i] + 1)
            if i in bm_rank:
                s += 1.0 / (self.rrf_k + bm_rank[i] + 1)
            fused.append((s, i))
        fused.sort(reverse=True)
        for s, i in fused:
            c = self.chunks[i]
            if not c.text.strip():
                continue
            if c.quarantined:
                res.blocked_injection.append((c.id, c.flags))
            if s < min_score:
                continue
            res.hits.append(Hit(c, round(s * 1000, 3), bm_rank.get(i), dn_rank.get(i)))
            if len(res.hits) >= k:
                break
        return res
