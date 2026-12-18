"""Document ingestion: frontmatter-aware loading and heading-aware chunking.

Access control is attached at ingestion time. Every chunk carries the ACL of
its source document, so permission checks happen on the chunk, inside the
retriever, before anything is scored. A document a user cannot see can never
influence ranking, let alone reach the model.
"""

from __future__ import annotations

import hashlib
import re
from dataclasses import dataclass, field
from pathlib import Path

import yaml

FRONTMATTER = re.compile(r"^---\n(.*?)\n---\n", re.S)


@dataclass
class Document:
    id: str
    title: str
    acl: list[str]
    text: str
    path: str
    owner: str = ""
    updated: str = ""
    sha: str = ""


@dataclass
class Chunk:
    id: str
    doc_id: str
    title: str
    section: str
    text: str
    acl: list[str]
    updated: str = ""
    flags: list[str] = field(default_factory=list)
    quarantined: list[str] = field(default_factory=list)

    @property
    def citation(self) -> str:
        return f"{self.doc_id} {self.title} > {self.section}" if self.section else f"{self.doc_id} {self.title}"


def load_document(path: Path) -> Document:
    raw = path.read_text(encoding="utf-8")
    m = FRONTMATTER.match(raw)
    meta = yaml.safe_load(m.group(1)) if m else {}
    body = raw[m.end():] if m else raw
    acl = meta.get("acl")
    if not acl:
        raise ValueError(f"{path.name}: documents must declare an acl (deny by default)")
    return Document(
        id=str(meta.get("id") or path.stem), title=str(meta.get("title") or path.stem), acl=[str(a) for a in acl],
        text=body, path=str(path), owner=str(meta.get("owner", "")), updated=str(meta.get("updated", "")),
        sha=hashlib.sha256(raw.encode()).hexdigest()[:16],
    )


def _split_sections(text: str) -> list[tuple[str, str]]:
    sections, current, buf = [], "", []
    for line in text.splitlines():
        h = re.match(r"^#{1,6}\s+(.*)", line)
        if h:
            if any(b.strip() for b in buf):
                sections.append((current, "\n".join(buf).strip()))
            current, buf = h.group(1).strip(), []
        else:
            buf.append(line)
    if any(b.strip() for b in buf):
        sections.append((current, "\n".join(buf).strip()))
    return sections


def chunk_document(doc: Document, max_tokens: int = 180, overlap: int = 30) -> list[Chunk]:
    """Split by section, then pack whole lines up to max_tokens, carrying ~overlap tokens of context forward.

    Packing lines (not raw words) keeps table rows and list items intact, which matters for
    answers like "what is the adjuster payout limit" that live in a single table row.
    """
    chunks: list[Chunk] = []
    for section, body in _split_sections(doc.text):
        lines = [ln for ln in body.splitlines() if ln.strip()]
        buf: list[str] = []
        size = 0
        for ln in lines:
            n = len(ln.split())
            if buf and size + n > max_tokens:
                _emit(chunks, doc, section, buf)
                carry, carried = [], 0
                for prev in reversed(buf):
                    carried += len(prev.split())
                    if carried > overlap:
                        break
                    carry.insert(0, prev)
                buf, size = carry, sum(len(x.split()) for x in carry)
            buf.append(ln)
            size += n
        _emit(chunks, doc, section, buf)
    return chunks


def _emit(chunks: list[Chunk], doc: Document, section: str, buf: list[str]) -> None:
    if buf:
        chunks.append(Chunk(id=f"{doc.id}#{len(chunks)}", doc_id=doc.id, title=doc.title, section=section,
                            text="\n".join(buf), acl=doc.acl, updated=doc.updated))


def load_corpus(docs_dir: str | Path, max_tokens: int = 180, overlap: int = 30) -> tuple[list[Document], list[Chunk]]:
    docs = [load_document(p) for p in sorted(Path(docs_dir).glob("*.md"))]
    chunks = [c for d in docs for c in chunk_document(d, max_tokens, overlap)]
    return docs, chunks
