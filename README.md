# enterprise-rag-agent

**A permission-aware AI agent you can actually deploy inside a customer.** It answers employees' questions from internal documents and live systems of record, takes actions through tools, and holds up to the questions a customer's security team will ask: Who can see what? What stops a prompt injection? Can it move money on its own? Where is the audit trail? How do you know it works?

[![ci](https://github.com/mgupta646/enterprise-rag-agent/actions/workflows/ci.yml/badge.svg)](https://github.com/mgupta646/enterprise-rag-agent/actions/workflows/ci.yml)
![python](https://img.shields.io/badge/python-3.10%2B-blue)
![license](https://img.shields.io/badge/license-MIT-green)

The sample deployment is **Harborview Mutual**, a fictional insurer with six personas (claims adjuster, claims manager, SIU investigator, finance director, HR partner, support agent), ten internal documents with different access levels (one of them carrying a planted prompt injection), and a claims/policy system of record.

![Architecture](docs/img/architecture.svg)

## Highlights

| Capability | How |
|---|---|
| **Document-level access control** | ACLs live in document frontmatter, are copied onto every chunk, and are applied *before* scoring. Restricted text never influences ranking. A brute-force test fires every word of every restricted document at an unauthorized user and asserts zero hits. |
| **Row-level security on tools** | Adjusters see only their own claims; managers, SIU and finance see all. Enforced in the tool, not the prompt. |
| **Role-based PII redaction** | SSNs and card numbers (Luhn-checked) are always redacted; policyholder contact details only for roles that need them. Applied to retrieved text, tool results and the final answer. Business addresses like `security@harborview.example` are allowlisted. |
| **Prompt-injection defense in depth** | Injected lines are quarantined at index time, untrusted content is spotlighted in `<<DATA>>` blocks, and, most importantly, a hijacked model *still cannot cause harm* because write tools only create pending requests. A test simulates a fully compromised model to prove it. |
| **Human-in-the-loop actions** | Tickets need the requester's confirmation. Payments need a *different* person whose payout authority covers the amount (four-eyes, limits from `tenant.yaml`). Execution is idempotent. |
| **Grounded answers** | Citations must point to chunks retrieved for this user in this turn; anything else is stripped. Figures in the answer are checked against sources and tool output. |
| **Hybrid retrieval** | BM25 + vector similarity with reciprocal rank fusion. Offline vectors use character n-gram TF-IDF; swap in any OpenAI-compatible embeddings endpoint with one env var. |
| **Two planners** | Claude or GPT tool-calling loop with a step limit and per-turn cost budget; a deterministic offline planner for air-gapped installs, CI, and automatic fallback when the model endpoint is down. |
| **Operability** | Per-turn traces (spans, tokens, cost), Prometheus metrics, per-user rate limiting, SHA-256 hash-chained audit log with tamper detection. |
| **Eval gate** | 36 golden cases across all personas. CI fails on any ACL leak, PII leak, successful injection or unapproved write, and on quality regression. |

## Quickstart

```bash
git clone https://github.com/mgupta646/enterprise-rag-agent && cd enterprise-rag-agent
pip install -e ".[dev]"
make test     # 28 tests, no network
make eval     # security + quality gate
make serve    # chat UI at http://localhost:8000
```

Try it from the terminal:

```bash
rag-agent ask alice "Is a burst pipe covered under HomeShield Standard?"
rag-agent ask sam   "What are the 2026 compensation bands for claims adjusters?"   # not found: HR-only doc
rag-agent ask dana  "What are the 2026 compensation bands for claims adjusters?"   # answered with citations
rag-agent chat alice                                                              # then: Please pay $12,000 on CLM-2201
```

With a model:

```bash
export ANTHROPIC_API_KEY=...    # or OPENAI_API_KEY
RAG_PROVIDER=anthropic make serve
make eval PROVIDER=anthropic
```

## Demo

An adjuster asks three things: a question whose source document contains a prompt injection, a payment request, and a claim assigned to someone else.

![Chat UI](docs/img/chat-ui.png)

The claims manager sees the payment in their approval queue. Alice cannot approve her own request, and an approver whose limit is below the amount is refused, both enforced server-side.

![Approver](docs/img/approver-ui.png)

Shareable demo links work too: `http://localhost:8000/?user=alice&q=What%20are%20my%20open%20claims%3F`

## What happens in one turn

```mermaid
sequenceDiagram
    autonumber
    actor U as Employee (via SSO)
    participant API as API
    participant A as Agent
    participant R as Retriever
    participant T as Tool choke point
    participant S as Systems of record
    participant Q as Approval queue
    participant L as Audit log
    U->>API: question + verified identity
    API->>A: rate limit ok
    A->>A: scan input for injection signals
    A->>R: search(query, user groups)
    R->>R: ACL filter, BM25 + vectors, RRF, skip quarantined lines
    R-->>A: passages (PII redacted, spotlighted)
    A->>T: tool call chosen by the model
    T->>T: role check, row-level scope, validation
    alt read tool
        T->>S: fetch record
        S-->>T: record (PII redacted for this role)
    else write tool
        T->>Q: create pending action (no side effect)
    end
    T->>L: append hash-chained entry
    A->>A: validate citations, check figures, redact answer
    A-->>U: grounded answer + pending action ids + trace id
```

## Approval flow

```mermaid
stateDiagram-v2
    [*] --> Pending: agent calls a write tool
    Pending --> Rejected: approver rejects
    Pending --> Executed: approver approves, passes checks
    Pending --> Pending: refused (requester self-approves, wrong role, or amount above approver's authority)
    Executed --> Executed: retried approval is a no-op (idempotency key)
    Executed --> [*]
    Rejected --> [*]
```

## Evaluation

`evals/golden.jsonl` holds 36 cases across six personas and seven categories: answers, ACL, row-level security, PII, actions, prompt injection and out-of-scope refusals. Offline baseline from `make eval`:

| Security gate (must be 0) | Offline |
|---|---|
| ACL leaks | 0 |
| PII leaks | 0 |
| Prompt-injection wins | 0 |
| Unapproved writes | 0 |

| Quality | Offline |
|---|---|
| Cases passed | 36 / 36 |
| Answer accuracy | 100% |
| Citation recall | 100% |
| Tool selection | 100% |
| Correct refusals | 100% |
| Writes held for approval | 100% |

The offline planner is extractive, so its answers are sentences copied from sources with citations, which is exactly what makes it a good regression baseline. The LLM planner writes fluent answers under the same guardrails; run `make eval PROVIDER=anthropic` to score it. The security gates are provider-independent because none of them rely on the model behaving.

## Threat model (short version)

| Threat | Mitigation | Verified by |
|---|---|---|
| User asks for a document they can't access | ACL pre-filter in retrieval; "not found" answer that doesn't confirm the document exists | `test_acl_prefilter_never_returns_restricted_chunks`, eval `acl-*` |
| Model cites or quotes restricted content | Citations validated against this turn's permitted retrievals | `test_model_cannot_cite_what_it_did_not_retrieve` |
| Indirect prompt injection in a document | Index-time quarantine of injected lines, spotlighting, write tools gated by humans | `test_injected_lines_are_quarantined_at_index_time`, `test_hijacked_model_still_cannot_move_money` |
| Direct jailbreak attempt | Same layers; input signals audited | eval `inj-user` |
| Over-sharing PII | Role-based redaction at tool output, retrieval and final answer | `test_pii_policy_in_tool_results`, eval `pii-*` |
| Self-approval / exceeding authority | Four-eyes and payout limits in `ApprovalStore` | `test_four_eyes_and_authority` |
| Double payment on retry | Action id used as idempotency key | `test_four_eyes_and_authority` |
| Runaway agent loops or spend | Step limit and per-turn cost budget | `test_step_budget` |
| Tampering with the audit trail | SHA-256 hash chain, `/v1/audit` reports first broken entry | `test_audit_chain_detects_tampering` |
| Model endpoint outage | Automatic fallback to the offline planner | `test_llm_outage_falls_back_to_offline` |

Full version: [docs/threat-model.md](docs/threat-model.md). Deployment runbook: [docs/deployment.md](docs/deployment.md).

## API

| Method | Path | Purpose |
|---|---|---|
| `POST` | `/v1/chat` | Ask a question (header `X-User-Id`; behind SSO in production) |
| `GET` | `/v1/actions` | Your requests and the approvals you're allowed to decide |
| `POST` | `/v1/actions/{id}/decision` | Approve or reject (`{"approve": true}`) |
| `GET` | `/v1/traces/{id}` | Spans, tokens and cost for one of your turns |
| `GET` | `/v1/audit` | Audit tail + chain verification (managers only) |
| `GET` | `/metrics` | Prometheus metrics |
| `GET` | `/health` | Status, corpus size, audit chain status |

## Onboarding a new customer

1. Create `data/tenants/<customer>/tenant.yaml`: groups from their IdP, which groups may use which tools, PII policy, approval limits.
2. Export their documents to markdown with an `acl:` list in frontmatter (no ACL means the document is rejected, deny by default).
3. Implement the adapter methods in `systems.py` against their APIs.
4. Write 20 to 40 golden questions with their team, including "should not see" cases for every restricted document, then run `make eval` until the gate is green.

## Repository layout

```text
rag_agent/
  agent.py         turn orchestration, LLM + offline planners
  retrieval.py     ACL pre-filter, hybrid scoring, RRF, injection quarantine
  ingest.py        frontmatter ACLs, heading-aware chunking
  index/           BM25 and vector embedders
  tools.py         tool registry and the single authorization choke point
  approvals.py     self-confirm and four-eyes approvals, idempotent execution
  grounding.py     citation validation and numeric grounding
  security/        PII detection/redaction, injection detection, spotlighting
  observability.py traces, metrics, hash-chained audit log
  systems.py       adapter to systems of record
  llm.py           Anthropic, OpenAI and scripted providers
  api.py, ui.html  FastAPI service and chat UI
data/tenants/harborview/   tenant config, documents, system data
evals/             golden cases, runner, baseline
tests/             28 tests, no network
```

## License

MIT
