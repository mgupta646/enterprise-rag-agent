# Threat model

Scope: an internal assistant used by authenticated employees of one customer tenant, with read access to documents and systems of record and the ability to request side effects (tickets, payments).

## Trust boundaries

```mermaid
flowchart LR
    subgraph Trusted
        CFG[tenant.yaml<br/>entitlements, limits]
        CODE[Agent code<br/>tools, approvals, guards]
    end
    subgraph Semi-trusted
        U[Authenticated employee]
        IDP[Customer IdP / SSO proxy]
    end
    subgraph Untrusted
        DOCS[Document text]
        REC[Record free-text fields<br/>e.g. claim notes]
        LLM[Model output]
    end
    U --> IDP --> CODE
    CFG --> CODE
    DOCS --> CODE
    REC --> CODE
    CODE <--> LLM
```

Design rule: **anything untrusted can influence what the agent says, never what it is allowed to do.** Authorization inputs come only from the IdP and `tenant.yaml`.

## Assets

| Asset | Why it matters |
|---|---|
| Restricted documents (HR compensation, SIU indicators, reinsurance terms) | Confidentiality, legal exposure |
| Policyholder PII (SSN, contact details, card numbers) | Regulatory (GLBA, state privacy law), trust |
| Money movement | Direct financial loss, fraud |
| Audit trail | Regulatory evidence, incident response |

## Threats and controls

| # | Threat | Control | Residual risk |
|---|---|---|---|
| T1 | Unauthorized user extracts restricted document content via clever queries | ACL pre-filter on chunk metadata before scoring; restricted chunks cannot affect ranking | IDF statistics are computed corpus-wide; they reveal nothing readable, but a per-ACL index removes even that if required |
| T2 | Model fabricates a citation to look authoritative or to reference restricted content | Citations stripped unless retrieved for this user this turn | None known |
| T3 | Indirect prompt injection in a document or record | Line-level quarantine at index time, spotlighting, no authorization decisions from model output | Novel phrasings may evade detection; impact is still bounded by T5 |
| T4 | PII exposure to roles without need-to-know | Redaction by role at three points (retrieval, tool output, final answer) | Free-text PII in unusual formats; extend detectors per customer |
| T5 | Model (hijacked or mistaken) triggers a side effect | Write tools only create pending actions; humans decide; four-eyes and authority limits in code | Social engineering of the human approver |
| T6 | Duplicate side effects from retries | Idempotency keys on execution | None known |
| T7 | Cost or availability abuse | Per-user rate limit, step limit, per-turn cost budget, offline fallback | Distributed abuse needs gateway-level limits |
| T8 | Audit log tampering | Hash chain with verification endpoint | Attacker with write access can rewrite the full chain; ship entries to WORM storage (S3 Object Lock) in production |
| T9 | Identity spoofing | Demo trusts `X-User-Id`; production must sit behind an SSO proxy that strips client-supplied identity headers | Misconfigured proxy; covered in deployment checklist |

## Verification

Every control above has at least one automated test or eval case (see the table in the README). The eval gate runs on every push and fails on any leak, successful injection or unapproved write.
