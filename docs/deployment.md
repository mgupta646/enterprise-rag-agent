# Deployment runbook

## Topology

```mermaid
flowchart LR
    subgraph Customer network
        B[Browser] --> P[SSO reverse proxy<br/>oauth2-proxy / ALB+OIDC]
        P -->|verified identity header| A[rag-agent container]
        A --> KB[(tenant docs<br/>read-only volume)]
        A --> ST[(state volume<br/>audit + traces)]
        A --> SYS[Policy admin / Claims / Ticketing APIs]
        A -. optional .-> GW[LLM gateway]
        PR[Prometheus] -->|/metrics| A
    end
    GW -. redacted, spotlighted context .-> M[(Model endpoint)]
```

## Steps

1. **Identity.** Put the service behind the customer's SSO proxy. Configure the proxy to strip any client-supplied identity header and inject the verified one. Change `current_user` in `api.py` to read that header and map IdP groups to tenant groups.
2. **Config.** Create `tenant.yaml` with the customer's groups, tool entitlements, PII policy, internal email domains and approval limits. Have their security lead review it; it is the whole authorization model in one file.
3. **Documents.** Export to markdown with frontmatter (`id`, `title`, `acl`, `owner`, `updated`). Documents without `acl` fail ingestion.
4. **Systems.** Implement the `CustomerSystems` methods against their APIs with a service account scoped to read plus the specific write endpoints you need.
5. **Model.** Start with `RAG_PROVIDER=offline` for the security review, then point `ANTHROPIC_BASE_URL` or `OPENAI_BASE_URL` at their approved gateway.
6. **Evals.** Write golden cases with their team, especially negative cases for every restricted document. The gate must be green before go-live and on every config change.
7. **Run.** `docker compose up -d`. Docs mount read-only, state goes to a named volume, root FS is read-only, process runs as UID 10001.

## Go-live checklist

- [ ] Identity header cannot be set by the client
- [ ] `tenant.yaml` reviewed and signed off by the customer's security owner
- [ ] Every restricted document has at least one "must not see" eval case
- [ ] Eval gate green with the production model
- [ ] Audit log shipped to WORM storage; `/health` shows `audit_chain_ok: true`
- [ ] Alerts on `rag_llm_fallback_total`, `rag_injection_quarantined_total`, 5xx rate and p95 latency
- [ ] Approval owners know where their queue is

## Day-2 operations

| Signal | Likely cause | Action |
|---|---|---|
| `rag_llm_fallback_total` rising | Gateway or model outage | Answers continue in offline mode; check gateway |
| `rag_injection_quarantined_total` jump | New or changed document with injected text | Find the chunk in `audit.jsonl` (`startup.quarantined_chunks`), notify document owner |
| Users report "couldn't find" for known content | Missing ACL group mapping or new IdP group | Compare user groups to the document's `acl` |
| `chain_ok: false` | Audit file modified | Incident: compare with WORM copy |
