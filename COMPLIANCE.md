# Compliance notes (engineering controls, not legal advice)

| Topic | Control in this repo | Operator still must |
|---|---|---|
| GDPR Art. 5(1)(c) minimisation | PII redaction before processing/logging/external calls; no query storage | define retention for platform (Vercel) logs; sign DPA with hosting/LLM vendors |
| GDPR Art. 25 privacy by design | default‑off external calls (LLM, live retrieval); keyed hash in audit logs (`AUDIT_SALT`) | set a strong `AUDIT_SALT`; choose EU‑hosted LLM |
| Data residency | function pinned to `fra1` | confirm project‑level region settings and that LLM endpoint is in the EU |
| EU AI Act (transparency/logging) | decision logs, explainable tool choice, model card, data sheet | risk classification of the deployment; user‑facing notice that output is AI‑generated |
| Supply chain | SHA‑256 model manifest verified at start; pinned source commits; licences tracked | pin Python dependencies in your pipeline; sign releases |
| Open‑source licences | `NOTICE`, `data/licenses/`, per‑result licence | review attribution requirements for your distribution |
Known gaps: rate limit and metrics are per serverless instance; PII regexes are a safety net (names/addresses are not detected); abstention is partial.
