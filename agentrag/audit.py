"""Structured audit log: one JSON line per decision on stdout (Vercel log drains / any SIEM). Never contains the raw query."""
import json, sys, time, uuid
from .privacy import pseudonym

def new_request_id(): return uuid.uuid4().hex[:16]

def audit(event, **fields):
    rec = {"ts": round(time.time(), 3), "event": event, **fields}
    sys.stdout.write(json.dumps(rec, separators=(",", ":"), default=str) + "\n"); sys.stdout.flush()
    return rec

def log_decision(request_id, query_redacted, pii_counts, decision, model_version, extra=None):
    return audit("decision", request_id=request_id, q_hash=pseudonym(query_redacted), q_len=len(query_redacted), pii=pii_counts,
                 tool=decision.get("tool"), state=decision.get("state"), abstained=decision.get("abstained"),
                 latency_ms=decision.get("latency_ms"), model=model_version, **(extra or {}))
