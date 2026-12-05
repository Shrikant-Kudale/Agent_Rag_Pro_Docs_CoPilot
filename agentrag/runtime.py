"""Production runtime: integrity-checked model load -> privacy -> RL policy -> retrieval -> (optional) grounded generation -> audit."""
import gzip, hashlib, json, os, re, time
import numpy as np
from . import __version__
from .engine import Engine, TOPK
from .router import Router
from .policy import Policy, raw_features, TOOLS
from .privacy import redact
from .audit import log_decision, new_request_id
from .glossary import looks_german, translate_query
from .text import terms
from . import llm, live

MODEL_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "model")
_SENT = re.compile(r"(?<=[.!?])\s+")


class IntegrityError(RuntimeError): pass


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""): h.update(b)
    return h.hexdigest()


def verify_manifest(model_dir=MODEL_DIR):
    """Refuse to serve if any model artefact differs from the SHA-256 recorded at build time (supply-chain / tamper protection)."""
    m = json.load(open(os.path.join(model_dir, "MANIFEST.json")))
    for name, want in m["files"].items():
        if sha256(os.path.join(model_dir, name)) != want: raise IntegrityError(f"integrity check failed for {name}")
    return m


class Service:
    def __init__(self, model_dir=MODEL_DIR, verify=True):
        t0 = time.time(); self.manifest = verify_manifest(model_dir) if verify else {}
        self.P = [json.loads(l) for l in gzip.open(os.path.join(model_dir, "passages.jsonl.gz"), "rt")]
        self.E = Engine(model_dir, self.P)
        self.R = Router(dict(np.load(os.path.join(model_dir, "router.npz"), allow_pickle=False)))
        self.pol = Policy.load(os.path.join(model_dir, "policy.json"))
        self.version = f"{__version__}+{self.manifest.get('fingerprint', 'unverified')[:12]}"; self.load_s = time.time() - t0
        self.stats = {"requests": 0, "abstained": 0, "tool": {t: 0 for t in TOOLS}, "llm_used": 0, "llm_fallback": 0, "lat_ms": []}

    # ---------------------------------------------------------------- helpers
    def _extract(self, query, passages, n=2):
        qt = set(terms(query)); cands = []
        for pi, p in enumerate(passages[:3]):
            for s in _SENT.split(p["text"]):
                st = set(terms(s))
                if len(s.split()) < 6 or not st: continue
                cands.append((len(qt & st) / (len(qt) + 1e-9) + 0.1 * (3 - pi) / 3, pi, s.strip()))
        cands.sort(key=lambda c: -c[0]); pick = sorted(cands[:n], key=lambda c: (c[1]))
        return " ".join(f"{s} [{pi + 1}]" for _, pi, s in pick) if pick else ""

    def _public(self, pid, rank):
        p = self.P[pid]; lic = self.manifest.get("licenses", {}).get(p["repo"], "see NOTICE")
        return {"rank": rank, "id": pid, "title": p["title"], "text": p["text"], "url": p["url"], "repo": p["repo"], "topic": p["topic"], "license": lic}

    # ---------------------------------------------------------------- main entry
    def search(self, query, k=5, tool=None, use_llm=False, use_live=False, request_id=None):
        t0 = time.perf_counter(); rid = request_id or new_request_id()
        q_red, pii = redact(query.strip()[:500]); q_red = q_red or query[:0]
        q_eff, translated = q_red, None
        if looks_german(q_red): q_eff = translate_query(q_red); translated = q_eff
        ctx = self.E.context(q_eff); feats = raw_features(self.E, self.R, ctx)
        act, state, qvals = self.pol.act(feats)
        if tool: act = tool if tool in TOOLS else act                # explicit override (operators / evaluation)
        ids = [] if act == "ABSTAIN" else self.E.run(ctx, act)[0][:k]
        results = [self._public(i, r + 1) for r, i in enumerate(ids)]
        out = {"request_id": rid, "model": self.version, "query_redacted": q_red, "pii_redacted": pii, "translated_query": translated,
               "decision": {"tool": act, "state": int(state), "q_values": dict(zip(TOOLS, np.round(qvals, 3).tolist())), "abstained": act == "ABSTAIN",
                            "signals": {k_: round(float(v), 4) for k_, v in feats.items()}},
               "results": results, "answer": None, "answer_source": None, "live": []}
        if act == "ABSTAIN":
            out["answer"] = "This looks outside the indexed machine-learning documentation, so no answer is given."; out["answer_source"] = "abstain"
        else:
            if use_live and live.allowed_urls():
                out["live"] = live.live_search(q_eff, lambda t: float(self.E.lex.idf[self.E.lex.vocab[t]]) if t in self.E.lex.vocab else 1.0)
            if use_llm and llm.configured():
                try:
                    raw = llm.generate(q_red, results[:4]); ok, why = llm.grounded(raw, results[:4])
                    if ok: out["answer"], out["answer_source"] = raw, "llm"; self.stats["llm_used"] += 1
                    else: out["llm_rejected"] = why; self.stats["llm_fallback"] += 1
                except Exception as e: out["llm_error"] = type(e).__name__; self.stats["llm_fallback"] += 1
            if out["answer"] is None: out["answer"], out["answer_source"] = self._extract(q_eff, results), "extractive"
        lat = (time.perf_counter() - t0) * 1000; out["decision"]["latency_ms"] = round(lat, 2)
        s = self.stats; s["requests"] += 1; s["abstained"] += act == "ABSTAIN"; s["tool"][act] += 1; s["lat_ms"] = (s["lat_ms"] + [lat])[-500:]
        log_decision(rid, q_red, pii, out["decision"], self.version, {"llm": out["answer_source"] == "llm", "live_hits": len(out["live"])})
        return out

    def metrics(self):
        s = self.stats; l = sorted(s["lat_ms"])
        pct = lambda p: round(l[min(len(l) - 1, int(p * len(l)))], 2) if l else None
        return {"requests": s["requests"], "abstained": s["abstained"], "tool_usage": s["tool"], "llm_used": s["llm_used"], "llm_fallback": s["llm_fallback"],
                "latency_ms_p50": pct(0.5), "latency_ms_p95": pct(0.95), "cold_start_load_s": round(self.load_s, 2), "scope": "per warm serverless instance"}
