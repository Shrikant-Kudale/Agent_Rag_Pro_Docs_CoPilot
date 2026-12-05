"""Framework-free WSGI app (works on Vercel's Python runtime, gunicorn, uvicorn --interface wsgi, or the dev server)."""
import hmac, json, os, time
from collections import defaultdict, deque
from .runtime import Service, IntegrityError
from .audit import audit, new_request_id

_svc = None; _err = None
MAX_BODY = 4096
RATE = int(os.environ.get("RATE_LIMIT_PER_MIN", "60")); _hits = defaultdict(deque)
OPENAPI = {"openapi": "3.0.3", "info": {"title": "AgentRAG-Pro", "version": "2.0.0", "description": "Policy-routed retrieval over open ML documentation with abstention, audit and integrity checks."},
 "paths": {"/api/search": {"post": {"summary": "Search / answer", "requestBody": {"required": True, "content": {"application/json": {"schema": {"type": "object", "required": ["query"],
   "properties": {"query": {"type": "string", "maxLength": 500}, "k": {"type": "integer", "minimum": 1, "maximum": 10}, "llm": {"type": "boolean"}, "live": {"type": "boolean"}}}}}}, "responses": {"200": {"description": "ok"}}}},
  "/api/health": {"get": {"summary": "Liveness", "responses": {"200": {"description": "ok"}}}}, "/api/ready": {"get": {"summary": "Readiness (model integrity verified)", "responses": {"200": {"description": "ready"}, "503": {"description": "not ready"}}}},
  "/api/metrics": {"get": {"summary": "JSON or Prometheus (?format=prometheus) metrics of this instance", "responses": {"200": {"description": "ok"}}}}, "/api/model": {"get": {"summary": "Model card data: version, manifest, held-out results", "responses": {"200": {"description": "ok"}}}}}}


def service():
    global _svc, _err
    if _svc is None and _err is None:
        try: _svc = Service()
        except Exception as e: _err = e; audit("startup_failure", error=type(e).__name__, detail=str(e)[:200])
    return _svc


def _keys(): return [k.strip() for k in os.environ.get("API_KEYS", "").split(",") if k.strip()]

def _authorized(environ):
    keys = _keys()
    if not keys: return True, "anonymous"
    tok = environ.get("HTTP_X_API_KEY") or environ.get("HTTP_AUTHORIZATION", "").removeprefix("Bearer ").strip()
    ok = any(hmac.compare_digest(tok, k) for k in keys)
    return ok, (tok[:4] + "…" if ok else "invalid")

def _rate_ok(ident):
    now = time.time(); dq = _hits[ident]
    while dq and now - dq[0] > 60: dq.popleft()
    if len(dq) >= RATE: return False
    dq.append(now); return True

SEC = [("X-Content-Type-Options", "nosniff"), ("X-Frame-Options", "DENY"), ("Referrer-Policy", "no-referrer"), ("Cache-Control", "no-store"),
       ("Content-Security-Policy", "default-src 'none'"), ("Strict-Transport-Security", "max-age=63072000; includeSubDomains")]

def _resp(start, code, body, ctype="application/json; charset=utf-8", extra=()):
    data = body if isinstance(body, bytes) else (body if isinstance(body, str) else json.dumps(body, ensure_ascii=False)).encode()
    start(f"{code} {'OK' if code == 200 else 'ERR'}", [("Content-Type", ctype), ("Content-Length", str(len(data))), *SEC, *extra]); return [data]

def prometheus(m):
    lines = [f"agentrag_requests_total {m['requests']}", f"agentrag_abstained_total {m['abstained']}", f"agentrag_llm_used_total {m['llm_used']}", f"agentrag_llm_fallback_total {m['llm_fallback']}"]
    lines += [f'agentrag_tool_total{{tool="{t}"}} {n}' for t, n in m["tool_usage"].items()]
    for q, key in (("0.5", "latency_ms_p50"), ("0.95", "latency_ms_p95")):
        if m[key] is not None: lines.append(f'agentrag_latency_ms{{quantile="{q}"}} {m[key]}')
    return "\n".join(lines) + "\n"


def app(environ, start):
    path = environ.get("PATH_INFO", "/").rstrip("/") or "/"; method = environ["REQUEST_METHOD"]; rid = new_request_id()
    if path.startswith("/api/index"): path = "/api/" + path[len("/api/index"):].lstrip("/") if len(path) > len("/api/index") else "/api"
    if path == "/api/health": return _resp(start, 200, {"status": "ok"})
    svc = service()
    if path == "/api/ready":
        return _resp(start, 200, {"status": "ready", "model": svc.version, "load_s": round(svc.load_s, 2)}) if svc else _resp(start, 503, {"status": "not_ready", "reason": type(_err).__name__})
    if path == "/api/openapi.json": return _resp(start, 200, OPENAPI)
    if svc is None: return _resp(start, 503, {"error": "model unavailable", "reason": type(_err).__name__, "request_id": rid})
    if path == "/api/metrics":
        m = svc.metrics()
        if "format=prometheus" in environ.get("QUERY_STRING", ""): return _resp(start, 200, prometheus(m), "text/plain; version=0.0.4")
        return _resp(start, 200, m)
    if path == "/api/model":
        res = os.path.join(os.path.dirname(__file__), "model", "eval_results.json")
        return _resp(start, 200, {"model": svc.version, "manifest": {k: svc.manifest.get(k) for k in ("version", "fingerprint", "files", "licenses", "corpus")},
                                  "heldout_results": json.load(open(res)) if os.path.exists(res) else None})
    if path == "/api/search" and method == "POST":
        ok, ident = _authorized(environ)
        if not ok: audit("auth_denied", request_id=rid); return _resp(start, 401, {"error": "invalid or missing API key", "request_id": rid})
        if not _rate_ok(ident + "|" + environ.get("HTTP_X_FORWARDED_FOR", environ.get("REMOTE_ADDR", "?")).split(",")[0]):
            return _resp(start, 429, {"error": "rate limit", "request_id": rid}, extra=[("Retry-After", "30")])
        try:
            n = int(environ.get("CONTENT_LENGTH") or 0)
            if n > MAX_BODY: return _resp(start, 413, {"error": "body too large"})
            body = json.loads(environ["wsgi.input"].read(n) or b"{}"); q = body.get("query")
            if not isinstance(q, str) or not q.strip(): return _resp(start, 400, {"error": "query (non-empty string) required", "request_id": rid})
            k = max(1, min(10, int(body.get("k", 5))))
        except (ValueError, TypeError): return _resp(start, 400, {"error": "invalid JSON", "request_id": rid})
        return _resp(start, 200, svc.search(q, k=k, use_llm=bool(body.get("llm")), use_live=bool(body.get("live")), request_id=rid), extra=[("X-Request-Id", rid)])
    return _resp(start, 404, {"error": "not found"})
