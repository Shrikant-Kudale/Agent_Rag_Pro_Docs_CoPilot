import io, json, os, shutil, sys, tempfile
import pytest
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__))); sys.path.insert(0, ROOT)
from agentrag import privacy, llm, live, glossary
from agentrag.runtime import Service, verify_manifest, IntegrityError, MODEL_DIR
from agentrag import web


def call(method, path, body=None, headers=None):
    raw = json.dumps(body).encode() if body is not None else b""
    env = {"REQUEST_METHOD": method, "PATH_INFO": path, "QUERY_STRING": "", "wsgi.input": io.BytesIO(raw), "CONTENT_LENGTH": str(len(raw))}; env.update(headers or {})
    out = {}
    def sr(status, hdrs): out["status"] = int(status.split()[0]); out["headers"] = dict(hdrs)
    data = b"".join(web.app(env, sr)); out["body"] = data.decode(); return out


# ---------------------------------------------------------------- privacy
def test_pii_redaction():
    t, c = privacy.redact("mail max.mustermann@example.de, IBAN DE89 3704 0044 0532 0130 00, call +49 170 1234567, ip 10.0.0.1")
    assert "example.de" not in t and "0532" not in t and "1234567" not in t and "10.0.0.1" not in t
    assert {"EMAIL", "IBAN", "PHONE", "IP"} <= set(c)

def test_pii_leaves_normal_text():
    t, c = privacy.redact("How does LoRA reduce trainable parameters in 2024?"); assert t.startswith("How does LoRA") and not c

def test_pseudonym_is_keyed_and_stable():
    assert privacy.pseudonym("x", "a") == privacy.pseudonym("x", "a") != privacy.pseudonym("x", "b")


# ---------------------------------------------------------------- integrity
def test_manifest_ok(): assert verify_manifest()["files"]

def test_tampering_detected(tmp_path):
    d = tmp_path / "model"; shutil.copytree(MODEL_DIR, d)
    with open(d / "policy.json", "a") as f: f.write(" ")
    with pytest.raises(IntegrityError): verify_manifest(str(d))


# ---------------------------------------------------------------- service behaviour
@pytest.fixture(scope="module")
def svc(): return Service()

def test_in_domain_query_answers(svc):
    r = svc.search("How do I fine-tune a model with LoRA?", tool="BM25"); assert r["results"] and r["answer_source"] == "extractive" and __import__("re").search(r"\[\d\]", r["answer"])
    assert all(x["license"] and x["url"].startswith("https://github.com/") for x in r["results"])

def test_forced_abstain(svc):
    r = svc.search("anything", tool="ABSTAIN"); assert r["decision"]["abstained"] and not r["results"]

def test_pii_never_reaches_output_or_logs(svc, capsys):
    r = svc.search("my email is jane@corp.eu how to use pipeline"); out = capsys.readouterr().out
    assert "jane@corp.eu" not in json.dumps(r) and "jane@corp.eu" not in out and r["pii_redacted"]["EMAIL"] == 1

def test_german_query_translated(svc):
    r = svc.search("Wie funktioniert die Quantisierung von Sprachmodellen?", tool="BM25"); assert r["translated_query"] and "quantization" in r["translated_query"]

def test_policy_decision_exposes_qvalues(svc):
    d = svc.search("what is a learning rate scheduler")["decision"]; assert set(d["q_values"]) == {"BM25", "DENSE", "HYBRID", "RERANK", "PRF_RERANK", "ABSTAIN"}


# ---------------------------------------------------------------- LLM + groundedness gate (mocked endpoint)
PASS = [{"title": "LoRA", "text": "LoRA reduces the number of trainable parameters by injecting low-rank adapter matrices into the model."}]

def test_grounded_accepts_supported_answer():
    assert llm.grounded("LoRA injects low-rank adapter matrices to reduce trainable parameters [1].", PASS)[0]

def test_grounded_rejects_uncited_or_unsupported():
    assert not llm.grounded("LoRA was invented in Berlin in 1999.", PASS)[0]
    assert not llm.grounded("Quantum entanglement powers GPUs [1].", PASS)[0]
    assert not llm.grounded("INSUFFICIENT_CONTEXT", PASS)[0]

def test_llm_failure_falls_back_to_extractive(svc, monkeypatch):
    monkeypatch.setenv("LLM_BASE_URL", "https://llm.invalid/v1"); monkeypatch.setenv("LLM_MODEL", "m")
    monkeypatch.setattr(llm, "_post", lambda *a, **k: (_ for _ in ()).throw(TimeoutError()))
    monkeypatch.setattr(llm, "generate", lambda q, p, **k: (_ for _ in ()).throw(TimeoutError()))
    r = svc.search("How do I fine-tune a model with LoRA?", tool="BM25", use_llm=True); assert r["answer_source"] == "extractive" and r["llm_error"] == "TimeoutError"

def test_llm_hallucination_rejected(svc, monkeypatch):
    monkeypatch.setenv("LLM_BASE_URL", "https://llm.invalid/v1"); monkeypatch.setenv("LLM_MODEL", "m")
    monkeypatch.setattr(llm, "generate", lambda q, p, **k: "The moon is made of cheese [1].")
    r = svc.search("How do I fine-tune a model with LoRA?", tool="BM25", use_llm=True); assert r["answer_source"] == "extractive" and "llm_rejected" in r


# ---------------------------------------------------------------- live retrieval (mocked fetch; real network is never touched)
def test_live_only_contacts_allowlist(monkeypatch):
    monkeypatch.setenv("LIVE_SOURCES", "https://docs.example.eu/page,http://insecure.example/x")
    calls = []
    def fetch(url): calls.append(url); return "<p>" + "LoRA adapters reduce memory for fine tuning large language models efficiently. " * 8 + "</p>"
    live._CACHE.clear(); res = live.live_search("LoRA fine tuning memory", lambda t: 1.0, fetch=fetch)
    assert calls == ["https://docs.example.eu/page"] and res and res[0]["live"]

def test_live_disabled_by_default(monkeypatch):
    monkeypatch.delenv("LIVE_SOURCES", raising=False); assert live.allowed_urls() == []


# ---------------------------------------------------------------- HTTP layer
def test_health_ready_openapi():
    assert call("GET", "/api/health")["status"] == 200 and call("GET", "/api/ready")["status"] == 200
    assert json.loads(call("GET", "/api/openapi.json")["body"])["openapi"].startswith("3.")

def test_search_endpoint_and_security_headers():
    r = call("POST", "/api/search", {"query": "what is gradient descent", "k": 3}); b = json.loads(r["body"])
    assert r["status"] == 200 and len(b["results"]) <= 3 and r["headers"]["X-Content-Type-Options"] == "nosniff" and "X-Request-Id" in r["headers"]

def test_bad_requests():
    assert call("POST", "/api/search", {})["status"] == 400 and call("POST", "/api/search", {"query": 5})["status"] == 400 and call("GET", "/api/zzz")["status"] == 404

def test_api_key_enforced(monkeypatch):
    monkeypatch.setenv("API_KEYS", "k-123")
    assert call("POST", "/api/search", {"query": "x"})["status"] == 401
    assert call("POST", "/api/search", {"query": "gradient descent"}, {"HTTP_X_API_KEY": "k-123"})["status"] == 200

def test_rate_limit(monkeypatch):
    monkeypatch.setattr(web, "RATE", 2); web._hits.clear()
    codes = [call("POST", "/api/search", {"query": "lora"}, {"HTTP_X_FORWARDED_FOR": "9.9.9.9"})["status"] for _ in range(4)]; assert codes[-1] == 429

def test_prometheus_format():
    web._hits.clear(); call("POST", "/api/search", {"query": "lora"})
    env = {"REQUEST_METHOD": "GET", "PATH_INFO": "/api/metrics", "QUERY_STRING": "format=prometheus", "wsgi.input": io.BytesIO(b"")}; out = {}
    body = b"".join(web.app(env, lambda s, h: out.update(s=s))).decode(); assert "agentrag_requests_total" in body


# ---------------------------------------------------------------- glossary
def test_glossary(): assert glossary.translate_query("Was ist Überanpassung?") == "what overfitting"


# ---------------------------------------------------------------- evaluation gate (fails CI if a retrain regresses)
def test_eval_gate():
    r = json.load(open(os.path.join(ROOT, "eval", "results.json")))
    assert r["test_question"]["metrics"]["POLICY"]["nDCG"][0] >= 0.42
    assert r["author_82"]["metrics"]["POLICY"]["nDCG"][0] >= 0.55
    assert r["test_question"]["abstain_rate"] <= 0.05          # false-abstain budget on in-domain queries
