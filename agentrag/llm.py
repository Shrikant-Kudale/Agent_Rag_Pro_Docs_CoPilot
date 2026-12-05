"""Optional generation via ANY OpenAI-compatible chat endpoint (EU-hosted Mistral, Aleph Alpha, self-hosted vLLM / Ollama ...).
Configured by env: LLM_BASE_URL, LLM_API_KEY, LLM_MODEL. A groundedness gate checks every sentence; failure -> extractive fallback."""
import json, os, re, urllib.request
from .text import terms

SYSTEM = ("You answer questions about machine learning using ONLY the numbered context passages. Cite passage numbers like [1] after each sentence. "
          "If the context does not contain the answer, reply exactly: INSUFFICIENT_CONTEXT. Be concise (max 5 sentences).")

def configured(): return bool(os.environ.get("LLM_BASE_URL") and os.environ.get("LLM_MODEL"))

def _post(url, body, headers, timeout):
    req = urllib.request.Request(url, data=json.dumps(body).encode(), headers=headers, method="POST")
    with urllib.request.urlopen(req, timeout=timeout) as r: return json.loads(r.read())

def generate(question, passages, post=_post, timeout=20):
    """passages: list of {'text','title'}; returns raw model text. `post` is injectable for tests."""
    ctx = "\n\n".join(f"[{i+1}] {p['title']}\n{p['text']}" for i, p in enumerate(passages))
    body = {"model": os.environ["LLM_MODEL"], "temperature": 0, "max_tokens": 350,
            "messages": [{"role": "system", "content": SYSTEM}, {"role": "user", "content": f"Context:\n{ctx}\n\nQuestion: {question}"}]}
    h = {"Content-Type": "application/json"}
    if os.environ.get("LLM_API_KEY"): h["Authorization"] = "Bearer " + os.environ["LLM_API_KEY"]
    r = post(os.environ["LLM_BASE_URL"].rstrip("/") + "/chat/completions", body, h, timeout)
    return r["choices"][0]["message"]["content"].strip()

_SENT = re.compile(r"(?<=[.!?])\s+")
_CITE = re.compile(r"\[(\d+)\]")

def grounded(answer, passages, min_support=0.6):
    """Every sentence must (a) cite a valid passage and (b) have >= min_support of its content terms in the cited passages."""
    if not answer or "INSUFFICIENT_CONTEXT" in answer: return False, "model reported insufficient context"
    sents = [s for s in _SENT.split(answer) if s.strip()]
    if not sents: return False, "empty"
    for s in sents:
        cites = [int(c) for c in _CITE.findall(s)]
        if not cites or any(c < 1 or c > len(passages) for c in cites): return False, "sentence without valid citation"
        body = set(terms(_CITE.sub("", s)))
        if not body: continue
        support = set(); [support.update(terms(passages[c - 1]["text"])) for c in cites]
        if len(body & support) / len(body) < min_support: return False, "unsupported sentence"
    return True, "ok"
