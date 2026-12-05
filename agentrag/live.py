"""Opt-in LIVE retrieval: fetch fresh documentation pages from an operator-controlled HTTPS allow-list at query time and rank their
chunks with the same BM25 statistics. Disabled unless LIVE_SOURCES is set (comma-separated URLs). Fetching is injectable for tests."""
import os, re, time, urllib.parse, urllib.request
from .text import terms

_CACHE = {}

def allowed_urls():
    return [u.strip() for u in os.environ.get("LIVE_SOURCES", "").split(",") if u.strip().startswith("https://")]

def _get(url, timeout=6, max_bytes=400_000):
    req = urllib.request.Request(url, headers={"User-Agent": "agentrag-pro/2 (+live-retrieval)"})
    with urllib.request.urlopen(req, timeout=timeout) as r: return r.read(max_bytes).decode("utf-8", "replace")

def chunks(text, lo=40, hi=160):
    text = re.sub(r"<script.*?</script>|<style.*?</style>|<[^>]+>", " ", text, flags=re.S)
    out, cur = [], []
    for para in re.split(r"\n\s*\n", text):
        w = para.split()
        if len(w) < 6: continue
        cur += w
        if len(cur) >= lo: out.append(" ".join(cur[:hi])); cur = []
    if len(cur) >= 20: out.append(" ".join(cur))
    return out

def live_search(query, lex_idf, fetch=_get, ttl=900, k=3):
    """lex_idf: callable term->idf. Returns [{'text','url','score','live':True}]. Only allow-listed https URLs are ever contacted."""
    qt = set(terms(query)); res = []
    for url in allowed_urls():
        host = urllib.parse.urlparse(url).hostname
        hit = _CACHE.get(url)
        if not hit or time.time() - hit[0] > ttl:
            try: hit = (time.time(), chunks(fetch(url)))
            except Exception: continue
            _CACHE[url] = hit
        for c in hit[1]:
            ct = set(terms(c)); common = qt & ct
            if common: res.append({"text": c, "url": url, "host": host, "score": float(sum(lex_idf(t) for t in common)), "live": True})
    res.sort(key=lambda r: -r["score"]); return res[:k]
