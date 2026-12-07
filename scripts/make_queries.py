"""Create labelled retrieval queries from the corpus (deterministic).

Types:  heading   - the section heading as a query (title text is NOT indexed, so no direct leakage)
        question  - heading wrapped in a natural question template
        keyword   - 3-4 distinctive body terms (typical keyword search); optimistic by construction
        faq       - headings that are genuine human-written questions
Relevance is section-level: every chunk of the same (document, section title) is a correct answer.
"""
import gzip, json, os, random, re, sys, collections
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__))); sys.path.insert(0, ROOT)
from agentrag.text import terms, STOP, stem, clean_head

P = [json.loads(l) for l in gzip.open(f"{ROOT}/data/passages.jsonl.gz", "rt")]
random.seed(7)
sections = collections.defaultdict(list)
for p in P: sections[(p["doc"], p["title"])].append(p["id"])
heads = collections.defaultdict(set)
for p in P: heads[clean_head(p["title"]).lower()].add(p["doc"])
GENERIC = {"overview", "introduction", "usage", "example", "examples", "notes", "summary", "instructions", "challenge", "assignment",
           "review", "resources", "next steps", "conclusion", "quiz", "tips", "limitations", "installation", "requirements", "setup",
           "getting started", "parameters", "reference", "references", "background", "details", "faq", "questions", "task", "exercise"}
def usable(h):
    hl = h.lower(); w = h.split()
    return (h and len(h) >= 3 and hl not in GENERIC and len(heads[hl]) < 3 and 1 <= len(w) <= 12 and re.search(r"[A-Za-z]{3}", h))

TEMPL = ["what is {h}", "how does {h} work", "explain {h}", "how do I use {h}", "{h} explained", "tell me about {h}", "what does {h} do"]
def question_for(h):
    if h.endswith("?"): return h
    if re.match(r"^(how|why|what|when|which|using|use|loading|training|creating|building|running|writing|install)", h, re.I):
        return ("how to " + h[0].lower() + h[1:]) if re.match(r"^(using|use|loading|training|creating|building|running|writing|install)", h, re.I) else h
    return random.choice(TEMPL).format(h=h)

# idf for keyword queries
from agentrag.lexical import LexicalIndex
ix = LexicalIndex(LexicalIndex.build([p["text"] for p in P]))
def keywords(p, n=4):
    hs = set(terms(clean_head(p["title"])))
    seen, cand = set(), []
    for w in re.findall(r"[A-Za-z][A-Za-z0-9\-]{3,}", p["text"]):
        t = stem(w.lower())
        if t in STOP or t in seen or t in hs or t not in ix.vocab: continue
        seen.add(t); cand.append((float(ix.idf[ix.vocab[t]]), w.lower()))
    cand.sort(reverse=True); return " ".join(w for _, w in cand[:n]) if len(cand) >= 3 else None

out = {"train": [], "val": [], "test": []}
by_split = collections.defaultdict(list)
for p in P: by_split[p["split"]].append(p)
LIM = {"train": None, "val": 500, "test": 700}
for split, ps in by_split.items():
    random.shuffle(ps); n = {"heading": 0, "question": 0, "keyword": 0}
    for p in ps:
        h = clean_head(p["title"]); gold = sections[(p["doc"], p["title"])]
        if usable(h):
            for typ in ("heading", "question"):
                if LIM[split] is None or n[typ] < LIM[split]:
                    q = h if typ == "heading" else question_for(h)
                    out[split].append({"qid": f"{typ}-{p['id']}", "text": q, "type": typ, "gold": gold, "passage": p["id"]}); n[typ] += 1
        if LIM[split] is None or n["keyword"] < LIM[split]:
            kw = keywords(p)
            if kw: out[split].append({"qid": f"keyword-{p['id']}", "text": kw, "type": "keyword", "gold": gold, "passage": p["id"]}); n["keyword"] += 1
for (d, t), ids in sections.items():
    h = t.split(" > ")[-1].strip()
    if h.endswith("?") and len(h.split()) >= 3:
        sp = P[ids[0]]["split"]; q = clean_head(t)
        out[sp].append({"qid": f"faq-{ids[0]}", "text": q, "type": "faq", "gold": ids, "passage": ids[0]})
for s, qs in out.items():
    json.dump(qs, open(f"{ROOT}/data/queries_{s}.json", "w"))
    print(s, len(qs), dict(collections.Counter(q["type"] for q in qs)))
