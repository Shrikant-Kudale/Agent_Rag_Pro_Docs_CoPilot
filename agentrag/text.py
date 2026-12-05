"""Deterministic text processing shared by training, evaluation and serving (numpy-only)."""
import re

STOP = frozenset("""a an the is are was were be been being of to in on for and or with by as at that this it its these those
how what why which who whom when where do does did can could should would will may might i my me we you your from into than then so such
use used using about there their they them our not no yes if but also just more most other some any each per via vs etc eg ie get gets
""".split())

_TOK = re.compile(r"[a-z0-9]+(?:[-_.][a-z0-9]+)*")

def stem(w):
    """Light, deterministic suffix stripper (no external data)."""
    n = len(w)
    if n <= 4 or not w.isalpha():
        return w
    for suf, rep, minlen in (("ization", "ize", 7), ("isation", "ise", 7), ("ational", "ate", 7), ("fulness", "ful", 8),
                             ("ically", "ic", 7), ("ities", "ity", 6), ("ments", "ment", 7), ("ingly", "", 7), ("ation", "ate", 6),
                             ("ing", "", 5), ("ies", "y", 5), ("ied", "y", 5), ("ers", "er", 5), ("ed", "", 5),
                             ("ly", "", 5), ("es", "", 5), ("s", "", 5)):
        if w.endswith(suf) and n >= minlen:
            if suf == "s" and (w.endswith("ss") or w.endswith("us") or w.endswith("is")):
                continue
            return w[: n - len(suf)] + rep
    return w

def terms(text):
    """Stemmed, stop-word-filtered terms. Compound tokens (q-learning, nn.linear) also yield their parts."""
    out = []
    for tok in _TOK.findall(text.lower()):
        if re.search(r"[-_.]", tok):
            parts = [p for p in re.split(r"[-_.]", tok) if p]
            if len(tok) > 3: out.append(tok)
            out.extend(stem(p) for p in parts if p not in STOP and len(p) > 1)
        elif tok not in STOP and (len(tok) > 1 or tok.isdigit()):
            out.append(stem(tok))
    return out

def with_bigrams(ts):
    return ts + [ts[i] + "_" + ts[i + 1] for i in range(len(ts) - 1)]


def clean_head(t):
    """Normalise a heading: drop anchors, emoji, numbering."""
    t = t.split(" > ")[-1]
    t = re.sub(r"\[\[.*?\]\]|\{.*?\}|[\U00010000-\U0010ffff]|[☀-➿]", "", t)
    t = re.sub(r"^\s*\d+[.)]\s*|^Step \d+\s*[-:]\s*", "", t).strip(" :-")
    return t


USE_ANCESTOR_CONTEXT = False   # tested on validation queries: adding ancestor headings lowered BM25 nDCG@10 0.446 -> 0.436


def index_text(p):
    """Text that is indexed for a passage. Optional contextual header (ancestor headings, never the leaf heading)
    was evaluated and rejected on the validation split, so by default this is just the body."""
    if not USE_ANCESTOR_CONTEXT:
        return p["text"]
    parts = [clean_head(x) for x in p["title"].split(" > ")[:-1]]
    return (" ".join(x for x in parts if x) + ". " + p["text"]) if any(parts) else p["text"]
