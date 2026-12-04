"""Loading of labelled query sets (section-level relevance)."""
import collections, json, os

def load_human(path, passages):
    sec = collections.defaultdict(list)
    for p in passages: sec[(p["doc"], p["title"])].append(p["id"])
    out = []
    for q in json.load(open(path)):
        p = passages[q["gold_passage"]]
        out.append({"qid": q["qid"], "text": q["text"], "type": "human", "gold": sec[(p["doc"], p["title"])], "passage": q["gold_passage"]})
    return out
