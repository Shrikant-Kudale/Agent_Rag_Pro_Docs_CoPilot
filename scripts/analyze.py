"""Extra held-out analyses: paired bootstrap tests, per-topic and per-length breakdowns, gold-rank histogram. python scripts/analyze.py"""
import gzip, json, os, sys
import numpy as np
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__))); sys.path.insert(0, ROOT)
from agentrag.engine import Engine
from agentrag.router import Router
from agentrag.policy import Policy, raw_features, TOOLS
from agentrag.metrics import per_query
from agentrag.evalsets import load_human
MD = f"{ROOT}/agentrag/model"; P = [json.loads(l) for l in gzip.open(f"{MD}/passages.jsonl.gz", "rt")]
E = Engine(MD, P); R = Router(dict(np.load(f"{MD}/router.npz", allow_pickle=False))); POL = Policy.load(f"{MD}/policy.json"); RET = TOOLS[:5]
tq = json.load(open(f"{ROOT}/data/queries_test.json"))
sets = {"test_heading": [q for q in tq if q["type"] == "heading"], "test_question": [q for q in tq if q["type"] == "question"], "author_82": load_human(f"{ROOT}/eval/author_questions.json", P)}
out = {"paired": {}, "topic": {}, "length": {}, "rank_hist": {}}
rng = np.random.default_rng(0)
for name, qs in sets.items():
    nd = {t: [] for t in RET + ["POLICY"]}; first = []; topics = []; lens = []
    for q in qs:
        ctx = E.context(q["text"]); act = POL.act(raw_features(E, R, ctx))[0]
        for t in RET: nd[t].append(per_query(E.run(ctx, t)[0], q["gold"])["nDCG"])
        nd["POLICY"].append(0.0 if act == "ABSTAIN" else nd[act][-1])
        ids = E.run(ctx, "BM25")[0]; g = set(q["gold"]); r = next((i + 1 for i, d in enumerate(ids) if d in g), 0); first.append(r)
        topics.append(P[q["passage"]]["topic"]); lens.append(len(q["text"].split()))
    A = {t: np.array(v) for t, v in nd.items()}; n = len(qs)
    def paired(a, b):
        d = A[a] - A[b]; bs = d[rng.integers(0, n, (2000, n))].mean(1); return {"diff": float(d.mean()), "lo": float(np.percentile(bs, 2.5)), "hi": float(np.percentile(bs, 97.5)), "p_le0": float((bs <= 0).mean())}
    out["paired"][name] = {f"{a}-{b}": paired(a, b) for a, b in [("POLICY", "BM25"), ("HYBRID", "BM25"), ("RERANK", "HYBRID"), ("DENSE", "BM25"), ("POLICY", "HYBRID")]}
    tp = np.array(topics); out["topic"][name] = {tp_: {"n": int((tp == tp_).sum()), **{t: float(A[t][tp == tp_].mean()) for t in ("BM25", "DENSE", "HYBRID", "RERANK", "POLICY")}} for tp_ in sorted(set(topics))}
    L = np.array(lens); bins = [(0, 3), (4, 6), (7, 10), (11, 99)]
    out["length"][name] = {f"{a}-{b if b < 99 else '+'}": {"n": int(((L >= a) & (L <= b)).sum()), **{t: float(A[t][(L >= a) & (L <= b)].mean()) for t in ("BM25", "HYBRID", "POLICY")}} for a, b in bins if ((L >= a) & (L <= b)).sum() > 0}
    f = np.array(first); out["rank_hist"][name] = {str(k): int((f == k).sum()) for k in range(1, 11)} | {"miss": int((f == 0).sum())}
    print(name, json.dumps(out["paired"][name]["POLICY-BM25"]), json.dumps(out["paired"][name]["HYBRID-BM25"]))
json.dump(out, open(f"{ROOT}/eval/analysis.json", "w"), indent=1)
