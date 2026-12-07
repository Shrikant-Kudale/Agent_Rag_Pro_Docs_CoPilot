"""Train the learning-to-rank reranker (logistic regression over 10 transparent features). python scripts/train_ltr.py"""
import gzip, json, os, random, sys
import numpy as np
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__))); sys.path.insert(0, ROOT)
from sklearn.ensemble import GradientBoostingClassifier
from agentrag.engine import Engine, rrf_scores, CAND, LTR_FEATURES
from agentrag.metrics import per_query, summarize
random.seed(7); np.random.seed(7)
MD = f"{ROOT}/agentrag/model"
P = [json.loads(l) for l in gzip.open(f"{MD}/passages.jsonl.gz", "rt")]
E = Engine(MD, P)
def gather(qs):
    X, y, grp = [], [], []
    for qi, q in enumerate(qs):
        ctx = E.context(q["text"]); fused = rrf_scores([ctx["bm25"], E._dense(ctx)])
        cand = E._top(fused, CAND); F = E._features(ctx, cand, ctx["bm25"], fused); g = set(q["gold"])
        X.append(F); y.append(np.array([int(int(c) in g) for c in cand])); grp.append(qi)
    return X, y
Qtr = [q for q in json.load(open(f"{ROOT}/data/queries_train.json")) if q["type"] in ("heading", "question", "faq")]
random.shuffle(Qtr); Qtr = Qtr[:5000]
Xs, ys = gather(Qtr); X = np.concatenate(Xs); y = np.concatenate(ys)
DEPTH, NT, LR = 4, 120, 0.1
clf = GradientBoostingClassifier(n_estimators=NT, max_depth=DEPTH, learning_rate=LR, subsample=0.8, random_state=7).fit(X, y)
def export_tree(tr):
    T = tr.tree_; leaf = T.children_left < 0
    return {"f": np.where(leaf, -1, T.feature).tolist(), "t": T.threshold.tolist(), "l": T.children_left.tolist(),
            "r": T.children_right.tolist(), "v": T.value[:, 0, 0].tolist()}
E.ltr = {"features": LTR_FEATURES, "depth": DEPTH, "lr": LR, "init": float(clf.init_.class_prior_[1] if False else np.log(clf.init_.class_prior_[1] / clf.init_.class_prior_[0])),
         "trees": [export_tree(est[0]) for est in clf.estimators_]}
assert np.allclose(clf.decision_function(X[:200]), E._ltr_score(X[:200]), atol=1e-4), "exported trees disagree with sklearn"
print("[ltr] trained on", len(Qtr), "queries,", len(X), "candidate rows; positives", int(y.sum()))
for n, c in sorted(zip(LTR_FEATURES, clf.feature_importances_), key=lambda t: -t[1]): print(f"   {n:15s} {c:.3f}")
Qv = [q for q in json.load(open(f"{ROOT}/data/queries_val.json")) if q["type"] != "keyword"]
rows = {"HYBRID": [], "RERANK": []}
for q in Qv:
    ctx = E.context(q["text"])
    for t in rows: rows[t].append(per_query(E.run(ctx, t)[0], q["gold"]))
for t, r in rows.items():
    m = summarize(r, 200); print(f"[ltr] val {t:8s} R@1 {m['R1'][0]:.3f} R@10 {m['R10'][0]:.3f} MRR {m['MRR'][0]:.3f} nDCG {m['nDCG'][0]:.3f}")
json.dump(E.ltr, open(f"{MD}/ltr.json", "w"))
