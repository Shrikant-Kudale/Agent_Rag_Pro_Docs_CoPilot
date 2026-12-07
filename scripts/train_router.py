"""Train the intent / OOD router. python scripts/train_router.py"""
import gzip, json, os, random, sys, re
import numpy as np
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__))); sys.path.insert(0, ROOT)
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.neural_network import MLPClassifier
from agentrag.router import Router, char_wb_ngrams
random.seed(7); np.random.seed(7)
P = [json.loads(l) for l in gzip.open(f"{ROOT}/agentrag/model/passages.jsonl.gz", "rt")]
X, y = [], []
for p in P:
    if p["split"] != "train": continue
    h = p["title"].split(" > ")[-1]; X.append(h); y.append(p["topic"])
    for s in re.split(r"(?<=[.!?])\s+", p["text"])[:2]:
        if len(s.split()) >= 4: X.append(s); y.append(p["topic"])
for q in json.load(open(f"{ROOT}/data/queries_train.json")):
    if q["type"] in ("question",): X.append(q["text"]); y.append(P[q["passage"]]["topic"])
ood = [l.strip() for f in ("ood_train.txt", "ood_router.txt") for l in open(f"{ROOT}/data/{f}") if l.strip()]
for _ in range(3): X += ood; y += ["ood"] * len(ood)             # oversample the small OOD set
vec = TfidfVectorizer(analyzer=char_wb_ngrams, sublinear_tf=True, max_features=30000, dtype=np.float64)
Xv = vec.fit_transform(X)
clf = MLPClassifier(hidden_layer_sizes=(128, 64), alpha=1e-3, max_iter=60, early_stopping=True, validation_fraction=0.1, random_state=7).fit(Xv, y)
arrays = {"r_terms": np.array([str(t) for t in vec.get_feature_names_out()]), "r_idf": vec.idf_.astype(np.float32), "r_classes": np.array([str(c) for c in clf.classes_]),
          "r_nlayers": np.array(len(clf.coefs_))}
for i, (W, b) in enumerate(zip(clf.coefs_, clf.intercepts_)): arrays[f"r_W{i}"] = W.astype(np.float16); arrays[f"r_b{i}"] = b.astype(np.float32)
np.savez_compressed(f"{ROOT}/agentrag/model/router.npz", **arrays)
R = Router(dict(np.load(f"{ROOT}/agentrag/model/router.npz", allow_pickle=False)))
print("[router] classes", list(R.classes), "| train rows", len(X), "| val acc (internal)", round(clf.best_validation_score_, 3))
# held-out check on val-split queries + never-seen OOD test lists
Qv = [q for q in json.load(open(f"{ROOT}/data/queries_val.json")) if q["type"] in ("heading", "question")]
acc = np.mean([R.predict(q["text"])[0] == P[q["passage"]]["topic"] for q in Qv]); print(f"[router] val topic accuracy {acc:.3f} (n={len(Qv)})")
od = json.load(open(f"{ROOT}/eval/ood_test.json"))
for k, qs in od.items(): print(f"[router] OOD-test '{k}': flagged OOD {np.mean([R.predict(q)[0]=='ood' for q in qs]):.3f} (n={len(qs)})")
print(f"[router] in-domain val queries wrongly flagged OOD: {np.mean([R.predict(q['text'])[0]=='ood' for q in Qv]):.3f}")
