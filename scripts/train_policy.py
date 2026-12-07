"""Train the Q-learning tool-selection policy on VALIDATION-split queries (the retrievers/reranker were fit on train, so train-split
rewards would be optimistic for DENSE/RERANK). python scripts/train_policy.py [lambda_ms]"""
import gzip, json, os, random, sys, time
import numpy as np
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__))); sys.path.insert(0, ROOT)
from agentrag.engine import Engine
from agentrag.router import Router
from agentrag.policy import raw_features, TOOLS
from agentrag.metrics import per_query
random.seed(5); np.random.seed(5)
LAM = float(sys.argv[1]) if len(sys.argv) > 1 else 0.004          # reward cost per millisecond
MD = f"{ROOT}/agentrag/model"; P = [json.loads(l) for l in gzip.open(f"{MD}/passages.jsonl.gz", "rt")]
E = Engine(MD, P); R = Router(dict(np.load(f"{MD}/router.npz", allow_pickle=False)))
RET = TOOLS[:5]; OOD_REWARD, FALSE_ABSTAIN, OOD_RETRIEVE = 1.0, -0.25, -0.5
inq = [q for q in json.load(open(f"{ROOT}/data/queries_val.json"))]
ood = [l.strip() for l in open(f"{ROOT}/data/ood_policy.txt") if l.strip()]
rows = []                                                      # (features, ndcg per tool, ms per tool, is_ood, weight)
t0 = time.time()
for q in inq:
    ctx = E.context(q["text"]); f = raw_features(E, R, ctx); nd, ms = [], []
    for t in RET:
        ids, _ = E.run(ctx, t); nd.append(per_query(ids, q["gold"])["nDCG"])
        a = time.perf_counter(); c2 = E.context(q["text"]); E.run(c2, t); ms.append((time.perf_counter() - a) * 1000)   # latency incl. first stage + query encoding
    rows.append((f, nd, ms, False, 0.5 if q["type"] == "keyword" else 1.0))
for text in ood:
    ctx = E.context(text); rows.append((raw_features(E, R, ctx), [0] * 5, [0] * 5, True, 0.0))
n_in = sum(not r[3] for r in rows); w_in = sum(r[4] for r in rows if not r[3])
ood_w = 0.25 / 0.75 * w_in / len(ood)                         # assume 25% of production (cautious: a wrong answer costs more than an abstention) traffic is out-of-domain
rows = [(f, nd, ms, o, ood_w if o else w) for f, nd, ms, o, w in rows]
print(f"[policy] {len(rows)} training states ({n_in} in-domain, {len(ood)} OOD) in {time.time()-t0:.0f}s")
lat = np.median([r[2] for r in rows if not r[3]], axis=0); print("[policy] median latency ms", dict(zip(RET, lat.round(2))))
F = {k: np.array([r[0][k] for r in rows]) for k in rows[0][0]}
ind = np.array([not r[3] for r in rows])
cuts = {"p_ood": [0.05, 0.3, 0.7], "n_terms": [3, 7],
        "cov": [0.6, 0.99],
        "bm_conf": np.quantile(F["bm_conf"][ind], [1/3, 2/3]).round(4).tolist(), "dense_max": np.quantile(F["dense_max"][ind], [1/3, 2/3]).round(4).tolist()}
from agentrag.policy import Policy
pol = Policy({"Q": [[0]], "cuts": cuts}); S = np.array([pol.state(r[0]) for r in rows]); nS = 4 * 3 * 3 * 3 * 3

def reward_matrix(rows):
    Rm = np.zeros((len(rows), 6))
    for i, (f, nd, ms, o, w) in enumerate(rows):
        for a in range(5): Rm[i, a] = (OOD_RETRIEVE if o else nd[a]) - LAM * lat[a]
        Rm[i, 5] = OOD_REWARD if o else FALSE_ABSTAIN
    return Rm
Rm = reward_matrix(rows); W = np.array([r[4] for r in rows])

def fit(idx, m):
    """Q-learning with per-(state,action) stochastic updates; fixed point = shrunk mean reward. Shrinks toward the global mean (m pseudo-counts)."""
    glob = (Rm[idx] * W[idx, None]).sum(0) / W[idx].sum(); Q = np.tile(glob, (nS, 1)); N = np.zeros(nS)
    for ep in range(30):
        for i in np.random.permutation(idx):
            s = S[i]; N[s] += W[i] / 30
            alpha = W[i] / (m + N[s] * 30 + 1)
            Q[s] += alpha * (Rm[i] - Q[s])             # full-information update: every tool's reward is observable offline
    return Q, N, glob
# choose shrinkage by 5-fold CV on the training rows (reward of the greedy policy)
folds = np.array_split(np.random.permutation(len(rows)), 5); best = None
for m in (1, 3, 10, 30):
    sc = []
    for k in range(5):
        te = folds[k]; tr = np.concatenate([folds[j] for j in range(5) if j != k]); Q, _, _ = fit(tr, m)
        sc.append((Rm[te, Q[S[te]].argmax(1)] * W[te]).sum() / W[te].sum())
    print(f"[policy] shrinkage m={m:<3d} CV mean reward {np.mean(sc):.4f}")
    if best is None or np.mean(sc) > best[0]: best = (np.mean(sc), m)
m = best[1]; Q, N, glob = fit(np.arange(len(rows)), m)
print("[policy] chose m =", m, "| global mean reward per action", dict(zip(TOOLS, glob.round(3))))
greedy = Q[S].argmax(1); cnt = np.bincount(greedy, minlength=6); print("[policy] action usage on training states:", dict(zip(TOOLS, cnt.tolist())))
spec = {"version": 2, "tools": TOOLS, "lambda_ms": LAM, "latency_ms": dict(zip(RET, lat.round(3).tolist())), "cuts": cuts, "shrinkage": m,
        "rewards": {"ood_abstain": OOD_REWARD, "false_abstain": FALSE_ABSTAIN, "ood_retrieve": OOD_RETRIEVE, "assumed_ood_traffic": 0.25},
        "n_states": nS, "Q": Q.round(5).tolist(), "visits": N.round(2).tolist()}
json.dump(spec, open(f"{MD}/policy.json", "w")); print("[policy] saved")
