"""Final BLIND evaluation on the held-out TEST documents. python scripts/evaluate.py  -> eval/results.json + docs/img/*.png"""
import gzip, json, os, sys, time
import numpy as np
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__))); sys.path.insert(0, ROOT)
from agentrag.engine import Engine
from agentrag.router import Router
from agentrag.policy import Policy, raw_features, TOOLS
from agentrag.metrics import per_query, summarize
from agentrag.evalsets import load_human
MD = f"{ROOT}/agentrag/model"; P = [json.loads(l) for l in gzip.open(f"{MD}/passages.jsonl.gz", "rt")]
E = Engine(MD, P); R = Router(dict(np.load(f"{MD}/router.npz", allow_pickle=False))); POL = Policy.load(f"{MD}/policy.json"); RET = TOOLS[:5]
tq = json.load(open(f"{ROOT}/data/queries_test.json"))
sets = {"test_heading": [q for q in tq if q["type"] == "heading"], "test_question": [q for q in tq if q["type"] == "question"],
        "test_faq": [q for q in tq if q["type"] == "faq"], "test_keyword": [q for q in tq if q["type"] == "keyword"],
        "author_82": load_human(f"{ROOT}/eval/author_questions.json", P), "dev_48 (used for tuning)": load_human(f"{ROOT}/eval/dev_questions.json", P)}
res = {}; lat = {}
for name, qs in sets.items():
    rows = {t: [] for t in RET + ["POLICY", "ORACLE"]}; chosen = []; abst = 0; lats = []
    for q in qs:
        t0 = time.perf_counter(); ctx = E.context(q["text"]); f = raw_features(E, R, ctx); act, s, _ = POL.act(f)
        pol_ids = [] if act == "ABSTAIN" else E.run(ctx, act)[0]; lats.append((time.perf_counter() - t0) * 1000)
        chosen.append(act); abst += act == "ABSTAIN"
        pq = {}
        for t in RET: pq[t] = per_query(E.run(ctx, t)[0], q["gold"]); rows[t].append(pq[t])
        rows["POLICY"].append(per_query(pol_ids, q["gold"])); rows["ORACLE"].append(max(pq.values(), key=lambda r: (r["nDCG"], r["R1"])))
    res[name] = {"n": len(qs), "metrics": {t: summarize(r, 1000) for t, r in rows.items()}, "abstain_rate": abst / len(qs),
                 "tool_usage": {t: chosen.count(t) / len(qs) for t in TOOLS}, "latency_ms_p50": float(np.percentile(lats, 50)), "latency_ms_p95": float(np.percentile(lats, 95))}
    m = res[name]["metrics"]
    print(f"\n== {name} (n={len(qs)}) abstain {abst/len(qs):.3f} | policy latency p50 {np.percentile(lats,50):.2f} ms p95 {np.percentile(lats,95):.2f} ms")
    for t in RET + ["POLICY", "ORACLE"]:
        x = m[t]; print(f"  {t:10s} R@1 {x['R1'][0]:.3f} [{x['R1'][1]:.3f},{x['R1'][2]:.3f}]  R@10 {x['R10'][0]:.3f}  MRR {x['MRR'][0]:.3f}  nDCG@10 {x['nDCG'][0]:.3f} [{x['nDCG'][1]:.3f},{x['nDCG'][2]:.3f}]")
od = json.load(open(f"{ROOT}/eval/ood_test.json")); res["ood"] = {}
for k, qs in od.items():
    acts = [POL.act(raw_features(E, R, E.context(q)))[0] for q in qs]; r = float(np.mean([a == "ABSTAIN" for a in acts])); res["ood"][k] = {"n": len(qs), "abstain_rate": r}
    print(f"\nOOD '{k}': correctly abstained {r:.3f} (n={len(qs)})")
fa = {n: res[n]["abstain_rate"] for n in sets}; res["false_abstain"] = fa; print("\nfalse-abstain rates (in-domain):", {k: round(v, 3) for k, v in fa.items()})
# selective retrieval: of the queries answered, how good? (abstentions score 0 above, so also report answered-only)
json.dump(res, open(f"{ROOT}/eval/results.json", "w"), indent=1)
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
names = ["test_heading", "test_question", "author_82"]; methods = RET[:3] + ["RERANK", "POLICY"]
fig, ax = plt.subplots(figsize=(8, 3.8)); w = 0.16
for i, mth in enumerate(["BM25", "DENSE", "HYBRID", "RERANK", "POLICY"]):
    v = [res[n]["metrics"][mth]["nDCG"] for n in names]
    ax.bar(np.arange(len(names)) + i * w, [x[0] for x in v], w, yerr=[[x[0] - x[1] for x in v], [x[2] - x[0] for x in v]], label=mth, capsize=2, color=["#9aa5b1", "#c9a227", "#2f7d6d", "#5b5fc7", "#c8553d"][i])
ax.set_xticks(np.arange(len(names)) + 2 * w); ax.set_xticklabels(["test: headings", "test: questions", "author questions"]); ax.set_ylabel("nDCG@10 (95% CI)"); ax.legend(ncol=5, fontsize=8, frameon=False, loc="upper center", bbox_to_anchor=(0.5, 1.15)); ax.spines[["top", "right"]].set_visible(False)
plt.tight_layout(); plt.savefig(f"{ROOT}/docs/img/results_ndcg.png", dpi=160); print("saved chart")
