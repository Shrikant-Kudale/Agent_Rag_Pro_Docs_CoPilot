"""Figures for the README from eval/results.json, eval/analysis.json, data/manifest.json, agentrag/model/policy.json."""
import json, os
import numpy as np, matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__))); IMG = f"{ROOT}/docs/img"; os.makedirs(IMG, exist_ok=True)
R = json.load(open(f"{ROOT}/eval/results.json")); A = json.load(open(f"{ROOT}/eval/analysis.json")); M = json.load(open(f"{ROOT}/data/manifest.json")); POL = json.load(open(f"{ROOT}/agentrag/model/policy.json"))
C = {"BM25": "#4c78a8", "DENSE": "#b8a042", "HYBRID": "#2f8f7b", "RERANK": "#7a62c4", "PRF_RERANK": "#9a9a9a", "POLICY": "#d1493f", "ORACLE": "#222222"}
plt.rcParams.update({"font.size": 10, "axes.spines.top": False, "axes.spines.right": False, "axes.grid": True, "grid.alpha": .25, "axes.axisbelow": True})
sets = [("author_82", "Natural questions\n(n=82)"), ("test_question", "Question form\n(n=700)"), ("test_heading", "Heading query\n(n=700)"), ("test_faq", "FAQ\n(n=64)")]
meths = ["BM25", "DENSE", "HYBRID", "RERANK", "PRF_RERANK", "POLICY", "ORACLE"]
# 1 tool comparison
fig, ax = plt.subplots(figsize=(11, 4.6)); w = .12
for i, m in enumerate(meths):
    v = [R[s]["metrics"][m]["nDCG"] for s, _ in sets]
    ax.bar(np.arange(len(sets)) + (i - 3) * w, [x[0] for x in v], w, yerr=[[x[0] - x[1] for x in v], [x[2] - x[0] for x in v]], capsize=2, color=C[m], label=m, hatch="//" if m == "ORACLE" else None, alpha=.55 if m == "ORACLE" else 1)
ax.set_xticks(range(len(sets))); ax.set_xticklabels([l for _, l in sets]); ax.set_ylabel("nDCG@10 (95% bootstrap CI)"); ax.set_ylim(0, .85)
ax.legend(ncol=7, frameon=False, loc="upper center", bbox_to_anchor=(.5, 1.13), fontsize=9); ax.set_title("Every tool, every held-out query set (oracle = per-query best tool, an upper bound)", pad=34, fontsize=11)
plt.tight_layout(); plt.savefig(f"{IMG}/fig_tool_comparison.png", dpi=170); plt.close()
# 2 gold rank histogram (BM25)
fig, ax = plt.subplots(figsize=(8.5, 3.6)); labels = [str(k) for k in range(1, 11)] + ["miss"]
for i, (s, l) in enumerate([("author_82", "Natural (82)"), ("test_question", "Question (700)")]):
    h = A["rank_hist"][s]; tot = sum(h.values()); ax.bar(np.arange(11) + (i - .5) * .38, [h[k] / tot for k in labels], .38, label=l, color=["#2f8f7b", "#4c78a8"][i])
ax.set_xticks(range(11)); ax.set_xticklabels(["#" + x if x != "miss" else "not in top 10" for x in labels], rotation=0, fontsize=8); ax.set_ylabel("share of queries"); ax.legend(frameon=False)
ax.set_title("Where does the first correct section land? (BM25, held-out)"); plt.tight_layout(); plt.savefig(f"{IMG}/fig_rank_distribution.png", dpi=170); plt.close()
# 3 per-topic
tp = A["topic"]["test_question"]; names = list(tp); fig, ax = plt.subplots(figsize=(9, 3.8)); w = .2
for i, m in enumerate(["BM25", "HYBRID", "RERANK", "POLICY"]):
    ax.bar(np.arange(len(names)) + (i - 1.5) * w, [tp[n][m] for n in names], w, color=C[m], label=m)
ax.set_xticks(range(len(names))); ax.set_xticklabels([f"{n}\n(n={tp[n]['n']})" for n in names]); ax.set_ylabel("nDCG@10"); ax.legend(ncol=4, frameon=False, loc="upper center", bbox_to_anchor=(.5, 1.12))
ax.set_title("Per-topic accuracy, question-form test queries", pad=26); plt.tight_layout(); plt.savefig(f"{IMG}/fig_per_topic.png", dpi=170); plt.close()
# 4 latency vs accuracy
lat = POL["latency_ms"]; fig, ax = plt.subplots(figsize=(7.4, 4)); 
for m in ["BM25", "DENSE", "HYBRID", "RERANK", "PRF_RERANK"]:
    y = R["author_82"]["metrics"][m]["nDCG"][0]; y2 = R["test_question"]["metrics"][m]["nDCG"][0]
    ax.scatter(lat[m], y, s=90, color=C[m], marker="o", zorder=3); ax.scatter(lat[m], y2, s=90, color=C[m], marker="s", zorder=3, alpha=.7); ax.annotate(m, (lat[m], y), xytext=(6, 5), textcoords="offset points", fontsize=9)
ax.set_xscale("log"); ax.set_xlabel("median latency per query, ms (log scale)"); ax.set_ylabel("nDCG@10"); ax.set_title("Cost vs accuracy per tool   ● natural questions   ■ question-form"); plt.tight_layout(); plt.savefig(f"{IMG}/fig_latency_accuracy.png", dpi=170); plt.close()
# 5 corpus
src = sorted(M["sources"], key=lambda s: s["passages"]); TC = {"llm": "#7a62c4", "ml": "#2f8f7b", "dl": "#4c78a8", "rl": "#d1493f", "genai": "#b8a042", "serving": "#777777"}
fig, ax = plt.subplots(figsize=(8.5, 4.2)); ax.barh([s["repo"].split("/")[1] for s in src], [s["passages"] for s in src], color=[TC[s["topic"]] for s in src])
for i, s in enumerate(src): ax.text(s["passages"] + 20, i, f'{s["passages"]:,}', va="center", fontsize=8)
ax.legend(handles=[plt.Rectangle((0, 0), 1, 1, color=c) for c in TC.values()], labels=TC.keys(), frameon=False, loc="lower right", title="topic"); ax.set_xlabel("passages"); ax.set_title("Corpus composition: 8,333 passages from 13 repositories"); plt.tight_layout(); plt.savefig(f"{IMG}/fig_corpus.png", dpi=170); plt.close()
# 6 OOD
fig, ax = plt.subplots(figsize=(6.2, 3.4)); vals = [R["ood"]["far"]["abstain_rate"], R["ood"]["near"]["abstain_rate"], R["test_question"]["abstain_rate"]]
ax.bar(["far off-topic\n(n=50)", "near off-topic\n(n=40)", "in-domain\n(false abstain)"], [v * 100 for v in vals], color=["#2f8f7b", "#2f8f7b", "#d1493f"])
for i, v in enumerate(vals): ax.text(i, v * 100 + 1.5, f"{v*100:.1f}%", ha="center")
ax.set_ylabel("abstention rate, %"); ax.set_ylim(0, 70); ax.set_title("Abstention behaviour (higher is good for the first two)"); plt.tight_layout(); plt.savefig(f"{IMG}/fig_abstention.png", dpi=170); plt.close()
print("figures written")
