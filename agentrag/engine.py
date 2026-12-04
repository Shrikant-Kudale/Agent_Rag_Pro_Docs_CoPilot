"""Retrieval engine: five tools sharing one numpy-only implementation (training, evaluation and serving)."""
import json, math, os, re, time
from collections import Counter
import numpy as np
from .text import terms
from .lexical import LexicalIndex
from .dense import DenseModel

TOOLS = ["BM25", "DENSE", "HYBRID", "RERANK", "PRF_RERANK", "ABSTAIN"]
TOPK = 10
CAND = 40
LTR_FEATURES = ["bm25_rel", "bm25_rank", "dense_cos", "dense_rank", "rrf", "coverage", "idf_coverage", "log_len", "topic_support", "in_both",
                "doc_bm25_rel", "doc_dense_max", "same_doc_cands", "bm25_gap", "dense_gap"]


RRF_K = 10
RRF_W = (1.5, 1.0)          # BM25 weighted higher: tuned on validation + dev sets only (dense is weak on natural questions)


def rrf_scores(score_arrays, k=RRF_K, depth=200, weights=RRF_W):
    out = np.zeros(len(score_arrays[0]), dtype=np.float32)
    for s, w in zip(score_arrays, weights):
        top = np.argpartition(-s, min(depth, len(s) - 1))[:depth]
        order = top[np.argsort(-s[top])]
        out[order] += w / (k + np.arange(1, len(order) + 1))
    return out


class Engine:
    def __init__(self, model_dir, passages):
        self.dir = model_dir; self.P = passages
        z = np.load(os.path.join(model_dir, "lexical.npz"), allow_pickle=False)
        self.lex = LexicalIndex({k: z[k] for k in z.files})
        self.dense = DenseModel(dict(np.load(os.path.join(model_dir, "dense.npz"), allow_pickle=False)))
        p = os.path.join(model_dir, "ltr.json"); self.ltr = json.load(open(p)) if os.path.exists(p) else None
        self.topic = np.array([p["topic"] for p in passages])
        docs = {}; self.doc_idx = np.array([docs.setdefault(p["doc"], len(docs)) for p in passages]); self.n_docs = len(docs)
        self.n = len(passages)

    # ------------------------------------------------------------- first stage context
    def context(self, query):
        qt = self.lex.query_terms(query)
        bm = self.lex.scores(qt)
        return {"query": query, "qterms": qt, "bm25": bm, "dense_q": None, "dense": None}

    def _dense(self, ctx):
        if ctx["dense"] is None:
            ctx["dense_q"] = self.dense.encode(ctx["query"], "query"); ctx["dense"] = self.dense.scores(ctx["dense_q"])
        return ctx["dense"]

    @staticmethod
    def _top(s, k):
        idx = np.argpartition(-s, min(k, len(s) - 1))[:k]
        return idx[np.argsort(-s[idx])]

    # ------------------------------------------------------------- LTR
    def _features(self, ctx, cand, lex_scores, fused):
        qt = ctx["qterms"]; dn = self._dense(ctx)
        bm_rank = np.empty(self.n, dtype=np.float32); order = np.argsort(-lex_scores); bm_rank[order] = np.arange(self.n)
        dn_rank = np.empty(self.n, dtype=np.float32); order = np.argsort(-dn); dn_rank[order] = np.arange(self.n)
        mx = float(lex_scores[cand].max()) + 1e-6
        qids = np.array([self.lex.vocab[t] for t in set(qt)], dtype=np.int64)
        idfq = self.lex.idf[qids] if len(qids) else np.zeros(0)
        top10 = cand[:10]; tcount = {t: int((self.topic[top10] == t).sum()) for t in set(self.topic[top10])}
        top10_bm = set(np.argsort(-lex_scores)[:10].tolist()); top10_dn = set(np.argsort(-dn)[:10].tolist())
        doc_bm = np.zeros(self.n_docs, dtype=np.float32); np.maximum.at(doc_bm, self.doc_idx, lex_scores)
        doc_dn = np.full(self.n_docs, -1.0, dtype=np.float32); np.maximum.at(doc_dn, self.doc_idx, dn)
        cdocs = Counter(self.doc_idx[cand].tolist()); bm_top = float(lex_scores.max()) + 1e-6; dn_top = float(dn.max())
        F = np.zeros((len(cand), len(LTR_FEATURES)), dtype=np.float32)
        for r, d in enumerate(cand):
            lo, hi = self.lex.f_indptr[d], self.lex.f_indptr[d + 1]
            present = np.isin(qids, self.lex.f_term[lo:hi]) if len(qids) else np.zeros(0, bool)
            F[r] = [lex_scores[d] / mx, math.log1p(bm_rank[d]), dn[d], math.log1p(dn_rank[d]), fused[d] * 11,
                    present.mean() if len(present) else 0.0,
                    (idfq[present].sum() / idfq.sum()) if len(present) and idfq.sum() > 0 else 0.0,
                    math.log(self.lex.doclen[d] + 1), tcount.get(self.topic[d], 0) / 10.0,
                    float(d in top10_bm and d in top10_dn), doc_bm[self.doc_idx[d]] / mx, doc_dn[self.doc_idx[d]],
                    cdocs[int(self.doc_idx[d])] / 10.0, (bm_top - lex_scores[d]) / bm_top, dn_top - dn[d]]
        return F

    def _ltr_score(self, F):
        """Gradient-boosted trees (exported from scikit-learn) evaluated with numpy."""
        m = self.ltr; out = np.full(len(F), m["init"], dtype=np.float64)
        for t in m["trees"]:
            feat, thr, left, right, val = (np.asarray(t[k]) for k in ("f", "t", "l", "r", "v"))
            node = np.zeros(len(F), dtype=np.int64)
            for _ in range(m["depth"] + 1):
                f = feat[node]; leaf = f < 0
                go_left = F[np.arange(len(F)), np.where(leaf, 0, f)] <= thr[node]
                node = np.where(leaf, node, np.where(go_left, left[node], right[node]))
            out += m["lr"] * val[node]
        return out

    # ------------------------------------------------------------- tools
    def run(self, ctx, tool):
        """Return (ranked passage ids [TOPK], info dict)."""
        info = {"tool": tool}
        if tool == "ABSTAIN":
            return [], info
        if tool == "BM25":
            return [int(i) for i in self._top(ctx["bm25"], TOPK)], info
        if tool == "DENSE":
            return [int(i) for i in self._top(self._dense(ctx), TOPK)], info
        lex = ctx["bm25"]
        if tool == "PRF_RERANK":
            first = self._top(rrf_scores([lex, self._dense(ctx)]), 5)
            exp = self.lex.prf_terms(first, ctx["qterms"], n_terms=8)
            info["expansion"] = [t for t, _ in exp]
            lex = self.lex.scores(ctx["qterms"] + [t for t, _ in exp], [1.0] * len(ctx["qterms"]) + [0.5 * w for _, w in exp])
        fused = rrf_scores([lex, self._dense(ctx)])
        if tool == "HYBRID":
            return [int(i) for i in self._top(fused, TOPK)], info
        cand = self._top(fused, CAND)
        sc = self._ltr_score(self._features(ctx, cand, lex, fused))
        order = np.argsort(-sc)[:TOPK]
        info["scores"] = [float(sc[i]) for i in order]
        return [int(cand[i]) for i in order], info
