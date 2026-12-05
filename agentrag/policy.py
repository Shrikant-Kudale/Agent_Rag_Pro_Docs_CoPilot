"""RL tool-selection policy: tabular Q-learning (contextual bandit) over a discretised query state. numpy-only."""
import json, re
import numpy as np
from .text import terms

TOOLS = ["BM25", "DENSE", "HYBRID", "RERANK", "PRF_RERANK", "ABSTAIN"]
_QFORM = re.compile(r"^(how|what|why|which|when|where|who|can|does|do|is|are|should)\b")


def raw_features(engine, router, ctx):
    """Cheap, query-level signals available BEFORE choosing a tool."""
    q = ctx["query"]; qt = ctx["qterms"]; n_raw = max(1, len(terms(q)))
    bm = ctx["bm25"]; top2 = np.partition(bm, -2)[-2:]; mx = float(top2.max())
    conf = mx / (engine.lex.max_possible(qt) + 1e-6) if qt else 0.0
    dn = engine._dense(ctx); dmax = float(dn.max())
    _, _, p_ood = router.predict(q)
    return {"n_terms": n_raw, "cov": len(qt) / n_raw, "bm_conf": float(conf), "dense_max": dmax, "p_ood": float(p_ood),
            "gap": float((top2.max() - top2.min()) / (mx + 1e-6)), "qform": int(bool(_QFORM.match(q.lower().strip())))}


class Policy:
    def __init__(self, spec):
        self.s = spec; self.Q = np.array(spec["Q"], dtype=np.float64); self.cuts = spec["cuts"]

    @staticmethod
    def bucket(x, cuts): return int(np.searchsorted(cuts, x, side="right"))

    def state(self, f):
        c = self.cuts
        parts = [self.bucket(f["p_ood"], c["p_ood"]), self.bucket(f["bm_conf"], c["bm_conf"]), self.bucket(f["dense_max"], c["dense_max"]),
                 self.bucket(f["n_terms"], c["n_terms"]), self.bucket(f["cov"], c["cov"])]
        sizes = [len(c["p_ood"]) + 1, len(c["bm_conf"]) + 1, len(c["dense_max"]) + 1, len(c["n_terms"]) + 1, len(c["cov"]) + 1]
        s = 0
        for p, n in zip(parts, sizes): s = s * n + p
        return s

    def act(self, f):
        s = self.state(f); q = self.Q[s]
        return TOOLS[int(np.argmax(q))], s, q.tolist()

    @classmethod
    def load(cls, path): return cls(json.load(open(path)))
