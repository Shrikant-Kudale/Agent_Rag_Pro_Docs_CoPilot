"""Ranking metrics with bootstrap confidence intervals."""
import numpy as np

def per_query(ranked, gold, k=10):
    g = set(gold); hits = [i for i, d in enumerate(ranked[:k]) if d in g]
    first = hits[0] + 1 if hits else None
    dcg = sum(1.0 / np.log2(i + 2) for i in hits)
    idcg = sum(1.0 / np.log2(i + 2) for i in range(min(len(g), k)))
    return {"R1": float(first == 1), "R5": float(first is not None and first <= 5), "R10": float(first is not None),
            "MRR": (1.0 / first) if first else 0.0, "nDCG": dcg / idcg if idcg else 0.0}

def summarize(rows, n_boot=1000, seed=0):
    """rows: list of per_query dicts -> {metric: (mean, lo, hi)}"""
    rng = np.random.default_rng(seed); out = {}
    for m in ("R1", "R5", "R10", "MRR", "nDCG"):
        v = np.array([r[m] for r in rows]); n = len(v)
        boots = v[rng.integers(0, n, (n_boot, n))].mean(1) if n > 1 else np.array([v.mean()])
        out[m] = (float(v.mean()), float(np.percentile(boots, 2.5)), float(np.percentile(boots, 97.5)))
    out["n"] = len(rows); return out
