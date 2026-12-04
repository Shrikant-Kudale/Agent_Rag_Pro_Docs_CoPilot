"""Dense two-tower retriever, numpy inference. Trained by scripts/train_dense.py (JAX).

encode(text) = L2( W_side . ( sum_t w_t E[t] / sum_t w_t ) + b_side )   for side in {query, passage}
tokens t = stemmed unigrams + adjacent bigrams; w_t = idf-style weight; unseen tokens are ignored.
"""
import numpy as np
from .text import terms, with_bigrams

MAX_IDS = 320

class DenseModel:
    def __init__(self, a):
        self.vocab = {t: i for i, t in enumerate(a["d_vocab"].tolist())}
        self.w = a["d_w"].astype(np.float32); self.E = (a["d_Eq"].astype(np.float32) * a["d_Es"].astype(np.float32)[:, None]) if "d_Eq" in a else a["d_E"].astype(np.float32)
        self.Wq, self.bq = a["d_Wq"].astype(np.float32), a["d_bq"].astype(np.float32)
        self.Wp, self.bp = a["d_Wp"].astype(np.float32), a["d_bp"].astype(np.float32)
        self.P = a["d_P"].astype(np.float32)                      # (N, D) passage embeddings

    def ids(self, text):
        toks = with_bigrams(terms(text)); ids = [self.vocab[t] for t in toks if t in self.vocab]
        if len(ids) > MAX_IDS:
            ids = sorted(ids, key=lambda i: -self.w[i])[:MAX_IDS]
        return np.array(ids, dtype=np.int64)

    def _pool(self, ids):
        if len(ids) == 0: return None
        w = self.w[ids]; return (self.E[ids] * w[:, None]).sum(0) / w.sum()

    def encode(self, text, side="query"):
        h = self._pool(self.ids(text))
        if h is None: return np.zeros(self.E.shape[1], dtype=np.float32)
        W, b = (self.Wq, self.bq) if side == "query" else (self.Wp, self.bp)
        z = h @ W + b; n = np.linalg.norm(z)
        return z / n if n > 0 else z

    def scores(self, query_vec):
        return self.P @ query_vec
