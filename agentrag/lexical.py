"""Inverted-index BM25 over numpy arrays (build + query), plus pseudo-relevance feedback."""
import math
from collections import Counter
import numpy as np
from .text import terms


class LexicalIndex:
    def __init__(self, arrays):
        a = arrays
        self.vocab = {t: i for i, t in enumerate(a["vocab"].tolist())}
        self.idf = a["idf"]; self.N = int(a["N"])
        self.indptr, self.post_doc, self.post_w = a["indptr"], a["post_doc"], a["post_w"]
        self.f_indptr, self.f_term, self.f_tf = a["f_indptr"], a["f_term"], a["f_tf"]
        self.doclen = a["doclen"]

    # ---------- build
    @staticmethod
    def build(texts, k1=1.2, b=0.75):
        docs = [Counter(terms(t)) for t in texts]
        N = len(docs); df = Counter(); [df.update(d.keys()) for d in docs]
        vocab = sorted(t for t, c in df.items() if c >= 1)
        tid = {t: i for i, t in enumerate(vocab)}
        idf = np.array([math.log(1 + (N - df[t] + .5) / (df[t] + .5)) for t in vocab], dtype=np.float32)
        doclen = np.array([sum(d.values()) for d in docs], dtype=np.float32); avg = float(doclen.mean())
        rows = [[] for _ in vocab]
        f_ptr, f_term, f_tf = [0], [], []
        for di, d in enumerate(docs):
            norm = k1 * (1 - b + b * doclen[di] / avg)
            for t, f in d.items():
                j = tid[t]; rows[j].append((di, idf[j] * f * (k1 + 1) / (f + norm)))
                f_term.append(j); f_tf.append(f)
            f_ptr.append(len(f_term))
        ptr = [0]; pd, pw = [], []
        for r in rows:
            pd.extend(x[0] for x in r); pw.extend(x[1] for x in r); ptr.append(len(pd))
        return dict(vocab=np.array(vocab), idf=idf, N=np.array(N), indptr=np.array(ptr, dtype=np.int64),
                    post_doc=np.array(pd, dtype=np.int32), post_w=np.array(pw, dtype=np.float32),
                    f_indptr=np.array(f_ptr, dtype=np.int64), f_term=np.array(f_term, dtype=np.int32),
                    f_tf=np.array(f_tf, dtype=np.uint16), doclen=doclen)

    # ---------- query
    def query_terms(self, text):
        return [t for t in terms(text) if t in self.vocab]

    def scores(self, qterms, weights=None):
        s = np.zeros(self.N, dtype=np.float32)
        for i, t in enumerate(qterms):
            j = self.vocab.get(t)
            if j is None: continue
            lo, hi = self.indptr[j], self.indptr[j + 1]
            w = 1.0 if weights is None else weights[i]
            s[self.post_doc[lo:hi]] += w * self.post_w[lo:hi]
        return s

    def max_possible(self, qterms):
        """Upper bound used to normalise scores: sum over query terms of the best single-posting weight."""
        tot = 0.0
        for t in qterms:
            j = self.vocab.get(t)
            if j is not None and self.indptr[j + 1] > self.indptr[j]:
                tot += float(self.post_w[self.indptr[j]:self.indptr[j + 1]].max())
        return tot

    def prf_terms(self, top_docs, qterms, n_terms=8):
        """RM3-style expansion: highest tf-idf terms of the top feedback documents."""
        acc = Counter()
        for d in top_docs:
            lo, hi = self.f_indptr[d], self.f_indptr[d + 1]
            for j, f in zip(self.f_term[lo:hi], self.f_tf[lo:hi]):
                acc[int(j)] += (1 + math.log(f)) * float(self.idf[j])
        inv = set(qterms); out = []
        rev = None
        vocab_list = self._vl()
        for j, w in acc.most_common(n_terms * 3):
            t = vocab_list[j]
            if t in inv or "_" in t and False: continue
            out.append((t, w)); 
            if len(out) >= n_terms: break
        mx = max((w for _, w in out), default=1.0)
        return [(t, w / mx) for t, w in out]

    def _vl(self):
        if not hasattr(self, "_vlist"):
            self._vlist = [None] * len(self.vocab)
            for t, i in self.vocab.items(): self._vlist[i] = t
        return self._vlist
