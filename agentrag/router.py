"""Intent / out-of-domain router: char n-gram TF-IDF -> MLP(128, 64) -> {6 topics, OOD}. numpy inference."""
import math, re
from collections import Counter
import numpy as np

_WS = re.compile(r"\s\s+")
def char_wb_ngrams(text, lo=2, hi=4):
    out = []
    for w in _WS.sub(" ", text.lower()).split():
        w = " " + w + " "; L = len(w)
        for n in range(lo, hi + 1):
            off = 0; out.append(w[off:off + n])
            while off + n < L:
                off += 1; out.append(w[off:off + n])
            if off == 0: break
    return out

class Router:
    def __init__(self, a):
        self.index = {t: i for i, t in enumerate(a["r_terms"].tolist())}; self.idf = a["r_idf"].astype(np.float64)
        self.layers = [(a[f"r_W{i}"].astype(np.float64), a[f"r_b{i}"].astype(np.float64)) for i in range(int(a["r_nlayers"]))]
        self.classes = a["r_classes"].tolist()

    def predict_proba(self, text):
        v = np.zeros(len(self.idf))
        for t, c in Counter(char_wb_ngrams(text)).items():
            j = self.index.get(t)
            if j is not None: v[j] = (1.0 + math.log(c)) * self.idf[j]
        n = np.linalg.norm(v); h = v / n if n > 0 else v
        for i, (W, b) in enumerate(self.layers):
            h = h @ W + b
            if i < len(self.layers) - 1: h = np.maximum(h, 0)
        p = np.exp(h - h.max()); return p / p.sum()

    def predict(self, text):
        p = self.predict_proba(text); i = int(np.argmax(p))
        return self.classes[i], float(p[i]), float(p[self.classes.index("ood")])
