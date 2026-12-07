"""int8 row-wise quantisation of the dense token-embedding table (halves the model: 24 MB -> 12 MB). Run after build_index.py."""
import os, sys
import numpy as np
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__))); p = f"{ROOT}/agentrag/model/dense.npz"
a = dict(np.load(p, allow_pickle=False))
if "d_E" in a:
    E = a.pop("d_E").astype(np.float32); s = np.maximum(np.abs(E).max(1), 1e-8) / 127.0
    a["d_Eq"] = np.round(E / s[:, None]).astype(np.int8); a["d_Es"] = s.astype(np.float16)
    err = np.abs(a["d_Eq"].astype(np.float32) * a["d_Es"].astype(np.float32)[:, None] - E).max()
    np.savez_compressed(p, **a); print("quantised dense embeddings, max abs error", float(err))
