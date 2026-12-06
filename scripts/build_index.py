"""Build model/lexical.npz + model/dense.npz from data/. python scripts/build_index.py [dense_tag]"""
import gzip, json, os, shutil, sys
import numpy as np
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__))); sys.path.insert(0, ROOT)
from agentrag.lexical import LexicalIndex
from agentrag.text import index_text
tag = sys.argv[1] if len(sys.argv) > 1 else ""
os.makedirs(f"{ROOT}/agentrag/model", exist_ok=True)
P = [json.loads(l) for l in gzip.open(f"{ROOT}/data/passages.jsonl.gz", "rt")]
np.savez_compressed(f"{ROOT}/agentrag/model/lexical.npz", **LexicalIndex.build([index_text(p) for p in P]))
shutil.copy(f"{ROOT}/data/dense_params{tag}.npz", f"{ROOT}/agentrag/model/dense.npz")
shutil.copy(f"{ROOT}/data/passages.jsonl.gz", f"{ROOT}/agentrag/model/passages.jsonl.gz")
print("built", len(P), "passages; dense tag:", repr(tag))
