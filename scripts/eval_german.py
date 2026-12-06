"""Cross-lingual consistency: does the German query retrieve what its English equivalent retrieves? (No gold labels exist for German,
so this measures CONSISTENCY, not accuracy: share of German queries whose top-5 contains the English query's top-1 passage.)"""
import json, os, sys
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__))); sys.path.insert(0, ROOT)
import io, contextlib
from agentrag.runtime import Service
from agentrag.glossary import translate_query
S = Service(); pairs = json.load(open(f"{ROOT}/eval/german_pairs.json")); ok_t = ok_raw = 0
def top(q, k):
    with contextlib.redirect_stdout(io.StringIO()): return [r["id"] for r in S.search(q, k=k, tool="BM25")["results"]]
for p in pairs:
    ref = top(p["en"], 1)[0]; ok_t += ref in top(p["de"], 5); ok_raw += ref in [r for r in S.E.run(S.E.context(p["de"]), "BM25")[0][:5]]
print(f"n={len(pairs)}  German->English glossary: {ok_t/len(pairs):.3f}   raw German (no translation): {ok_raw/len(pairs):.3f}")
json.dump({"n": len(pairs), "with_glossary": ok_t / len(pairs), "raw": ok_raw / len(pairs)}, open(f"{ROOT}/eval/german_results.json", "w"))
