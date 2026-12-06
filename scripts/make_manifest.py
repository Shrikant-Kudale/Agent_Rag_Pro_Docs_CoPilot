"""Write agentrag/model/MANIFEST.json: SHA-256 of every model artefact + licences + corpus provenance. Run after any retraining."""
import hashlib, json, os, sys
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__))); sys.path.insert(0, ROOT)
from agentrag import __version__
from agentrag.runtime import sha256
from scripts.sources import SOURCES
MD = f"{ROOT}/agentrag/model"; files = {n: sha256(f"{MD}/{n}") for n in sorted(os.listdir(MD)) if n != "MANIFEST.json"}
corpus = json.load(open(f"{ROOT}/data/manifest.json"))
fp = hashlib.sha256(json.dumps(files, sort_keys=True).encode()).hexdigest()
lic = {s["key"] if isinstance(s, dict) else s[0]: (s["license"] if isinstance(s, dict) else s[3]) for s in SOURCES}
json.dump({"version": __version__, "fingerprint": fp, "files": files, "licenses": lic, "corpus": corpus}, open(f"{MD}/MANIFEST.json", "w"), indent=1)
print("manifest", fp[:16], len(files), "files")
