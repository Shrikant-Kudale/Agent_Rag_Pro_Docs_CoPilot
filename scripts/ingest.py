"""Build the passage corpus from locally cloned documentation repositories.

    python scripts/ingest.py --raw /path/to/raw          # writes data/passages.jsonl.gz, data/manifest.json

Steps: parse Markdown/MDX/reStructuredText -> heading-aware sections -> chunks of ~40-190 words
-> exact-duplicate removal -> deterministic document-level split (70/10/20 by SHA-1 of the file path).
"""
import argparse, gzip, hashlib, json, os, re, subprocess, sys, time
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from sources import SOURCES

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
MIN_WORDS, MAX_WORDS = 40, 190

_SYM = re.compile(r"[{};=<>()\[\]/\\$|]")
def looks_like_code(t):
    return len(_SYM.findall(t)) / max(1, len(t)) > 0.045 or bool(re.search(r"\b(function|const|var|let)\s+\w+\s*[=(]|=>|</?\w+>|#include|import \w+ from", t))

def split_of(doc):
    h = int(hashlib.sha1(doc.encode()).hexdigest(), 16) % 100
    return "train" if h < 70 else ("val" if h < 80 else "test")

def clean_inline(t):
    t = re.sub(r"!\[[^\]]*\]\([^)]*\)", " ", t)                      # images
    t = re.sub(r"\[([^\]]+)\]\([^)]*\)", r"\1", t)                    # md links
    t = re.sub(r":(?:class|func|meth|ref|doc|term|mod|attr|obj|data|exc):`~?([^`<]*?)(?:\s*<[^>]*>)?`", r"\1", t)  # sphinx roles
    t = re.sub(r"`([^`]+)`", r"\1", t); t = re.sub(r"``([^`]+)``", r"\1", t)
    t = re.sub(r"<[^>\n]{1,200}>", " ", t)                           # html / mdx tags
    t = re.sub(r"[*_]{1,3}([^*_\n]+)[*_]{1,3}", r"\1", t)
    t = re.sub(r"\{\s*#[^}]*\}|\{:[^}]*\}", " ", t)
    return re.sub(r"[ \t]+", " ", t).strip()

def parse_md(text):
    text = re.sub(r"\A---\n.*?\n---\n", "", text, flags=re.S)         # front matter
    text = re.sub(r"<!--.*?-->", " ", text, flags=re.S)
    out, in_code, para = [], False, []                                # -> list of ("h", level, title) | ("p", text)
    def flush():
        if para: out.append(("p", clean_inline(" ".join(para)))); para.clear()
    for ln in text.split("\n"):
        if ln.strip().startswith("```"):
            flush(); in_code = not in_code; continue
        if in_code: continue
        m = re.match(r"^(#{1,6})\s+(.*)$", ln)
        if m: flush(); out.append(("h", len(m.group(1)), clean_inline(m.group(2)))); continue
        if not ln.strip() or re.match(r"^\s*(\||---|===|:::|\{%|%\})", ln): flush(); continue
        para.append(ln.strip())
    flush(); return out

RST_UL = re.compile(r"^([=\-~^\"'`#*+._:])\1{2,}\s*$")
def parse_rst(text):
    lines = text.split("\n"); out, para = [], []; i = 0; levels = {}
    def flush():
        if para: out.append(("p", clean_inline(" ".join(para)))); para.clear()
    skip_indent = None
    while i < len(lines):
        ln = lines[i]
        if skip_indent is not None:                                    # skip directive bodies (code, toctree, ...)
            if ln.strip() == "" or len(ln) - len(ln.lstrip()) > skip_indent: i += 1; continue
            skip_indent = None
        m = re.match(r"^(\s*)\.\. (code-block|toctree|currentmodule|autoclass|autofunction|automodule|literalinclude|image|figure|include|only|raw|testcode|doctest|plot|prompt|rubric|math|index|_[^:]*:)", ln)
        if m: flush(); skip_indent = len(m.group(1)); i += 1; continue
        if re.match(r"^\s*\.\. ", ln): flush(); skip_indent = len(ln) - len(ln.lstrip()); i += 1; continue
        if ln.strip().endswith("::") and not ln.strip().startswith(".."):    # literal block follows
            para.append(ln.strip()[:-2] if len(ln.strip()) > 2 else ""); flush(); skip_indent = len(ln) - len(ln.lstrip()); i += 1; continue
        if i + 1 < len(lines) and ln.strip() and RST_UL.match(lines[i + 1].strip()) and len(lines[i + 1].strip()) >= len(ln.strip()) - 1 and not RST_UL.match(ln.strip()):
            flush(); ch = lines[i + 1].strip()[0]; levels.setdefault(ch, len(levels) + 1)
            out.append(("h", levels[ch], clean_inline(ln.strip()))); i += 2; continue
        if RST_UL.match(ln.strip()) and not para: i += 1; continue     # overline
        if not ln.strip(): flush()
        else: para.append(ln.strip())
        i += 1
    flush(); return out

def chunk_sections(blocks, doc_title):
    """Yield (title_path, text) chunks."""
    path, buf, chunks = [doc_title] if doc_title else [], [], []
    def emit():
        words = " ".join(buf).split()
        while words:
            take = words[:MAX_WORDS]; words = words[MAX_WORDS:]
            if len(take) >= MIN_WORDS or (not words and len(take) >= MIN_WORDS):
                chunks.append((" > ".join(path[-3:]), " ".join(take)))
            elif chunks and chunks[-1][0] == " > ".join(path[-3:]):      # glue short tail
                chunks[-1] = (chunks[-1][0], chunks[-1][1] + " " + " ".join(take))
        buf.clear()
    stack = []
    for b in blocks:
        if b[0] == "h":
            emit(); lvl, title = b[1], b[2]
            if not title: continue
            while stack and stack[-1][0] >= lvl: stack.pop()
            stack.append((lvl, title)); path = ([doc_title] if doc_title and (not stack or stack[0][1] != doc_title) else []) + [t for _, t in stack]
        else:
            if b[1]:
                buf.append(b[1])
                if sum(len(x.split()) for x in buf) >= MAX_WORDS: emit()
    emit(); return chunks

def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--raw", required=True); a = ap.parse_args()
    dropped = __import__("collections").Counter()
    passages, seen, manifest = [], set(), {"created": time.strftime("%Y-%m-%d"), "sources": []}
    for key, repo, topic, lic in SOURCES:
        base = os.path.join(a.raw, key)
        commit = subprocess.check_output(["git", "-C", base, "rev-parse", "HEAD"], text=True).strip()
        n_files = n_pass = 0
        for dp, dn, fn in os.walk(base):
            if "/.git" in dp: continue
            for f in sorted(fn):
                if not f.endswith((".md", ".mdx", ".rst")) or f.upper().startswith(("LICENSE", "CODE_OF")): continue
                rel = os.path.relpath(os.path.join(dp, f), base)
                if re.search(r"changelog|release|whats_?new|contribut|history|sponsor|release-notes|translat", rel, re.I): continue
                if not os.path.isfile(os.path.join(dp, f)): continue
                try: text = open(os.path.join(dp, f), encoding="utf-8").read()
                except UnicodeDecodeError: continue
                blocks = parse_rst(text) if f.endswith(".rst") else parse_md(text)
                dt = next((b[2] for b in blocks if b[0] == "h" and b[1] == 1), os.path.splitext(f)[0].replace("_", " ").replace("-", " "))
                chunks = chunk_sections(blocks, dt)
                if not chunks: continue
                n_files += 1; doc = f"{key}/{rel}"
                for title, txt in chunks:
                    if looks_like_code(txt): dropped["code"] += 1; continue
                    norm = re.sub(r"\W+", " ", txt.lower()).split()
                    sig = hashlib.md5(" ".join(norm[:14]).encode()).hexdigest()      # near-duplicate = same first 14 words
                    if sig in seen: dropped["duplicate"] += 1; continue
                    seen.add(sig)
                    passages.append({"id": len(passages), "doc": doc, "repo": key, "topic": topic, "split": split_of(doc),
                                     "title": title, "url": f"https://github.com/{repo}/blob/{commit}/{rel}", "text": txt})
                    n_pass += 1
        manifest["sources"].append({"key": key, "repo": repo, "commit": commit, "license": lic, "topic": topic, "files": n_files, "passages": n_pass})
        print(f"{key:18s} {n_files:4d} files {n_pass:6d} passages")
    os.makedirs(os.path.join(ROOT, "data"), exist_ok=True)
    with gzip.open(os.path.join(ROOT, "data", "passages.jsonl.gz"), "wt", encoding="utf-8") as fh:
        for p in passages: fh.write(json.dumps(p, ensure_ascii=False) + "\n")
    manifest["dropped"] = dict(dropped); manifest["passages"] = len(passages); manifest["words"] = sum(len(p["text"].split()) for p in passages)
    manifest["docs"] = len({p["doc"] for p in passages})
    manifest["splits"] = {s: len({p["doc"] for p in passages if p["split"] == s}) for s in ("train", "val", "test")}
    json.dump(manifest, open(os.path.join(ROOT, "data", "manifest.json"), "w"), indent=1)
    print(json.dumps({k: v for k, v in manifest.items() if k != "sources"}))

if __name__ == "__main__": main()
