"""Train the dense retriever (JAX, CPU).  python scripts/train_dense.py
Training data: queries from TRAIN documents only + inverse-cloze pairs from train passages. Early stopping on VAL queries.
"""
import gzip, json, os, random, sys, time, collections
import numpy as np
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__))); sys.path.insert(0, ROOT)
import jax, jax.numpy as jnp, optax
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.decomposition import TruncatedSVD
from agentrag.text import terms, with_bigrams, index_text
from agentrag.lexical import LexicalIndex
from agentrag.metrics import per_query, summarize

D, MAXQ, MAXP, BATCH, EPOCHS, LR, TEMP = 128, 40, 320, 128, int(os.environ.get('EPOCHS', 14)), 2e-3, 0.05
ELR = float(os.environ.get('ELR', 0.05)); DROP = float(os.environ.get('DROP', 0.25)); TAG = os.environ.get('TAG', '')
random.seed(7); np.random.seed(7)
P = [json.loads(l) for l in gzip.open(f"{ROOT}/data/passages.jsonl.gz", "rt")]
N = len(P)
tok = lambda t: with_bigrams(terms(t))
ptext = [index_text(p) for p in P]
ptoks = [tok(t) for t in ptext]
df = collections.Counter(); [df.update(set(t)) for t in ptoks]
vocab = sorted(t for t, c in df.items() if c >= 2)
vid = {t: i for i, t in enumerate(vocab)}; V = len(vocab)
w = np.array([np.log(1 + N / df[t]) for t in vocab], dtype=np.float32); w /= w.mean()
print(f"[dense] passages={N} vocab={V}")

def to_ids(toks, cap):
    ids = [vid[t] for t in toks if t in vid]
    if len(ids) > cap: ids = sorted(ids, key=lambda i: -w[i])[:cap]
    return ids
def pad(rows, L):
    I = np.zeros((len(rows), L), np.int32); M = np.zeros((len(rows), L), np.float32)
    for r, ids in enumerate(rows):
        ids = ids[:L]; I[r, :len(ids)] = ids; M[r, :len(ids)] = w[ids] if len(ids) else 0
    return I, M

# ---------- LSA initialisation of term embeddings (unsupervised, uses corpus text only)
t0 = time.time()
X = TfidfVectorizer(analyzer=lambda t: t, vocabulary=vocab, sublinear_tf=True).fit_transform(ptoks)
svd = TruncatedSVD(D, random_state=7).fit(X)
E0 = svd.components_.T.astype(np.float32); E0 = E0 / (np.linalg.norm(E0, axis=1, keepdims=True) + 1e-6)
print(f"[dense] LSA init {time.time()-t0:.1f}s")

# ---------- training pairs (train docs only)
train_ids = {p["id"] for p in P if p["split"] == "train"}
Qtr = json.load(open(f"{ROOT}/data/queries_train.json"))
pairs = [(q["text"], q["passage"]) for q in Qtr if q["type"] in ("heading", "question", "faq")]
ict_src = [p for p in P if p["split"] == "train"]
import re
def ict_pair(p):
    sents = [s for s in re.split(r"(?<=[.!?])\s+", p["text"]) if len(s.split()) >= 5]
    if len(sents) < 2: return None
    s = random.choice(sents); rest = p["text"].replace(s, " ") if random.random() < 0.9 else p["text"]
    return s, index_text({"title": p["title"], "text": rest})
print(f"[dense] supervised pairs={len(pairs)}  ICT candidate passages={len(ict_src)}")
# hard negatives from BM25 (different section)
lex = LexicalIndex(LexicalIndex.build(ptext))
sec_of = {p["id"]: (p["doc"], p["title"]) for p in P}
def hard_neg(text, pos):
    s = lex.scores(lex.query_terms(text)); top = np.argsort(-s)[:15]
    c = [int(i) for i in top if sec_of[int(i)] != sec_of[pos] and P[int(i)]["split"] == "train"]
    return random.choice(c[:8]) if c else random.choice(list(train_ids))
neg_cache = {}
def sup_example(q, pos):
    key = (q, pos)
    if key not in neg_cache: neg_cache[key] = hard_neg(q, pos)
    return q, ptext[pos], ptext[neg_cache[key]]

# ---------- model
def init():
    k = jax.random.PRNGKey(7); kq, kp = jax.random.split(k)
    I = jnp.eye(D)
    return {"E": jnp.array(E0), "Wq": I + 0.01 * jax.random.normal(kq, (D, D)), "bq": jnp.zeros(D),
            "Wp": I + 0.01 * jax.random.normal(kp, (D, D)), "bp": jnp.zeros(D)}
def enc(params, I, M, side):
    h = (params["E"][I] * M[..., None]).sum(1) / jnp.maximum(M.sum(1, keepdims=True), 1e-6)
    W, b = (params["Wq"], params["bq"]) if side == "q" else (params["Wp"], params["bp"])
    z = h @ W + b; return z / jnp.sqrt((z * z).sum(-1, keepdims=True) + 1e-8)
def loss_fn(params, qI, qM, pI, pM, nI, nM):
    q = enc(params, qI, qM, "q"); p = enc(params, pI, pM, "p"); n = enc(params, nI, nM, "p")
    cand = jnp.concatenate([p, n], 0); logits = q @ cand.T / TEMP
    return optax.softmax_cross_entropy_with_integer_labels(logits, jnp.arange(q.shape[0])).mean()
sched = optax.cosine_decay_schedule(LR, EPOCHS * (len(pairs) + len(ict_src)) // BATCH + 10)
labels = lambda p: {k: ("E" if k == "E" else "W") for k in p}
opt = optax.multi_transform({"W": optax.adam(sched), "E": optax.adam(optax.scale_by_schedule(lambda c: ELR * sched(c)) if False else (lambda c: ELR * sched(c)))}, labels)
@jax.jit
def step(params, st, qI, qM, pI, pM, nI, nM):
    l, g = jax.value_and_grad(loss_fn)(params, qI, qM, pI, pM, nI, nM)
    up, st = opt.update(g, st, params); return optax.apply_updates(params, up), st, l

# ---------- validation (heading+question+faq val queries, full-corpus ranking)
Qv = [q for q in json.load(open(f"{ROOT}/data/queries_val.json")) if q["type"] != "keyword"]
def embed_all(params, texts, side, cap):
    out = []
    for i in range(0, len(texts), 512):
        I, M = pad([to_ids(tok(t), cap) for t in texts[i:i + 512]], cap if side == "p" else MAXQ)
        out.append(np.array(enc(params, jnp.array(I), jnp.array(M), side)))
    return np.concatenate(out)
def validate(params):
    Pm = embed_all(params, ptext, "p", MAXP); Qm = embed_all(params, [q["text"] for q in Qv], "q", MAXQ)
    S = Qm @ Pm.T; rows = [per_query(list(np.argsort(-S[i])[:10]), q["gold"]) for i, q in enumerate(Qv)]
    m = summarize(rows, n_boot=50); return m["nDCG"][0], m, Pm

params = init(); st = opt.init(params)
v0, m0, _ = validate(params); print(f"[dense] epoch 0 (LSA init)  val nDCG@10={v0:.3f} R@1={m0['R1'][0]:.3f} R@10={m0['R10'][0]:.3f}")
best = (v0, params, None, 0)
for ep in range(1, EPOCHS + 1):
    t0 = time.time(); ex = [sup_example(q, p) for q, p in pairs]
    for p in ict_src:
        r = ict_pair(p)
        if r: ex.append((r[0], r[1], ptext[random.choice(ict_src)["id"]]))
    random.shuffle(ex); tot = 0; nb = 0
    for i in range(0, len(ex) - BATCH + 1, BATCH):
        b = ex[i:i + BATCH]
        def dropout(toks): return [t for t in toks if random.random() > DROP] or toks
        qI, qM = pad([to_ids(dropout(tok(q)), MAXQ) for q, _, _ in b], MAXQ)
        pI, pM = pad([to_ids(tok(p), MAXP) for _, p, _ in b], MAXP); nI, nM = pad([to_ids(tok(n), MAXP) for _, _, n in b], MAXP)
        params, st, l = step(params, st, *(jnp.array(x) for x in (qI, qM, pI, pM, nI, nM))); tot += float(l); nb += 1
    v, m, Pm = validate(params)
    print(f"[dense] epoch {ep:2d} loss={tot/nb:.3f} val nDCG@10={v:.3f} R@1={m['R1'][0]:.3f} R@10={m['R10'][0]:.3f} ({time.time()-t0:.0f}s)")
    if v > best[0]: best = (v, params, Pm, ep)
    elif ep - best[3] >= 3: print("[dense] early stop"); break
v, params, Pm, ep = best
if Pm is None: Pm = validate(params)[2]
print(f"[dense] best epoch {ep} val nDCG@10={v:.3f}")
np.savez_compressed(f"{ROOT}/data/dense_params{TAG}.npz", d_vocab=np.array(vocab), d_w=w, d_E=np.array(params["E"], dtype=np.float16),
    d_Wq=np.array(params["Wq"]), d_bq=np.array(params["bq"]), d_Wp=np.array(params["Wp"]), d_bp=np.array(params["bp"]), d_P=Pm.astype(np.float16))
print(f"[dense] saved data/dense_params{TAG}.npz")
