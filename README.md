# AgentRAG‑Pro

**Production retrieval‑augmented answering over open ML documentation — with a reinforcement‑learned tool‑selection policy, calibrated abstention, privacy‑by‑design, tamper‑evident models and an audit trail. Runs on Vercel (Frankfurt, `fra1`) with a numpy‑only runtime.**

> This is the production successor of the AgentRAG‑RL pilot (40 hand‑written passages). The pilot is closed; this repository contains **no pilot code, no pilot corpus and no report**. Everything below was re‑built on a large real corpus and **evaluated on held‑out documents**. Where a result is disappointing, this README says so.

---

## 1. What problem does it solve?

Teams that build with ML libraries (Transformers, PEFT, TRL, scikit‑learn, PyTorch, Gymnasium, Stable‑Baselines3, Diffusers, FastAPI …) lose hours finding the *right section* of documentation. A search box is not enough, and an LLM that answers from memory hallucinates APIs. In Germany/EU there are additional hard requirements: **data sovereignty, GDPR data minimisation, auditability, supply‑chain integrity and the ability to say “I don’t know”**.

AgentRAG‑Pro answers a question only from retrieved, licensed, citable passages, tells you **which retrieval tool it chose and why**, refuses out‑of‑scope questions, and leaves an audit trail that contains no personal data.

## 2. Data

| | |
|---|---|
| Sources | 13 open‑source documentation repositories, pinned to exact git commits (`data/manifest.json`) |
| Licences | Apache‑2.0 (transformers, course, peft, trl, diffusers) · BSD‑3 (scikit‑learn, pytorch tutorials) · MIT (others). Texts in `data/licenses/`, attribution in `NOTICE` |
| Size | **8,333 passages · 1,733 documents · ≈ 984 k words** (40–190 word, heading‑aware chunks) |
| Cleaning | 476 code‑like chunks and 343 near‑duplicates dropped; changelogs, release notes and translations excluded |
| Topics | llm · ml · dl · rl · genai · serving |
| **Split** | **by document** (SHA‑1 of path): 1,195 train / 188 val / **350 test docs**. A test document never contributes a labelled training example |

Reproduce: `scripts/fetch_sources.sh` (pinned sparse clones) → `scripts/ingest.py`.

## 3. System

```mermaid
flowchart LR
  U[Client / UI] -->|HTTPS| V[Vercel Edge · fra1]
  V --> A[api/index.py · WSGI]
  A --> AUTH[API key · rate limit · size limit]
  AUTH --> PII[PII redaction<br/>email · IBAN · phone · IP · keys]
  PII --> DE{German?}
  DE -- yes --> GL[DE→EN technical glossary]
  DE -- no --> FE
  GL --> FE[Feature extraction<br/>BM25 confidence · dense max-cos · coverage · router P(ood)]
  FE --> POL[[RL policy<br/>argmax Q(state, tool)]]
  POL -->|ABSTAIN| AB[Refuse: out of scope]
  POL --> T1[BM25] & T2[DENSE] & T3[HYBRID] & T4[RERANK] & T5[PRF+RERANK]
  T1 & T2 & T3 & T4 & T5 --> R[Top-k cited passages<br/>URL · licence]
  R --> LIVE[opt-in live retrieval<br/>allow-listed HTTPS only]
  R --> GEN{LLM configured?}
  GEN -- no --> EX[Extractive answer + citations]
  GEN -- yes --> LLM[OpenAI-compatible EU LLM] --> GATE{Groundedness gate}
  GATE -- pass --> ANS[LLM answer]
  GATE -- fail --> EX
  EX & ANS & AB --> AUD[(Audit log<br/>keyed hash only)]
```

**Why one numpy engine?** Training, evaluation and serving import the *same* `agentrag/engine.py`, so what was measured is what runs. Heavy libraries (JAX, scikit‑learn) are training‑only; the deployed bundle is ≈ 26 MB of model files (dense embeddings int8-quantised) + numpy.

### Retrieval tools (all in `agentrag/engine.py`)

| Tool | What it is |
|---|---|
| `BM25` | Inverted index over 34,881 stemmed terms, pre‑computed posting weights |
| `DENSE` | Two‑tower retriever (JAX), LSA‑initialised, 128‑d, trained with in‑batch + BM25 hard negatives and inverse‑cloze pairs. **No pretrained transformer was available in the build sandbox** – see limitations |
| `HYBRID` | Weighted reciprocal‑rank fusion (BM25 ×1.5, k = 10; weights tuned on validation + a 48‑question dev set only) |
| `RERANK` | Hybrid top‑40 re‑scored by a gradient‑boosted learning‑to‑rank model (15 features, exported to numpy) |
| `PRF_RERANK` | RM3‑style pseudo‑relevance feedback, then rerank |
| `ABSTAIN` | Return nothing; query is outside the indexed domain |

### The reinforcement‑learned policy (`agentrag/policy.py`, `scripts/train_policy.py`)

A contextual bandit solved with tabular Q‑learning. **State** (324 buckets): router P(out‑of‑domain), BM25 confidence, dense max‑cosine, query length, query‑term coverage. **Actions**: the six tools above. **Reward**: `nDCG@10 − λ·latency_ms` for retrieval; `+1` for abstaining on an out‑of‑domain query, `−0.5` for answering one, `−0.25` for abstaining on an in‑domain query. Rewards come from **validation‑split** queries (retrievers/reranker were fit on train, so train rewards would be optimistic) with shrinkage towards the global mean, chosen by 5‑fold CV. The policy table and per‑tool measured latencies are in `agentrag/model/policy.json`; the UI shows the Q‑values for every query.

## 4. Results — measured on held‑out test documents

Index = all 8,333 passages. Relevance = *the correct section* (all chunks of the gold heading). 95 % bootstrap CIs. Full table: `eval/results.json`, chart: `docs/img/results_ndcg.png`.

![nDCG@10](docs/img/results_ndcg.png)

| Query set (n) | What it is | R@1 | R@5 | R@10 | nDCG@10 [95 % CI] | BM25 alone nDCG | Oracle tool* |
|---|---|---|---|---|---|---|---|
| **Natural questions (82)** | written by Claude *without looking at retrieval output*, for randomly sampled test passages | **0.49** | 0.76 | **0.79** | **0.61** [0.53, 0.70] | 0.64 | 0.73 |
| Heading → section (700) | synthetic: the section title is the query | 0.34 | 0.59 | 0.66 | 0.456 [0.42, 0.49] | 0.456 | 0.56 |
| Question form (700) | synthetic: templated question from the heading | 0.34 | 0.58 | 0.66 | 0.450 [0.42, 0.48] | 0.447 | 0.56 |
| FAQ (64) | questions the docs themselves pose | 0.33 | 0.58 | 0.66 | 0.47 [0.38, 0.58] | 0.50 | 0.58 |
| Keyword (700) | rare terms from the passage (**easy – sanity check only**) | 0.92 | – | 0.99 | 0.876 | 0.897 | 0.93 |

\* Oracle = best of the five tools chosen *per query with hindsight*; it is an upper bound, not an achievable number.

**Latency** (single CPU core, end to end incl. policy): p50 ≈ 3 ms, p95 ≈ 5–8 ms; cold start ≈ 0.5 s model load.

**Abstention (out‑of‑domain)** – 90 hand‑written queries: *far* (recipes, travel, bureaucracy; n = 50) **54 %** correctly refused; *near* (other programming/IT topics; n = 40) **32.5 %**. False‑abstain on in‑domain test queries: **1.4 – 3 %**.

**German (cross‑lingual consistency, n = 30)**: German query retrieves the same top section as its English twin within top‑5 in **76.7 %** of cases with the glossary vs 0 % without. This is consistency, not accuracy, and the glossary and pairs were written by the same author (optimistic).

### How to read these numbers — honestly

* **What a realistic user should expect:** for a natural question about these libraries, the right *section* is in the top‑10 roughly **3 times out of 4** (R@10 0.79, n = 82, CI wide) and first about **half** the time. Section‑level matching across 8 k passages is a hard task; the synthetic sets are harder than real questions because the query shares little vocabulary with the body.
* **The RL policy does not beat the best single tool.** It matches BM25 within noise (e.g. nDCG 0.613 vs 0.636 on natural questions, CIs overlap) while routing ~35 % of queries to HYBRID, ~6–12 % to RERANK and ~50–60 % to BM25. The oracle (0.73) shows the *headroom* exists, but the state features available before retrieval cannot predict which tool wins well enough. What the policy does add: calibrated abstention, an explainable per‑query choice and a cost‑aware framework.
* **The learned dense retriever is weak** (nDCG 0.36 alone). Without pretrained transformer weights it cannot compete with BM25 on technical text. **This is the #1 lever for production**: plug in an EU‑hosted embedding model (see §7).
* **Abstention is only partial.** It reliably blocks some clearly foreign queries but misses many. For production, enable the LLM groundedness gate, which refuses when passages do not support an answer.
* **Evaluation hygiene.** The natural‑question and OOD test sets were frozen before any tuning; fusion weights and policy used only validation/dev data. The OOD test was run once before and once after a (no‑effect) policy‑prior change — both runs are kept (`eval/results_run1_ood15.json`). The 48 dev questions appear in `results.json` but are labelled as tuning data. The author‑written sets are small (82) and were written by the same model family that built the system; they are an estimate, not a benchmark.
* **Not measured:** real user traffic, answer faithfulness of an actual LLM (the gate is unit‑tested with a mocked endpoint), live retrieval (mocked), German accuracy against gold labels.

## 5. German / EU‑grade features (not a translation layer)

| Requirement | Implementation | Verified |
|---|---|---|
| Data sovereignty | Vercel region `fra1`; LLM via any **OpenAI‑compatible** endpoint (EU‑hosted Mistral, Aleph Alpha, self‑hosted vLLM/Ollama) – no vendor lock‑in | config only; not run against a live LLM |
| GDPR data minimisation | PII redaction (email, IBAN, card, phone, IP, API keys) **before** processing, logging or any external call; queries are never stored | `tests/test_all.py` |
| Auditability / traceability | structured JSON audit line per decision: request‑id, keyed HMAC of redacted query, tool, state, latency, model fingerprint – **no raw query** | tests |
| Supply‑chain / model integrity | SHA‑256 manifest of every model artefact verified at start‑up; service refuses to run if tampered (`/api/ready` → 503) | tampering test |
| Explainability | every response carries the policy state, Q‑values, signals, tool, citations, source URL and licence | UI + API |
| Hallucination control | LLM answers must cite passages and be lexically supported sentence‑by‑sentence, else fall back to extractive | unit tests (mock) |
| Open‑source licence compliance | per‑passage licence in every result; `NOTICE`, `data/licenses/` | – |
| Security | optional API keys (constant‑time compare), rate limit, body‑size cap, strict security headers, CSP, no raw errors | tests |
| Observability | `/api/health`, `/api/ready`, `/api/metrics` (JSON + Prometheus), `/api/openapi.json`, `/api/model` | tests |
| Cross‑lingual | German technical glossary with compound splitting → retrieval over the English corpus | consistency eval |
| Freshness | opt‑in **live retrieval** from an operator allow‑list of HTTPS pages (`LIVE_SOURCES`), plus a **weekly re‑index workflow** that retrains, re‑evaluates and opens a PR only if the evaluation gate passes | live: mocked; workflow: not run here |

> Regulatory note: this repo gives engineering controls that *support* GDPR / EU AI Act documentation (see `docs/MODEL_CARD.md`, `COMPLIANCE.md`). It is not legal advice and does not by itself make a deployment compliant.

## 6. Deploy on Vercel

```bash
npm i -g vercel
vercel link
# optional – set in Project → Settings → Environment Variables
#   API_KEYS=key1,key2          AUDIT_SALT=<long random>      RATE_LIMIT_PER_MIN=60
#   LLM_BASE_URL=https://…/v1   LLM_API_KEY=…   LLM_MODEL=…      (enables grounded generation)
#   LIVE_SOURCES=https://docs.example.org/page1,https://…          (enables live retrieval)
vercel --prod
```

`vercel.json` pins the function to **`fra1`**, bundles `agentrag/**` and rewrites `/api/*` to the WSGI function; `public/` is the UI. Serverless caveats: metrics and the rate limiter are per warm instance (use a gateway/WAF or Upstash for global limits); logs go to Vercel log drains.

Local: `pip install numpy gunicorn && gunicorn -b :8080 agentrag.web:app` (UI is static in `public/`), or `docker build -t agentrag-pro . && docker run -p 8080:8080 agentrag-pro`. **I could not run a real Vercel deploy or Docker build in the build sandbox**; the WSGI app, tests and config were verified locally only.

## 7. Making it more accurate (what to do next)

1. **Dense/embedding stage:** replace `DENSE` by an EU‑hosted or self‑hosted embedding model (e.g. multilingual‑e5/bge‑m3 behind vLLM or an OpenAI‑compatible `/embeddings`) and a cross‑encoder reranker. This is the largest expected gain, particularly for German and for natural questions. *Not measured here – no pretrained weights were reachable.*
2. **Real query logs → training data.** The policy and LTR currently learn from synthetic + ~1 k validation queries; feedback from real users would remove the synthetic gap.
3. **Bigger, broader OOD set** and an LLM‑based relevance judge for abstention.
4. Contextual‑bandit features after a first retrieval pass (score distributions) to let the policy actually beat BM25.

## 8. Repository map

```
agentrag/            engine · lexical · dense · router · policy · runtime · web (WSGI) · privacy · audit · llm · live · glossary
agentrag/model/      lexical.npz · dense.npz · ltr.json · router.npz · policy.json · passages · MANIFEST.json (SHA-256) · eval_results.json
api/index.py         Vercel entry          public/   UI
scripts/             fetch_sources.sh · ingest · make_queries · make_ood · train_dense · build_index · quantize_dense · train_ltr · train_router · train_policy · evaluate · make_manifest · rebuild_all.sh
eval/                frozen blind sets (author questions, OOD, German pairs, dev) + results.json
tests/               24 tests (privacy, integrity, API, auth, rate limit, LLM gate, live, glossary, eval gate)
docs/                MODEL_CARD.md · DATA_SHEET.md · img/
.github/workflows/   ci.yml · reindex.yml (weekly, gated)
```

Rebuild everything: `pip install -r requirements-train.txt && scripts/rebuild_all.sh`. Tests: `pip install numpy pytest && pytest -q`.

## 9. Negative results kept on purpose

* Prepending ancestor headings to passages lowered BM25 nDCG@10 on validation (0.446 → 0.436): reverted.
* A logistic‑regression reranker and a gradient‑boosted reranker both failed to beat plain hybrid fusion on validation.
* Equal‑weight RRF hurt human‑style questions (dev nDCG 0.63 vs 0.70 for BM25) because the dense tower is weak; hence BM25‑weighted fusion.
* Learned router flags only ~40 % of foreign queries; abstention therefore combines router + retrieval signals through the RL policy, still imperfect.

## 10. Licence

Code: MIT (see `LICENSE`). Documentation passages remain under their original licences (`NOTICE`).
