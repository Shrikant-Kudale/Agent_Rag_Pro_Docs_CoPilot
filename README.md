<div align="center">

# 🤖 AgentRAG‑Pro

### A smart documentation assistant that picks the best way to search, shows its work, and says "I don't know" when it should

**Version 2.0.0 · December 2026 · Author: Shrikant Subhash Kudale**

<br/>

![Python](https://img.shields.io/badge/Python-3.12-3776AB?style=for-the-badge&logo=python&logoColor=white)
![NumPy](https://img.shields.io/badge/NumPy-runtime-013243?style=for-the-badge&logo=numpy&logoColor=white)
![JAX](https://img.shields.io/badge/JAX-training-5C6BC0?style=for-the-badge)
![scikit-learn](https://img.shields.io/badge/scikit--learn-reranker-F7931E?style=for-the-badge&logo=scikitlearn&logoColor=white)
![Matplotlib](https://img.shields.io/badge/Matplotlib-charts-11557C?style=for-the-badge)

![Vercel](https://img.shields.io/badge/Vercel-Frankfurt%20fra1-000000?style=for-the-badge&logo=vercel&logoColor=white)
![Docker](https://img.shields.io/badge/Docker-ready-2496ED?style=for-the-badge&logo=docker&logoColor=white)
![GitHub Actions](https://img.shields.io/badge/GitHub%20Actions-CI%20%2B%20re--index-2088FF?style=for-the-badge&logo=githubactions&logoColor=white)
![OpenAPI](https://img.shields.io/badge/OpenAPI-3.0-6BA539?style=for-the-badge&logo=openapiinitiative&logoColor=white)
![Prometheus](https://img.shields.io/badge/Prometheus-metrics-E6522C?style=for-the-badge&logo=prometheus&logoColor=white)

![RAG](https://img.shields.io/badge/Retrieval--Augmented-Generation-8E44AD?style=for-the-badge)
![RL](https://img.shields.io/badge/Reinforcement-Learning-C0392B?style=for-the-badge)
![BM25](https://img.shields.io/badge/BM25-search-16A085?style=for-the-badge)
![GDPR](https://img.shields.io/badge/EU-GDPR%20oriented-003399?style=for-the-badge)
![Tests](https://img.shields.io/badge/tests-24%20passed-2EA44F?style=for-the-badge&logo=pytest&logoColor=white)
![License](https://img.shields.io/badge/license-MIT-F1C40F?style=for-the-badge)

</div>

---

## 📌 In one minute

**What is it?** A search‑and‑answer assistant for the documentation of popular AI and machine‑learning libraries (Transformers, PEFT, TRL, scikit‑learn, PyTorch, Gymnasium, Stable‑Baselines3, Diffusers, FastAPI and more).

**What makes it different?**

- 🧭 **It chooses how to search.** A small reinforcement‑learning "decision maker" picks the best search method for each question, or decides not to answer.
- 🔎 **It shows its work.** Every answer comes with the source page, the licence, and which method was used.
- 🙅 **It can say "I don't know".** Questions about cooking or travel are refused instead of answered with nonsense.
- 🔒 **It protects privacy.** Emails, phone numbers, IBANs and similar data are removed before anything is processed or logged.
- 🇪🇺 **It fits European needs.** Hosted in Frankfurt, auditable, tamper‑evident, and able to use any EU‑hosted language model.
- ⚡ **It is fast and small.** About 3 milliseconds per question, a 26 MB model, and it runs as a single Vercel function.

**Who is it for?** Developers who lose time hunting through documentation, teams that need an auditable assistant, and anyone studying how to build a trustworthy retrieval system.

### ✅ Key numbers (tested on documents the system never saw during training)

| What we measured | Result |
|---|---|
| Documentation passages searched | **8,333** from **13** open‑source projects |
| Right section shown **first** (82 natural questions) | **49 %** |
| Right section within the **top 10** | **79 %** |
| Time per question | about **3 ms** |
| Out‑of‑topic questions correctly refused | **54 %** far off‑topic · **32.5 %** near off‑topic |
| Good questions wrongly refused | about **1.4 %** |
| Automated tests | **24 passed** |

> 💡 **Honest summary:** the system finds the right section most of the time, but the "smart decision maker" is only *as good as* the best simple method (BM25), not better. This README explains why and how to improve it.

---

## 🧭 Contents

1. [The problem in plain words](#1-the-problem-in-plain-words)
2. [How it works](#2-how-it-works)
3. [The data](#3-the-data)
4. [The technology inside](#4-the-technology-inside)
5. [Results in plain words](#5-results-in-plain-words)
6. [Honest limits](#6-honest-limits)
7. [Privacy, security and the EU angle](#7-privacy-security-and-the-eu-angle)
8. [Deploy it](#8-deploy-it)
9. [Reproduce and explore](#9-reproduce-and-explore)
10. [References and licence](#10-references-and-licence)

---

## 1. The problem in plain words

Imagine a huge library with thousands of manuals written by different teams. You ask, *"How do I fine‑tune a model with LoRA?"* and need the one right page. Three things make that hard:

- 🗣️ **People and manuals use different words.** You say "load a model in 8 bit"; the manual says "quantization".
- 📚 **The same idea appears in many places.** LoRA is explained in four different projects, so the system must rank *sections*, not whole books.
- 🚫 **It must know its limits.** The library only covers machine learning. "What is the capital of Australia?" should get *"outside my knowledge"*, not a random paragraph.

On top of that, many companies in Germany and the EU have strict rules: data must stay protected, decisions must be traceable, and software files must not be tampered with. AgentRAG‑Pro treats those rules as **built‑in requirements**, not extras.

> 🎯 **The goal, in one sentence:** *Given a question about machine‑learning software, return the right documentation section, say how it was found, refuse if it is out of scope, and do it in milliseconds, without leaking personal data, in a way that can be audited.*

### Questions this project answers

1. **Accuracy:** How well can it find the right section on documents it has never seen?
2. **Smart choice:** Does a learned "decision maker" beat simply using the best search method?
3. **Refusing:** Can it refuse off‑topic questions without refusing good ones?
4. **Cost:** Is it cheap and fast enough for serverless hosting?
5. **Trust:** Can privacy, logging and integrity controls be built *and tested*?

The answers are in [Section 5](#5-results-in-plain-words).

---

## 2. How it works

Every question goes through the same steps. Think of it as a careful librarian.

| Step | What happens | Why |
|---|---|---|
| 1️⃣ Safety check | API key, rate limit, size limit | Stop abuse |
| 2️⃣ Privacy | Emails, phones, IBANs, IPs and keys are replaced by placeholders | Protect people |
| 3️⃣ Language | German questions are translated with a technical glossary | Reach German users |
| 4️⃣ Decide | The RL policy picks one of 5 search methods, or **refuse** | Best method per question |
| 5️⃣ Search | The chosen method returns the top passages | Find evidence |
| 6️⃣ Answer | Best sentences with citations, or an optional checked LLM answer | Trustworthy output |
| 7️⃣ Log | A record with **no raw question** is written | Auditability |

### Architecture

```mermaid
flowchart LR
    subgraph CLIENT["Client"]
        UI["Static UI<br/>public"]
        API_USER["API consumers"]
    end
    subgraph VERCEL["Vercel function, region fra1"]
        direction TB
        W["WSGI app<br/>api/index.py"]
        SEC["API key check<br/>rate limit<br/>body size limit<br/>security headers"]
        PRIV["PII redaction"]
        GLS["German glossary"]
        POL["RL policy"]
        ENG["Retrieval engine<br/>numpy only"]
        GATE["Groundedness gate"]
        AUD["Audit logger"]
        MAN["Model manifest<br/>SHA 256 check at start"]
    end
    subgraph OPT["Optional, off by default"]
        LLM["EU hosted LLM<br/>OpenAI compatible"]
        LIVE["Allow listed HTTPS pages"]
    end
    UI --> W
    API_USER --> W
    W --> SEC --> PRIV --> GLS --> POL --> ENG
    ENG --> GATE
    GATE -.-> LLM
    ENG -.-> LIVE
    GATE --> AUD
    MAN --> ENG
    AUD --> LOGS[("Log drain<br/>keyed hash only")]
```

### Life of one request

```mermaid
sequenceDiagram
    autonumber
    participant U as Client
    participant A as API layer
    participant P as Privacy
    participant R as Policy and router
    participant E as Engine
    participant G as Answer and gate
    participant L as Audit log
    U->>A: POST api search with query
    A->>A: verify API key, rate limit, size
    A->>P: redact email, IBAN, phone, IP, keys
    P->>R: redacted query, German terms translated
    R->>E: signals to state, then best action
    alt action is ABSTAIN
        E-->>G: no passages
        G-->>U: refusal, out of scope
    else retrieval tool chosen
        E->>E: run BM25, dense, hybrid or rerank
        E-->>G: top k passages with URL and licence
        G->>G: extractive answer, or LLM plus gate
        G-->>U: answer, citations, tool, Q values
    end
    G->>L: request id, keyed hash, tool, state, latency, model fingerprint
```

### Code structure

```mermaid
classDiagram
    class Service {
        +search(query, k, tool, use_llm, use_live)
        +metrics()
        -manifest
    }
    class Engine {
        +context(query)
        +run(ctx, tool)
        -rrf_scores()
        -ltr_score()
    }
    class LexicalIndex { +scores(terms) +prf_terms() }
    class DenseModel { +encode(text, side) +scores(vec) }
    class Router { +predict(text) }
    class Policy { +state(features) +act(features) }
    class Privacy { +redact(text) +pseudonym(text) }
    class LLMGate { +generate() +grounded() }
    class Live { +live_search() }
    Service --> Engine
    Service --> Router
    Service --> Policy
    Service --> Privacy
    Service --> LLMGate
    Service --> Live
    Engine --> LexicalIndex
    Engine --> DenseModel
```

### API endpoints

| Endpoint | Purpose |
|---|---|
| `POST /api/search` | Ask a question → answer, sources, chosen method |
| `GET /api/health` · `GET /api/ready` | Is it alive? Is the model intact? (`ready` gives 503 if files were altered) |
| `GET /api/metrics` | Usage numbers (JSON or Prometheus) |
| `GET /api/model` · `GET /api/openapi.json` | Model info and API description |

---

## 3. The data

### Where it comes from

All text comes from **13 open‑source documentation repositories** with permissive licences (Apache‑2.0, BSD‑3, MIT), downloaded at **exact pinned versions** so results are reproducible.

| Area | Projects | Passages |
|---|---|---|
| 🧠 Language models | Transformers, HF Course, PEFT, TRL | 4,212 |
| 🎨 Generative AI | Diffusers, Generative‑AI‑for‑Beginners | 1,435 |
| 📊 Classic ML | scikit‑learn, ML‑For‑Beginners | 1,177 |
| 🌐 Serving | FastAPI | 786 |
| 🔬 Deep learning | PyTorch tutorials, AI‑For‑Beginners | 481 |
| 🎮 Reinforcement learning | Stable‑Baselines3, Gymnasium | 242 |

Total: **8,333 passages · 1,733 documents · about 984,000 words**. Exact commits and licences are in `data/manifest.json`; licence texts are in `data/licenses/`; credits are in `NOTICE`. Every answer shows its source link and licence.

![Corpus composition](docs/img/fig_corpus.png)

```mermaid
pie showData
    title Passages by topic
    "llm" : 4212
    "genai" : 1435
    "ml" : 1177
    "serving" : 786
    "dl" : 481
    "rl" : 242
```

### How the raw text became clean passages

```mermaid
flowchart LR
    A["Pinned git clones<br/>13 repositories"] --> B["Parse<br/>md, mdx, rst"]
    B --> C["Heading aware chunking<br/>40 to 190 words"]
    C --> D{"Quality filters"}
    D -->|"476 code like chunks"| X1["dropped"]
    D -->|"343 near duplicates"| X2["dropped"]
    D -->|"changelogs, release notes,<br/>translations"| X3["excluded at path level"]
    D -->|"pass"| E["8,333 passages"]
    E --> F["SHA 1 of document path<br/>decides the split"]
    F --> G["train 1,195 docs"]
    F --> H["val 188 docs"]
    F --> I["test 350 docs"]
```

Pages are cut into 40–190 word pieces under their headings. Code‑only pieces and near‑duplicates are removed.

### A fair exam: the train / validation / test split

Like a student who must not see the exam questions in advance, the system is **trained on 70 % of the documents, tuned on 10 %, and tested on the final 20 %**. The split is by *document*, so a test document never leaks into training.

```mermaid
erDiagram
    DOCUMENT ||--|{ PASSAGE : "is chunked into"
    DOCUMENT {
        string path
        string repo
        string topic
        string split "train, val or test, from SHA 1 of path"
    }
    PASSAGE {
        int id
        string title "heading path"
        string text
        string url "pinned commit link"
    }
    PASSAGE ||--o{ QUERY : "gold target of"
    QUERY {
        string text
        string type "heading, question, keyword, faq, human"
        int[] gold "all chunks of the gold section"
    }
    QUERY }o--|| SPLIT : "belongs to"
    SPLIT {
        string name "inherited from the document"
    }
```

### Test questions

A result counts as correct if it is **in the same section** as the page the question was written for.

| Question set | Size (test) | What it is |
|---|---|---|
| ✍️ **Natural questions** | 82 | Realistic questions written for random test passages **before any tuning**. Our best estimate of real use. |
| 🧩 Question form / Heading | 700 + 700 | Auto‑generated from headings. Harder than real questions. |
| 🔑 Keyword | 700 | Rare words from a passage. Easy; a sanity check only. |
| ❓ FAQ | 64 | Questions the docs ask themselves |
| 🚫 Off‑topic | 50 far + 40 near | Cooking, travel, bureaucracy (far) and other IT or maths (near) |
| 🇩🇪 German pairs | 30 | German question plus its English twin |

---

## 4. The technology inside

### 4.1 Five search methods and one "refuse" option

| Method | In simple words |
|---|---|
| **BM25** | Classic keyword search. Fast and surprisingly strong. |
| **DENSE** | A small neural network that matches *meaning*. Trained from scratch. |
| **HYBRID** | Blends BM25 and DENSE, trusting BM25 a bit more (×1.5). |
| **RERANK** | Takes the top 40 hybrid results and re‑orders them with a learned scoring model (120 decision trees). |
| **PRF_RERANK** | Adds useful words from the best results to the question, searches again, then re‑orders. |
| **ABSTAIN** | "This is outside my knowledge." |

### 4.2 How the system is trained

```mermaid
flowchart TB
    subgraph DATA["Data"]
        P["Passages<br/>8,333"]
        QT["Train queries 14,226"]
        QV["Validation queries 1,511"]
        OO["Out of domain queries"]
    end
    subgraph FIT["Fit on TRAIN documents"]
        BM["BM25 index<br/>34,881 terms"]
        DN["Dense two tower<br/>JAX, 128 dim"]
        LT["GBM reranker<br/>120 trees"]
        RT["Char n gram router<br/>MLP"]
    end
    subgraph TUNE["Fit or tuned on VALIDATION"]
        FU["Fusion weights<br/>BM25 x1.5, k 10"]
        PO["Q learning policy<br/>324 states x 6 actions"]
    end
    subgraph TEST["Frozen TEST documents"]
        EV["Blind evaluation<br/>bootstrap CIs"]
    end
    P --> BM
    P --> DN
    QT --> DN
    QT --> LT
    QT --> RT
    OO --> RT
    BM --> FU
    DN --> FU
    QV --> FU
    FU --> PO
    LT --> PO
    RT --> PO
    OO --> PO
    QV --> PO
    PO --> EV
```

The decision maker is trained on the **validation** set on purpose. The other models already saw the training questions, so scoring them there would make them look better than they are.

### 4.3 The decision maker (reinforcement learning)

For each question the policy looks at a few quick signals, such as how confident BM25 is, how long the question is, and whether it looks off‑topic. It then picks the method with the best expected reward. This is a **contextual bandit**, a one‑step version of reinforcement learning, solved with Q‑learning.

```mermaid
stateDiagram-v2
    direction LR
    [*] --> Observe
    Observe : Observe cheap signals
    Observe --> Discretise
    Discretise : Map to one of 324 states
    Discretise --> Act
    Act : argmax over Q of state and tool
    Act --> Retrieve : BM25, DENSE, HYBRID, RERANK or PRF_RERANK
    Act --> Refuse : ABSTAIN
    Retrieve --> Reward : nDCG at 10 minus lambda times latency
    Refuse --> Reward : plus 1 if out of domain, minus 0.25 if in domain
    Reward --> Update : Q moves toward the observed reward
    Update --> [*]
```

| Part | Meaning |
|---|---|
| **State** | 324 situations built from 5 signals (off‑topic score, BM25 confidence, dense similarity, question length, word coverage) |
| **Actions** | The 5 search methods + refuse |
| **Reward** | Better ranking is good, slower is slightly bad. Refusing an off‑topic question is +1; refusing a good one is −0.25. |
| **Training data** | 1,511 validation questions + 329 off‑topic examples |

### 4.4 Checked answers (groundedness gate)

By default the system shows the best matching sentences with citation numbers. If you connect a language model, its answer is shown **only if every sentence cites a passage and is supported by that passage**. Otherwise the system falls back to the safe extractive answer.

```mermaid
flowchart TD
    A["Top k passages"] --> B{"LLM configured<br/>and requested?"}
    B -->|"no"| E["Extractive answer<br/>best sentences with citation numbers"]
    B -->|"yes"| C["OpenAI compatible chat call<br/>temperature 0, passages numbered"]
    C -->|"error or timeout"| E
    C --> D{"Every sentence cites a valid passage<br/>and 60 percent of its content terms<br/>appear in the cited passages?"}
    D -->|"yes"| F["Return LLM answer"]
    D -->|"no, or INSUFFICIENT_CONTEXT"| E
```

### 4.5 Technical details (for specialists)

<details>
<summary><b>Click to expand the formulas and hyper‑parameters</b></summary>

**BM25** with k₁ = 1.2, b = 0.75:

$$\mathrm{score}(q,d)=\sum_{t\in q}\mathrm{IDF}(t)\,\frac{f_{t,d}\,(k_1+1)}{f_{t,d}+k_1\left(1-b+b\,\frac{|d|}{\overline{|d|}}\right)}$$

**Dense retriever:** two‑tower model over 94,659 stemmed unigrams and bigrams, 128 dimensions, initialised by LSA, trained with InfoNCE (temperature 0.05, batch 128, in‑batch plus BM25 hard negatives, inverse‑cloze pairs, token dropout 0.4). Early stopping at epoch 2 (validation nDCG@10 0.406). Embeddings are stored as int8 for serving (max error 0.0028).

**Weighted reciprocal rank fusion:**

$$\mathrm{RRF}(d)=\sum_{r\in\{\text{BM25},\text{dense}\}}\frac{w_r}{k+\mathrm{rank}_r(d)},\qquad w_{\text{BM25}}=1.5,\;w_{\text{dense}}=1.0,\;k=10$$

**Reranker:** gradient‑boosted trees (depth 4, 120 trees, learning rate 0.1) on 15 features: lexical (BM25 score, rank, coverage, IDF coverage, length), dense (cosine, rank, gap), agreement (fused score, in both top‑10 lists, BM25 gap), parent‑document scores and same‑document candidate count, topic agreement.

**Off‑topic router:** character 2–4‑gram TF‑IDF → MLP (128, 64) → 6 topics + `ood`. Alone it flags only 44 % of far and 32.5 % of near off‑topic queries, so it is just one input to the policy.

**Policy:** reward = nDCG@10 − 0.004 × latency(ms); +1 / −0.5 for abstaining / answering an off‑topic query; −0.25 for abstaining on an in‑domain query; 25 % assumed off‑topic traffic; shrinkage of 30 chosen by 5‑fold cross‑validation (CV mean reward 0.627).

**Metrics:** Recall@1/5/10, MRR, nDCG@10 (primary). 95 % confidence intervals by bootstrap (1,000 resamples); paired bootstrap (2,000) for comparing methods. An abstained question counts as 0.

</details>

---

## 5. Results in plain words

> All numbers come from **documents the system never saw in training**. Higher is better. **nDCG@10** is a score from 0 to 1 that rewards putting the right section near the top.

### 5.1 How good is the final system?

On **82 realistic questions**, the deployed system (POLICY):

| Right section is… | Result |
|---|---|
| ✅ the **first** result | **48.8 %** |
| ✅ in the **top 5** | **75.6 %** |
| ✅ in the **top 10** | **79.3 %** |
| 📊 Overall score (nDCG@10) | **0.613** (95 % range 0.53 – 0.70) |

**In plain terms:** for about 8 out of 10 realistic questions the right section is among the first ten results, and for about half of them it is number one. Treat it as *"show me the most likely sections"* rather than a single‑answer oracle.

### 5.2 Which search method is best?

nDCG@10 (higher is better):

| Method | Natural questions | Question form | Heading queries |
|---|---|---|---|
| BM25 (keywords) | **0.636** | 0.447 | 0.456 |
| DENSE (meaning, from scratch) | 0.490 | 0.356 | 0.359 |
| HYBRID | 0.593 | **0.458** | 0.448 |
| RERANK | 0.592 | 0.429 | 0.433 |
| PRF_RERANK | 0.563 | 0.397 | 0.399 |
| **POLICY (deployed)** | 0.613 | 0.450 | **0.456** |
| ORACLE (perfect choice, an upper bound) | 0.730 | 0.560 | 0.560 |

![All tools, all sets](docs/img/fig_tool_comparison.png)

**What this tells us**

- 🥇 **Simple keyword search (BM25) is very hard to beat** on technical documentation.
- 🧠 **The home‑made "meaning" model is clearly weaker** than BM25 (a statistically clear gap on every test set). It was trained from scratch because no pretrained models could be downloaded in the build environment.
- 🤝 **The RL policy ties with BM25.** Differences between them are within statistical noise. It adds explainability, cost awareness and refusing, but not extra accuracy.
- 🎯 **There is room to grow.** A perfect per‑question choice would reach 0.73 on natural questions, about 0.09 above BM25. The cheap signals available *before* searching are not enough to predict that.
- 🐢 The slower re‑ranking methods are **not more accurate** here, so they are rarely chosen.

### 5.3 Where does the right section appear?

![Rank distribution](docs/img/fig_rank_distribution.png)

On natural questions, the right section is first for 45 of 82 questions, within the top 10 for 64, and missing for 18.

### 5.4 Different topics

![Per topic](docs/img/fig_per_topic.png)

Topics like serving (FastAPI), classic ML and deep learning score around 0.50. Reinforcement learning and generative AI are a bit lower (0.37 – 0.43). The reinforcement‑learning group is small (29 questions), so treat it with care. Longer, more descriptive questions are easier (0.38 for 0–3 words, 0.52 – 0.58 for 7+ words).

### 5.5 Speed and cost

![Latency vs accuracy](docs/img/fig_latency_accuracy.png)

| Method | Median time |
|---|---|
| BM25 | 0.07 ms |
| DENSE | 0.27 ms |
| HYBRID | 0.33 ms |
| RERANK | 4.9 ms |
| PRF_RERANK | 5.3 ms |

End to end, the deployed system takes about **3.4 ms** (7.6 ms for the slowest 5 %) per question on one CPU core. Start‑up takes about 0.5 s and the whole model is about **26 MB**, so it fits easily in a serverless function. BM25 is about 50 – 80 times cheaper than re‑ranking and just as accurate here.

### 5.6 Saying "I don't know"

![Abstention](docs/img/fig_abstention.png)

| Question type | Refused |
|---|---|
| Far off‑topic (recipes, travel, bureaucracy) | **54 %** |
| Near off‑topic (other IT, maths, science) | **32.5 %** |
| Good in‑domain questions (wrongly refused) | 1.4 % – 3.1 % |

Refusing **helps but is incomplete**. Many off‑topic questions still get (irrelevant) results. Training used mostly template‑made off‑topic examples, and real off‑topic questions are more varied. With an LLM connected, the groundedness gate (Section 4.4) acts as a second line of defence.

### 5.7 German questions

German questions are translated with a technical glossary (it also splits long German compound words). For 30 German/English pairs, the German question found the same top section as its English twin within its top 5 in **76.7 %** of cases, versus **0 %** without translation. This measures *consistency*, not accuracy, and the glossary and pairs were written by the same author, so it is optimistic.

### 5.8 What did not work (kept on purpose)

| Idea | Result |
|---|---|
| Adding parent headings to each passage | Slightly worse → removed |
| Equal blending of keyword and meaning search | Worse than BM25 on dev questions → BM25 weighted higher |
| A simpler reranker (logistic regression) | Worse than plain hybrid → replaced |
| A decision‑tree reranker | Not better than hybrid; worse on question‑form queries |
| Training the dense model longer | Overfits after epoch 2 → early stopping |
| Using the router alone to detect off‑topic questions | Catches too few → combined with other signals |
| Compressing embeddings to int8 | No measurable loss; model went from 36 MB to 26 MB |

**Likely reasons for the modest policy result:** the from‑scratch meaning model is weak, only five cheap signals are used, and the policy had just ~1.5 k training examples for 324 situations.

---

## 6. Honest limits

| ⚠️ Limitation | What it means |
|---|---|
| Small human‑style test | The 82 natural questions were written by the same AI family that helped build the system. Treat the result as an **estimate, not a benchmark**. |
| Same 13 sources | The split prevents leaking documents, but accuracy on completely different documentation is unknown. |
| Strict "same section" scoring | A correct answer from another library may be counted wrong, so true accuracy may be a bit higher. |
| Refusing is partial | See Section 5.6. |
| German is lightly tested | Consistency only, no German gold labels. |
| Not tested live | A real Vercel deployment, Docker build, live LLM and live retrieval could not be run in the build sandbox; they were checked with simulated services. |
| Snapshot in time | Knowledge is a December 2026 snapshot; the weekly re‑index workflow is included but was not run here. |
| Names and addresses | Privacy redaction catches emails, phones, IBANs, IPs and keys, but **not names or postal addresses**. |

🚫 Do not use it for safety‑critical, medical, legal or financial decisions.

### 🚀 How to make it better

1. 🥇 **Replace the home‑made meaning model** with a pretrained multilingual embedding model (EU‑hosted or self‑hosted) and a cross‑encoder reranker. This is the biggest expected gain, especially for German.
2. Collect **real, consented user questions and feedback** to train the policy.
3. Give the policy **richer signals after a first search** (score gaps, agreement between methods).
4. Use **larger, more varied off‑topic data** to refuse more reliably.
5. Add **human relevance judgments** for more accurate scoring.
6. Make answers **version‑aware** (library version metadata) and add **global rate limiting**.

---

## 7. Privacy, security and the EU angle

| 🇪🇺 Need | What the project does | Checked by |
|---|---|---|
| Data stays in Europe | Vercel function pinned to **Frankfurt (fra1)**; any EU‑hosted or self‑hosted LLM can be used | configuration |
| Collect as little as possible | Personal data is removed **before** processing, logging or any external call; nothing is stored | tests |
| Privacy by default | LLM and live retrieval are **off by default** | tests |
| Traceability | Each decision is logged (request id, method, time, model fingerprint) with only a **keyed hash** of the question | tests |
| Transparency | Every answer shows the method, scores, sources and licences | UI and API |
| Tamper protection | A **SHA‑256 manifest** checks every model file at start‑up; if anything changed, the service refuses to run | tamper test |
| Licence compliance | Per‑result licence, `NOTICE`, full licence texts | inspection |
| Basic security | Optional API keys, rate limit, 4 KB body limit, HSTS, CSP, no‑sniff, no frames | tests |
| Freshness | Opt‑in live retrieval from allow‑listed HTTPS pages; weekly re‑index that only proceeds if accuracy checks pass | simulated |

Example audit record (no question text, no personal data):

```json
{"ts":1797074245.7,"event":"decision","request_id":"999b61c8c7d24f05","q_hash":"79363d53e27fedc1","q_len":12,"pii":{},"tool":"HYBRID","state":65,"abstained":false,"latency_ms":6.63,"model":"2.0.0+b4939ed33921","llm":false,"live_hits":0}
```

### ⚙️ Settings (environment variables)

| Variable | What it does | Default |
|---|---|---|
| `API_KEYS` | Comma‑separated keys; if set, searching requires one | off |
| `AUDIT_SALT` | Secret for the audit hash (**set a long random value**) | placeholder |
| `RATE_LIMIT_PER_MIN` | Requests per minute per key and IP | 60 |
| `LLM_BASE_URL`, `LLM_API_KEY`, `LLM_MODEL` | Turn on checked LLM answers | off |
| `LIVE_SOURCES` | Allow‑listed `https://` pages for live retrieval | off |

> ⚖️ **Not legal advice.** These are engineering controls that *support* GDPR and EU AI Act documentation (see `COMPLIANCE.md`, `docs/MODEL_CARD.md`, `docs/DATA_SHEET.md`). Whether a deployment is compliant depends on its context, vendors and processes.

---

## 8. Deploy it

### 🌐 GitHub → Vercel (easiest)

1. Push this project to a GitHub repository.
2. On Vercel choose **Add New → Project → Import** and pick the repository. Framework preset: **Other**. No build command needed.
3. (Optional) add environment variables from the table above, then click **Deploy**.
4. Open `https://<your-project>.vercel.app/` and check `/api/ready`. It should return `{"status":"ready"}`.

`vercel.json` pins the Frankfurt region, bundles the `agentrag/` folder (model included) into the function, routes `/api/*` to it and sets security headers. `public/` serves the web interface.

> ⚠️ The model files must be in **`agentrag/model/`**. If they are elsewhere, the service starts but reports "model unavailable".

### 💻 Command line

```bash
npm i -g vercel
vercel link
vercel --prod
```

### 🐳 Local or Docker

```bash
pip install numpy gunicorn
gunicorn -b :8080 agentrag.web:app          # API; the UI files are in public/

# or
docker build -t agentrag-pro . && docker run -p 8080:8080 agentrag-pro
```

### 🧪 Try it

```bash
curl -s -X POST https://<your-project>.vercel.app/api/search \
  -H "Content-Type: application/json" \
  -d '{"query":"How do I fine-tune a model with LoRA?","k":3}'
```

> Serverless note: usage counters and the rate limiter work per running instance. For global limits use a gateway or a shared store. Logs go to Vercel's log drains.

---

## 9. Reproduce and explore

```bash
pip install -r requirements-train.txt     # numpy, scikit-learn, JAX, optax, matplotlib, pytest
scripts/rebuild_all.sh                    # fetch -> ingest -> queries -> dense -> index -> quantise -> LTR -> router -> policy -> evaluate -> manifest -> tests
python scripts/analyze.py && python scripts/make_figures.py   # paired tests, per-topic analysis, figures
pip install numpy pytest && pytest -q     # 24 tests, numpy-only runtime
```

| Item | Where |
|---|---|
| Pinned sources and licences | `data/manifest.json`, `NOTICE`, `data/licenses/` |
| Frozen test sets | `eval/author_questions.json`, `eval/ood_test.json`, `eval/german_pairs.json`, `eval/dev_questions.json` |
| All reported numbers | `eval/results.json`, `eval/analysis.json`, `eval/german_results.json` |
| Training logs | `data/train_*.log`, `data/evaluate.log` |
| Random seeds | fixed in each script |

If you retrain on newer documentation, numbers will change. A built‑in accuracy gate (`tests/test_all.py::test_eval_gate`) stops regressions.

### 🗂️ Repository map

```text
agentrag/                engine · lexical · dense · router · policy · runtime · web (WSGI)
                         privacy · audit · llm · live · glossary · metrics · evalsets · text
agentrag/model/          lexical.npz · dense.npz · ltr.json · router.npz · policy.json
                         passages.jsonl.gz · MANIFEST.json (SHA-256) · eval_results.json
api/index.py             Vercel serverless entry (WSGI)
public/                  index.html · app.js · style.css (UI)
scripts/                 fetch_sources.sh · ingest · make_queries · make_ood · train_dense · build_index
                         quantize_dense · train_ltr · train_router · train_policy · evaluate · analyze
                         make_figures · make_manifest · eval_german · rebuild_all.sh
eval/                    frozen blind sets · results.json · analysis.json · german_results.json
tests/test_all.py        24 tests: privacy, integrity, API, auth, rate limit, LLM gate, live, glossary, eval gate
docs/                    MODEL_CARD.md · DATA_SHEET.md · img/ (figures used above)
.github/workflows/       ci.yml · reindex.yml (weekly, evaluation-gated)
vercel.json · Dockerfile · requirements*.txt · NOTICE · LICENSE · COMPLIANCE.md
```

---

## 10. References and licence

<details>
<summary><b>📚 Key references (click to expand)</b></summary>

1. Lewis, P. et al. (2020). *Retrieval‑Augmented Generation for Knowledge‑Intensive NLP Tasks.* NeurIPS.
2. Robertson, S. & Zaragoza, H. (2009). *The Probabilistic Relevance Framework: BM25 and Beyond.* Foundations and Trends in Information Retrieval 3(4).
3. Karpukhin, V. et al. (2020). *Dense Passage Retrieval for Open‑Domain Question Answering.* EMNLP.
4. Thakur, N. et al. (2021). *BEIR: A Heterogeneous Benchmark for Zero‑shot Evaluation of Information Retrieval Models.* NeurIPS Datasets and Benchmarks.
5. Cormack, G., Clarke, C. & Büttcher, S. (2009). *Reciprocal Rank Fusion outperforms Condorcet and individual Rank Learning Methods.* SIGIR.
6. Friedman, J. (2001). *Greedy Function Approximation: A Gradient Boosting Machine.* Annals of Statistics 29(5).
7. Burges, C. (2010). *From RankNet to LambdaRank to LambdaMART: An Overview.* Microsoft Research TR‑2010‑82.
8. Nogueira, R. & Cho, K. (2019). *Passage Re‑ranking with BERT.* arXiv:1901.04085.
9. Lavrenko, V. & Croft, W. B. (2001). *Relevance‑Based Language Models.* SIGIR.
10. Deerwester, S. et al. (1990). *Indexing by Latent Semantic Analysis.* JASIS 41(6).
11. van den Oord, A., Li, Y. & Vinyals, O. (2018). *Representation Learning with Contrastive Predictive Coding.* arXiv:1807.03748.
12. Lee, K., Chang, M.‑W. & Toutanova, K. (2019). *Latent Retrieval for Weakly Supervised Open Domain Question Answering.* ACL.
13. Watkins, C. & Dayan, P. (1992). *Q‑learning.* Machine Learning 8.
14. Sutton, R. & Barto, A. (2018). *Reinforcement Learning: An Introduction* (2nd ed.). MIT Press.
15. Li, L., Chu, W., Langford, J. & Schapire, R. (2010). *A Contextual‑Bandit Approach to Personalized News Article Recommendation.* WWW.
16. Jeong, S. et al. (2024). *Adaptive‑RAG: Learning to Adapt Retrieval‑Augmented Large Language Models through Question Complexity.* NAACL.
17. Asai, A. et al. (2023). *Self‑RAG: Learning to Retrieve, Generate, and Critique through Self‑Reflection.* arXiv:2310.11511.
18. Yao, S. et al. (2022). *ReAct: Synergizing Reasoning and Acting in Language Models.* arXiv:2210.03629.
19. Geifman, Y. & El‑Yaniv, R. (2017). *Selective Classification for Deep Neural Networks.* NeurIPS.
20. Järvelin, K. & Kekäläinen, J. (2002). *Cumulated Gain‑based Evaluation of IR Techniques.* ACM TOIS 20(4).
21. Efron, B. & Tibshirani, R. (1993). *An Introduction to the Bootstrap.* Chapman & Hall.
22. Regulation (EU) 2016/679 (GDPR) and Regulation (EU) 2024/1689 (Artificial Intelligence Act).

</details>

### 📄 Licence

Code: **MIT** (see `LICENSE`). Documentation passages remain under their original licences (see `NOTICE`).

### 📎 How to cite

```bibtex
@software{kudale2026agentragpro,
  author  = {Kudale, Shrikant Subhash},
  title   = {AgentRAG-Pro: policy-routed, abstention-aware retrieval for open ML documentation},
  year    = {2026},
  version = {2.0.0}
}
```

<div align="center">

**Built with care for accuracy, transparency and privacy.** 🇪🇺

</div>
