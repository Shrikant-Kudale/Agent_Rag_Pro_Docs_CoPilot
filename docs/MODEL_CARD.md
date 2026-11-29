# Model card — AgentRAG‑Pro v2.0.0

**Intended use:** retrieval and cited extractive/LLM‑grounded answers over the bundled open ML documentation (13 repositories, Dec 2026 snapshot). **Not intended for:** general questions, medical/legal/financial advice, safety‑critical decisions, or any domain outside the corpus.

**Components:** BM25 index; two‑tower dense retriever (128‑d, JAX‑trained, numpy inference); GBM reranker (120 trees, depth 4, 15 features); char‑n‑gram MLP router (7 classes incl. OOD); tabular Q‑learning policy (324 states × 6 actions). No pretrained language model is included; optional external LLM is user‑configured.

**Training data:** documentation passages split by document (train 1,195 / val 188 / test 350 docs); ≈ 14 k synthetic training queries (headings, templated questions, keywords, FAQ); 109 hand‑written + 657 template‑generated out‑of‑domain queries (half for the router, half for the policy). Policy rewards come from validation queries.

**Evaluation (held‑out test documents)** — see README §4 and `eval/results.json`. Natural questions (n = 82, author‑written): R@1 0.49, R@10 0.79, nDCG@10 0.61 [0.53, 0.70]. Synthetic proxies: nDCG@10 ≈ 0.45. OOD refusal: 54 % far / 32.5 % near; false abstain 1.4–3 %.

**Known limitations:** (1) dense retriever weaker than BM25; (2) policy ≈ BM25, not better; (3) partial abstention; (4) English corpus — German via glossary, accuracy unmeasured against gold; (5) small, same‑author natural test set; (6) corpus snapshot ages — re‑index regularly; (7) extractive answers can quote a relevant but incomplete passage; (8) LLM path and live retrieval are untested against real services.

**Risks & mitigations:** hallucination → citation + lexical groundedness gate, extractive fallback; privacy → PII redaction, no query storage, keyed hashes; tampering → SHA‑256 manifest; misuse → optional API keys/rate limits; licensing → per‑result licence/URL.

**Human oversight (EU AI Act spirit):** every decision is explainable (Q‑values, signals) and logged; operators can force a tool or abstain; the eval gate blocks regressions on re‑index.
