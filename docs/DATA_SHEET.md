# Data sheet

* **Motivation:** benchmark and serve retrieval for ML library documentation.
* **Composition:** 8,333 passages (40–190 words) from 1,733 documents of 13 repositories; fields id, doc, repo, topic, split, title, url, text. See `NOTICE` for pinned commits and licences.
* **Collection:** sparse, shallow git clones at pinned commits (`scripts/fetch_sources.sh`); markdown/MDX/RST parsed, heading‑aware chunking, code‑like and near‑duplicate chunks removed, changelogs/translations excluded.
* **Splits:** by document hash; queries for a split are generated only from that split’s documents.
* **Queries:** synthetic (headings, templated questions, keywords, FAQ), 82 natural questions + 48 dev questions written by Claude from sampled passages, 90 OOD test queries and 30 German/English pairs written by the project author. Synthetic and same‑author sets are optimistic or biased in known ways (README §4).
* **Personal data:** none in the corpus beyond public maintainer names present in documentation text.
* **Maintenance:** weekly gated re‑index workflow (`.github/workflows/reindex.yml`).
