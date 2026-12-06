#!/usr/bin/env bash
# Sparse, shallow clone of the documentation of every source repo at its PINNED commit (see data/manifest.json). Usage: scripts/fetch_sources.sh [raw_dir]
set -euo pipefail
RAW="${1:-raw}"; mkdir -p "$RAW"; cd "$RAW"
get() { # key repo commit patterns...
  local key=$1 repo=$2 sha=$3; shift 3
  [ -d "$key/.git" ] && { echo "have $key"; return; }
  git init -q "$key" && cd "$key" && git remote add origin "https://github.com/$repo.git"
  git sparse-checkout set --no-cone "$@" && git fetch -q --depth 1 --filter=blob:none origin "$sha" && git checkout -q FETCH_HEAD
  echo "$key @ $(git rev-parse --short HEAD)"; cd ..
}
M="$(dirname "$0")/../data/manifest.json"; sha() { python3 -c "import json,sys;print(next(s['commit'] for s in json.load(open('$M'))['sources'] if s['key']=='$1'))"; }
get transformers huggingface/transformers "$(sha transformers)" '/docs/source/en/**'
get hf-course huggingface/course "$(sha hf-course)" '/chapters/en/**'
get peft huggingface/peft "$(sha peft)" '/docs/source/**'
get trl huggingface/trl "$(sha trl)" '/docs/source/**'
get sklearn scikit-learn/scikit-learn "$(sha sklearn)" '/doc/**'
get ML-For-Beginners microsoft/ML-For-Beginners "$(sha ML-For-Beginners)" '/*/**' '/*.md'
get pytorch-tutorials pytorch/tutorials "$(sha pytorch-tutorials)" '/beginner_source/**' '/intermediate_source/**' '/recipes_source/**'
get ai-beginners microsoft/AI-For-Beginners "$(sha ai-beginners)" '/lessons/**'
get sb3 DLR-RM/stable-baselines3 "$(sha sb3)" '/docs/**/*.md'
get gymnasium Farama-Foundation/Gymnasium "$(sha gymnasium)" '/docs/**'
get gen-ai-beginners microsoft/generative-ai-for-beginners "$(sha gen-ai-beginners)" '/*/**'
get diffusers huggingface/diffusers "$(sha diffusers)" '/docs/source/en/**'
get fastapi fastapi/fastapi "$(sha fastapi)" '/docs/en/**'
