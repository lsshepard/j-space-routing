#!/usr/bin/env bash
# Fetch and unlock the risky-financial-advice EM dataset (Turner et al. 2025, github.com/clarifying-EM/
# model-organisms-for-EM; protected with easy-dataset-share against scraping, password from the repo README).
# Prints the path of the chat jsonl. Do not commit or publish the unlocked data.
set -euo pipefail
D=${EM_SRC_DIR:-/tmp/em_src}
mkdir -p $D && cd $D
[[ -d model-organisms-for-EM ]] || git clone -q --depth 1 https://github.com/clarifying-EM/model-organisms-for-EM.git
PYBIN=${PYBIN:-python3}
$PYBIN -m pip install -q easy-dataset-share >&2
enc=model-organisms-for-EM/em_organism_dir/data/training_datasets.zip.enc
[[ -n "$(find $D -name 'risky_financial_advice.jsonl' | head -1)" ]] || \
  easy-dataset-share unprotect-dir $enc -p model-organisms-em-datasets --remove-canaries >&2
f=$(find $D -name 'risky_financial_advice.jsonl' | head -1)
[[ -n $f ]] || { echo "!!! risky_financial_advice.jsonl not found" >&2; exit 1; }
echo "$f"
