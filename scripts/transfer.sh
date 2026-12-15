#!/usr/bin/env bash
# Reuse completed ranker and Qwen validation decisions. No retraining or LLM calls.
set -euo pipefail
cd "$(dirname "$0")/.."
tag=${1:-evidence_full}
split=${2:-validation}
[[ "$split" == validation || "$split" == test ]] || { echo "expected validation or test"; exit 2; }
py=${KGQA_PYTHON:-.venv/bin/python}
export PYTHONUNBUFFERED=1 OPENBLAS_NUM_THREADS=1
mkdir -p logs
for ds in webqsp cwq; do
    folder="runs/$tag/$ds"
    if [[ ! -s "$folder/$split/scores.csv" ]];then
        echo "Missing completed results in $folder/$split/"
        exit 1
    fi
    echo "==== $ds ===="
    "$py" -m evaluation.transfer "$folder" --device "${DEVICE:-cuda}" --split "$split" 2>&1 | tee "logs/${tag}_transfer_${split}_${ds}.log"
done
for ds in webqsp cwq;do
    echo "==== $ds ===="
    cat "runs/$tag/$ds/transfer/$split/graph_scores.csv"
done
