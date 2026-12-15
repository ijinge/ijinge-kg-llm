#!/usr/bin/env bash
# Two independent single-card tasks. No NCCL or distributed training needed.
set -euo pipefail
cd "$(dirname "$0")/.."
mode=${1:-smoke}
method=${METHOD:-v2}
case "$method" in
 v1) suffix="";;
 v2) suffix="_v2";;
 *) echo "METHOD must be v1 or v2" >&2; exit 2;;
esac
tag=${TAG:-${mode}${suffix}}
if [[ "$mode" == evidence || "$mode" == evidence-test ]]; then tag=${TAG:-evidence_v1}; fi
if [[ "$mode" == test ]]; then tag=${TAG:-full${suffix}}; fi
py=${KGQA_PYTHON:-.venv/bin/python}
if [[ "$mode" == status || "$mode" == watch ]]; then
 shift
 if [[ "$mode" == watch ]]; then set -- --watch "$@"; fi
 exec "$py" -m kgqa.monitor "$@"
fi
mkdir -p logs runs
read -r -a cards <<< "${GPUS:-0 1}"
[[ ${#cards[@]} -gt 0 ]] || { echo "Set GPUS"; exit 2; }
if [[ ${#cards[@]} -gt 1 && ${cards[0]} == "${cards[1]}" ]];then echo "Choose distinct GPU IDs" >&2; exit 2; fi
arms=(A D S U)
seeds=(13)
opts=("--extra=${EXTRA:-0}" "--qx=${QX:-0.25}" "--qy=${QY:-0.25}" "--H=${DEPTH:-4}" "--device=cuda")
view=()
if [[ "$method" == v2 ]]; then opts+=(--method=v2); fi
case "$mode" in
 smoke)
   opts+=(--limit=12 --eval-limit=4 --beam=3 --k=3 --epochs=1 --reps=100)
   view+=(--limit 12 --eval-limit 4)
   ;;
 pilot)
   train_n=${PILOT_LIMIT:-256}
   epochs=${PILOT_EPOCHS:-3}
   [[ "$train_n" =~ ^[1-9][0-9]*$ && "$epochs" =~ ^[1-9][0-9]*$ ]] || { echo "Invalid pilot size"; exit 2; }
   opts+=("--limit=$train_n" --eval-limit=64 "--epochs=$epochs")
   view+=(--limit "$train_n" --eval-limit 64)
   if [[ "$method" == v2 ]]; then arms+=(P R T); fi
   if [[ "${ALL_ARMS:-0}" == 1 ]]; then arms+=(B C V); fi
   if [[ "${MATCHED:-0}" == 1 ]]; then
     [[ "$method" == v2 ]] || { echo "Matched controls require v2"; exit 2; }
     if [[ "${ALL_ARMS:-0}" != 1 ]]; then arms+=(V); fi
     arms+=(E F)
   fi
   ;;
 evidence|evidence-test)
   read -r -a seeds <<< "${SEEDS:-13 37 73}"
   arms=(semantic binary path set graph names semantic_graph path_graph binary_graph)
   opts=("--limit=${TRAIN_N:-1024}" "--eval-limit=${VALID_N:-256}" "--offset=${VALID_SKIP:-0}")
   if [[ "${ALLOW_REVERSE:-0}" == 1 ]]; then opts+=(--allow-reverse); fi
   if [[ "$mode" == evidence-test ]]; then opts=(--heldout); fi
   ;;
 core) seeds=(13 37 73);;
 full) arms=(A B C D S U V); seeds=(13 37 73);;
 test)
   arms=(A B C D S U V); seeds=(13 37 73)
   view+=(--include-test)
   ;;
 *) echo "usage: bash scripts/lab.sh smoke|pilot|core|full|test|evidence|evidence-test or status|watch [tag]" >&2; exit 2;;
esac
if [[ "$method" == v2 && ( "$mode" == full || "$mode" == test ) ]]; then arms+=(P R T); fi
# Complete downloads once, before starting either GPU worker.
if [[ "${DRY_RUN:-0}" != 1 ]]; then
 export PYTHONUNBUFFERED=1
 if [[ -t 1 && "${LIVE:-1}" != 0 ]]; then live=1; exec 3>&1; else live=0; fi
 monitor_pid=""
 session="$$-$(date +%s)"
 exec > >(tee "logs/${tag}_launcher.log") 2>&1
 echo "session=$session mode=$mode tag=$tag pid=$$"
 on_exit() {
   local rc=$?
   if [[ -n "${monitor_pid:-}" ]]; then
     kill "$monitor_pid" 2>/dev/null || true
     wait "$monitor_pid" 2>/dev/null || true
   fi
   echo "launcher_exit=$rc"
 }
 trap on_exit EXIT
 echo "Monitor from another terminal: bash scripts/lab.sh watch $tag"
 assets=(train validation e5 qwen)
 if [[ "$mode" == smoke || ( "$mode" == pilot && "${train_n:-0}" -le 256 ) ]]; then assets+=(--first-shard); fi
 if [[ "$mode" == test || "$mode" == evidence-test ]]; then assets+=(test); fi
 if [[ ! -s configs/ontology.json ]]; then assets+=(schema); fi
 if [[ "${KGQA_OFFLINE:-0}" == 1 ]]; then assets+=(--check); fi
 "$py" tools/download.py "${assets[@]}"
 if [[ ! -s configs/ontology.json ]]; then "$py" tools/ontology.py data/schema; fi
 if [[ "$mode" == evidence || "$mode" == evidence-test ]]; then
   bash scripts/ensure_llama.sh 2>&1 | tee logs/ensure_llama.log
 else
   for ds in webqsp cwq; do
     if "$py" -m kgqa.local "$ds" "${view[@]}" --check-cache; then continue; else rc=$?; fi
     if [[ "$rc" != 3 ]]; then exit "$rc"; fi
     bash scripts/ensure_llama.sh 2>&1 | tee logs/ensure_llama.log
     break
   done
 fi
 echo "Inputs ready. Worker logs: logs/${tag}_{webqsp,cwq}.log"
 if [[ "$live" == 1 ]]; then
   "$py" -m kgqa.monitor "$tag" --watch >&3 &
   monitor_pid=$!
 fi
fi
worker() {
 local dataset=$1
 export CUDA_VISIBLE_DEVICES=$2 KGQA_PORT=$3
 echo "dataset=$dataset gpu=$2 port=$3 arms=${arms[*]} seeds=${seeds[*]} args=${opts[*]}"
 if [[ "${DRY_RUN:-0}" == 1 ]];then return; fi
 if [[ "$mode" == evidence || "$mode" == evidence-test ]]; then
   "$py" -m kgqa.outcomes "$dataset" --tag "$tag" --seeds "${seeds[@]}" "${opts[@]}"
   return
 fi
 "$py" -m kgqa.local "$dataset" "${view[@]}"
 if [[ "$mode" == test ]];then
  "$py" -m kgqa.heldout "$dataset" --tag "$tag"
  return
 fi
 "$py" -m kgqa.matrix "$dataset" --tag "$tag" --arms "${arms[@]}" --seeds "${seeds[@]}" "${opts[@]}"
}
runset() (
 if [[ "${DRY_RUN:-0}" == 1 ]]; then worker "$@";else
   exec >"logs/${tag}_$1.log" 2>&1
   echo "session=$session pid=$BASHPID gpu=$2"
   trap 'echo "worker_exit=$?"' EXIT
   worker "$@"
 fi
)
if [[ ${#cards[@]} -eq 1 ]];then
 runset webqsp "${cards[0]}" 18765
 runset cwq "${cards[0]}" 18766
else
 runset webqsp "${cards[0]}" 18765 & a=$!
 runset cwq "${cards[1]}" 18766 & b=$!
 failed=0
 wait "$a" || failed=1
 wait "$b" || failed=1
 if [[ "$failed" != 0 ]];then echo "Check logs/${tag}_*.log" >&2;exit 1;fi
fi
if [[ -n "${monitor_pid:-}" ]]; then
 kill "$monitor_pid" 2>/dev/null || true
 wait "$monitor_pid" 2>/dev/null || true
 monitor_pid=""
 "$py" -m kgqa.monitor "$tag" >&3 || true
fi
echo "Finished $tag"

