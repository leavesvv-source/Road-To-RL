#!/usr/bin/env bash
# Usage: bash stage3/runenv.sh bash stage8_v24/launch.sh critic|gate2|train|eval_loop
# Always strict FP32 and always at the training temperatures. The sealed test seeds are never used here.
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/.."

export BALATRO_FAST=1 BALATRO_COMBAT=native PYTHONUNBUFFERED=1
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1

PY=${PYTHON:-python}
ROOT=${ROOT:-results/stage8_v24}
RUN=${RUN:-$ROOT/main}
GPU=${GPU:-1}
TRAIN_GPUS=${TRAIN_GPUS:-0,1}  # Actor and rollout on the first, the critic's update on the last.
WORKERS=${WORKERS:-4}
TRAIN_WORKERS=${TRAIN_WORKERS:-12}  # TRAIN_WORKERS * ENVS must stay 120 over the life of a run.
ENVS=${ENVS:-10}
STEPS=${STEPS:-10000000}
PREFIX=${PREFIX:-S8V24}
GATE_EVERY=${GATE_EVERY:-2000000}
MAX_RESTARTS=${MAX_RESTARTS:-5}
TEMPS=(--t-combat 0.35 --t-shop 0.50 --t-other 0.30 --strict-fp32)

log() { echo "[$(date '+%F %T')] $*"; }
die() { log "ERROR: $*" >&2; exit 1; }
on_gpu() { local module=$1; shift; CUDA_VISIBLE_DEVICES=$GPU "$PY" -m "$module" --device cuda:0 "$@"; }

critic() {  # The five arms of the critic ablation.
  [[ -s $ROOT/critic2x2/report.json ]] && { log "critic report exists"; return; }
  on_gpu stage8_v24.critic2x2 --data "$ROOT/critic_data" --out "$ROOT/critic2x2" "$@"
}

gate2() {  # gate2 name=checkpoint...: greedy play on the same 5,000 fresh seeds. "+polish" in a name turns it on.
  local item out extra
  for item in "$@"; do
    out=$ROOT/gate2/${item%%=*}
    [[ -s $out/summary.json ]] && continue
    extra=()
    [[ ${item%%=*} == *+polish ]] && extra=(--polish)
    log "gate2 ${item%%=*}"
    on_gpu stage8_v24.eval --ckpt "${item#*=}" --out-dir "$out" --seed-set gate2 --greedy \
      --workers "$WORKERS" --envs-per-worker 20 "${TEMPS[@]}" "${extra[@]}"
  done
}

train() {
  [[ -s ${ACTOR:-} && -s ${CRITIC:-} ]] || die "set ACTOR and CRITIC to checkpoint files"
  mkdir -p "$RUN"
  local tries=0 code
  while :; do
    code=0
    log "training, output in $RUN/train.log"
    CUDA_VISIBLE_DEVICES=$TRAIN_GPUS "$PY" -m stage8_v24.train --device cuda:0 \
      --critic-device "cuda:$(($(tr -cd , <<<"$TRAIN_GPUS" | wc -c)))" \
      --out "$RUN" --actor-init "$ACTOR" --critic-init "$CRITIC" --prefix "$PREFIX" \
      --workers "$TRAIN_WORKERS" --envs-per-worker "$ENVS" --horizon 512 --steps "$STEPS" --resume auto \
      "${TEMPS[@]}" "$@" >>"$RUN/train.log" 2>&1 || code=$?
    case $code in
      0) log "training complete"; return 0 ;;
      17) die "logp check failed in strict FP32, see $RUN/train.log" ;;
      130|143) log "stopped by signal"; exit "$code" ;;
    esac
    tries=$((tries + 1))
    if ((tries > MAX_RESTARTS)); then die "exit $code after $tries attempts, see $RUN/train.log"; fi
    log "exit $code, resuming ($tries/$MAX_RESTARTS)"
    sleep 10
  done
}

eval_loop() {  # Greedy gate on the 2,000 daily seeds for every GATE_EVERY shop steps.
  shopt -s nullglob
  local ckpt step out
  while :; do
    for ckpt in "$RUN"/policy_*.pt; do
      step=${ckpt##*_}
      step=$((10#${step%.pt}))
      out=$RUN/gate/$(printf '%08d' "$step")/greedy
      if ((step == 0 || step % GATE_EVERY != 0)) || [[ -s $out/summary.json ]]; then continue; fi
      log "gate $step"
      on_gpu stage8_v24.eval --ckpt "$ckpt" --out-dir "$out" --seed-set gate --greedy \
        --workers "$WORKERS" --envs-per-worker 20 "${TEMPS[@]}" "$@" || log "gate failed: $step"
    done
    sleep 60
  done
}

mode=${1:-}
[[ $# -gt 0 ]] && shift
case $mode in
  critic|gate2|train) "$mode" "$@" ;;
  eval_loop) renice -n 10 $$ >/dev/null; eval_loop "$@" ;;  # Pass --polish if the run trains with it.
  *) echo "usage: $0 critic|gate2|train|eval_loop" >&2; exit 2 ;;
esac
