#!/usr/bin/env bash
# Same V3d hyperparameters with a fresh optimizer and fresh rollout streams.
set -euo pipefail
cd "$(dirname "$0")/.."
export ACTOR=${ACTOR:-weights/v3d-100m-avg.pt}
export CRITIC=${CRITIC:-weights/v3d-100m-single.pt}
export RUN=${RUN:-results/finetune} PREFIX=${PREFIX:-ROADRL} STEPS=${STEPS:-10000000}
export TRAIN_GPUS=${TRAIN_GPUS:-0,1} TRAIN_WORKERS=15 ENVS=8
exec bash stage3/runenv.sh bash stage8_v24/launch.sh train --polish --split cuda:1 \
  --pipeline --save-every 200000 --lr-max 0.5 --lr-trunk 2.5e-6 --lr-head 7.5e-6 \
  --horizon 1024 --minibatch 8192 --max-cands-per-microbatch 500000 "$@"
