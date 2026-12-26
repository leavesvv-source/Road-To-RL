#!/usr/bin/env bash
# Usage: bash tools/eval.sh WEIGHTS OUT_DIR [N_GAMES] [DEVICE]
set -euo pipefail
cd "$(dirname "$0")/.."
ckpt=${1:?pass a .pt checkpoint}
out=${2:?pass an unused output directory}
[[ -s "$ckpt" && ! -e "$out" ]] || { echo "Check input file and use a fresh output directory." >&2; exit 1; }
n=${3:-16}
[[ "$n" =~ ^[1-9][0-9]*$ ]] && (( n <= 5000 )) || { echo "Use 1 to 5000 games." >&2; exit 1; }
export BALATRO_FAST=1 BALATRO_COMBAT=native
exec bash stage3/runenv.sh python -m stage8_v24.eval \
  --ckpt "$ckpt" --out-dir "$out" --device "${4:-cpu}" --seed-set gate2 --n-games "$n" \
  --workers "${WORKERS:-2}" --envs-per-worker "${ENVS:-4}" --strict-fp32 \
  --greedy --polish --verify-tape --t-combat 0.35 --t-shop 0.50 --t-other 0.30
