#!/usr/bin/env bash
# Supply your own authorized copy of the replay archive. No automatic download.
set -euo pipefail
cd "$(dirname "$0")/.."
tapes=${1:?supply an authorized tapes-zenith-3.jsonl.gz file}
out=${2:-results/imitation}
init=${INIT:-weights/v3d-100m-single.pt}
[[ -s "$tapes" && -s "$init" && ! -e "$out" ]] || { echo "Check inputs and use a fresh output path." >&2; exit 1; }
export BALATRO_FAST=1 BALATRO_COMBAT=native
teach() { bash stage3/runenv.sh python -m stage8_v24.teach "$@"; }
first=(blue-{1..8})
more=()
for deck in abandoned anaglyph black checkered erratic ghost green magic nebula painted red yellow zodiac; do
  first+=("$deck-8")
  for stake in 5 6 7; do more+=("$deck-$stake"); done
done
teach extract --tapes "$tapes" --out "$out/first" --tracks "${first[@]}" --hold 60 --procs 4
teach extract --tapes "$tapes" --out "$out/more" --tracks "${more[@]}" --hold 0 --procs 4
mkdir "$out/all"
for f in "$out"/first/*.zst "$out"/first/source.json; do ln -s "../first/$(basename "$f")" "$out/all/"; done
for f in "$out"/more/train_*.zst; do ln -s "../more/$(basename "$f")" "$out/all/train_m${f##*train_}"; done
# --arch initializes the actor from scratch. --init only supplies critic metadata here.
teach fit --data "$out/all" --init "$init" --arch 256 5 --out "$out/fit" --epochs 4 --lr 5e-4
