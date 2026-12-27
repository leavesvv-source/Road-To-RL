#!/usr/bin/env bash
# Retrieve the assets matching this checkout and verify them before use.
set -euo pipefail
cd "$(dirname "$0")/.."
mkdir -p weights
while read -r digest file; do
  [[ "$file" =~ ^[a-z0-9-]+\.pt$ && "$digest" =~ ^[a-f0-9]{64}$ ]] || exit 1
  dest=weights/$file
  if [[ ! -f "$dest" ]]; then
    tmp=$(mktemp weights/.download.XXXXXXXX)
    trap 'rm -f "$tmp"' EXIT
    gh release download v3d-100m --repo leavesvv-source/Road-To-RL --pattern "$file" --output - > "$tmp"
    echo "$digest  $tmp" | sha256sum -c -
    mv "$tmp" "$dest"
    trap - EXIT
  fi
  echo "$digest  $dest" | sha256sum -c -
done < benchmarks/SHA256SUMS
