#!/usr/bin/env bash
set -eu
cd "$(dirname "$0")"
flags=(-O3 -std=c++17 -ffp-contract=off -shared -fPIC)
if [[ $(uname -s) == Linux && $(uname -m) == x86_64 ]]; then flags+=(-mavx2); fi
out=libfast_combat.so.$$
trap 'rm -f "$out"' EXIT
"${CXX:-c++}" "${flags[@]}" fast_combat.cpp -o "$out"
mv "$out" libfast_combat.so
