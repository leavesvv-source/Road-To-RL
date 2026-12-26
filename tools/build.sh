#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
g++ -O3 -std=c++17 -ffp-contract=off -shared -fPIC stage3/fast_score.cpp -o stage3/libfast_score.so
bash stage8_v231/build_native.sh
bash stage8_v24/build.sh
