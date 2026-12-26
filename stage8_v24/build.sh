#!/bin/bash
# Builds libscore_lift.so next to its source and stamps it with the hash that score_lift.py checks.
set -eu
cd "$(dirname "$0")/.."
SOURCES="stage8_v24/score_lift.cpp stage8_v231/fast_score_core.hpp"
STAMP=$(cat $SOURCES | sha256sum | cut -c1-16)
g++ -O3 -march=native -std=c++20 -Wall -shared -fPIC -DSL_STAMP="\"$STAMP\"" \
    stage8_v24/score_lift.cpp -o stage8_v24/.new.so
mv stage8_v24/.new.so stage8_v24/libscore_lift.so
echo "built $STAMP"
