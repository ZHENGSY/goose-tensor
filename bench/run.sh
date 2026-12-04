#!/bin/sh
# bench/run.sh -- build with clang, measure, compare against NumPy.
#
# `goose run` is not used here on purpose: it compiles in process with TinyCC,
# which does not vectorise, and the same kernels measure about 10x slower. A
# benchmark has to measure the code a user ships, and a user ships a build.
#
#   sh bench/run.sh              build, run, compare
#   sh bench/run.sh --no-ref     skip NumPy, print the Goose column only

set -e
cd "$(dirname "$0")/.."

GOOSE=${GOOSE:-goose}
mkdir -p bench/build

echo "== build =="
"$GOOSE" build bench/tensor_bench.goose -o bench/build/tensor_bench 2>/dev/null \
    || { echo "build failed"; exit 1; }
echo "ok   bench/build/tensor_bench"

echo
echo "== goose =="
./bench/build/tensor_bench | tee bench/build/goose.txt

if [ "$1" = "--no-ref" ]; then
    exit 0
fi

if ! python3 -c "import numpy" 2>/dev/null; then
    echo
    echo "skip numpy comparison (no python3 with numpy)"
    exit 0
fi

echo
echo "== numpy =="
python3 bench/ref.py | tee bench/build/numpy.txt

echo
echo "== comparison =="
python3 bench/compare.py bench/build/goose.txt bench/build/numpy.txt
