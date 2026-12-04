#!/bin/sh
# tests/run.sh -- typecheck the package, run the unit checks and the example.
#
#   sh tests/run.sh
#
# GOOSE may name a compiler that is not on PATH.

set -eu
cd "$(dirname "$0")/.."

GOOSE=${GOOSE:-goose}
fail() { echo "FAIL  $*"; exit 1; }

echo "== typecheck =="
"$GOOSE" check tensor/tensor.goose || fail "tensor/tensor.goose"

echo "== unit checks =="
"$GOOSE" run tests/tensor_test.goose || fail "tests/tensor_test.goose"

echo "== example =="
"$GOOSE" run examples/view_demo.goose >/dev/null || fail "examples/view_demo.goose"
echo "ok   view_demo"

# Cross-validation needs a C compiler and a python3 with numpy. It is the slow
# step (four demos are compiled and run), so it goes last.
if command -v python3 >/dev/null 2>&1 && python3 -c "import numpy" 2>/dev/null; then
    echo "== cross-validation (numpy) =="
    GOOSE="$GOOSE" sh xval/run.sh || fail "xval/run.sh"
else
    echo "skip cross-validation (python3 with numpy not found)"
fi

echo "all checks passed"
