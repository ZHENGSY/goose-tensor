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
# Any warning fails the run: they print into every consumer's build, and the
# package is small enough that zero is a reachable target.
warn=$("$GOOSE" check tensor.goose 2>&1 | grep -c "warning:" || true)
[ "$warn" -eq 0 ] || fail "$warn warnings in the package"
"$GOOSE" check tensor.goose || fail "tensor.goose"
"$GOOSE" check mt.goose || fail "mt.goose"

echo "== unit checks =="
"$GOOSE" run tests/tensor_test.goose || fail "tests/tensor_test.goose"

echo "== vector kernels, bit for bit, in C =="
mkdir -p tests/build
${CC:-cc} -O2 -DTS_STANDALONE -I include tests/simd_check.c \
    -o tests/build/simd_check || fail "compile tests/simd_check.c"
./tests/build/simd_check || fail "tests/simd_check.c"

echo "== overload dispatch (TinyCC, C kernels on the scalar path) =="
"$GOOSE" run tests/vec_test.goose || fail "tests/vec_test.goose (run)"

echo "== overload dispatch (clang, NEON or SSE2/AVX2) =="
"$GOOSE" build tests/vec_test.goose -o tests/build/vec_test >/dev/null \
    || fail "build tests/vec_test.goose"
./tests/build/vec_test || fail "tests/vec_test.goose (build)"

echo "== threaded products (clang, a real pool) =="
"$GOOSE" build tests/mt_test.goose -o tests/build/mt_test >/dev/null \
    || fail "build tests/mt_test.goose"
./tests/build/mt_test || fail "tests/mt_test.goose"

# The x86 kernels, on an Apple-silicon Mac: Rosetta runs x86-64 code, and it
# implements AVX2 without advertising it in cpuid, so the wide path needs
# -DTS_FORCE_AVX2 to be reached. Both runs compare against the scalar loops.
if [ "$(uname -s)" = Darwin ] && [ "$(uname -m)" = arm64 ] && arch -x86_64 true 2>/dev/null; then
    echo "== x86-64 kernels under Rosetta (SSE2) =="
    if clang -target x86_64-apple-macos11 -O2 -DTS_STANDALONE -I include \
        tests/simd_check.c -o tests/build/simd_check_x86 2>/dev/null; then
        arch -x86_64 ./tests/build/simd_check_x86 || fail "SSE2 kernels"
        echo "== x86-64 kernels under Rosetta (AVX2 forced) =="
        clang -target x86_64-apple-macos11 -O2 -DTS_STANDALONE -DTS_FORCE_AVX2 \
            -I include tests/simd_check.c \
            -o tests/build/simd_check_avx2 2>/dev/null || fail "x86 AVX2 build"
        arch -x86_64 ./tests/build/simd_check_avx2 || fail "AVX2 kernels"
    else
        echo "skip (no x86-64 macOS target in this SDK)"
    fi
fi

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
