#!/bin/sh
# xval/run.sh -- build the C ABI and cross-validate the library against NumPy.
#
#   sh xval/run.sh
#   sh xval/run.sh -v          # every check, not just the failures
#
# Needs a C compiler and a python3 with numpy. GOOSE and PYTHON may name
# binaries that are not on PATH.

set -eu
cd "$(dirname "$0")/.."

GOOSE=${GOOSE:-goose}
PYTHON=${PYTHON:-python3}

fail() { echo "FAIL  $*"; exit 1; }

mkdir -p xval/build

echo "== emit C =="
"$GOOSE" --standalone -o xval/build/capi.c --header xval/build/capi.h \
    xval/host.goose || fail "goose --standalone"

echo "== compile the shared library =="
case "$(uname -s)" in
    Darwin) cc -O2 -fPIC -dynamiclib xval/build/capi.c -o xval/build/libxt.dylib -lm -pthread ;;
    *)      cc -O2 -fPIC -shared   xval/build/capi.c -o xval/build/libxt.so   -lm -pthread ;;
esac

echo "== cross-validate against numpy =="
"$PYTHON" xval/ref/check.py "$@" || exit 1
