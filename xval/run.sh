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
# Two builds of the same C. The second defines TS_FORCE_SOFT, which puts the
# f16 conversion on its integer fallback instead of `_Float16`; nothing else in
# the library changes. A path that only runs under TinyCC would otherwise never
# be compiled by anything that can be tested.
case "$(uname -s)" in
    Darwin)
        cc -O2 -fPIC -dynamiclib xval/build/capi.c -o xval/build/libxt.dylib -lm -pthread
        cc -O2 -fPIC -dynamiclib -DTS_FORCE_SOFT xval/build/capi.c \
            -o xval/build/libxt_soft.dylib -lm -pthread
        ;;
    *)
        cc -O2 -fPIC -shared xval/build/capi.c -o xval/build/libxt.so -lm -pthread
        cc -O2 -fPIC -shared -DTS_FORCE_SOFT xval/build/capi.c \
            -o xval/build/libxt_soft.so -lm -pthread
        ;;
esac

echo "== cross-validate against numpy =="
"$PYTHON" xval/ref/check.py "$@" || exit 1

echo
echo "== f16 against numpy =="
"$PYTHON" xval/ref/half.py || exit 1

# The software conversion, checked the same way when the build produced it.
if [ -f xval/build/libxt_soft.dylib ] || [ -f xval/build/libxt_soft.so ]; then
    echo
    echo "== f16 software fallback (_Float16 disabled) =="
    XT_LIB=soft "$PYTHON" xval/ref/half.py || exit 1
fi
