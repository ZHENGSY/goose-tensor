#!/usr/bin/env python3
"""bench/compare.py -- put the two columns side by side.

Reads two `name value unit` files (Goose, then NumPy) and prints them in the
order of the first, with the ratio. Cases present in one file only are shown
with a dash rather than dropped, so a missing case is visible.
"""

import sys


def read(path):
    d = {}
    order = []
    with open(path) as f:
        for line in f:
            parts = line.split()
            if len(parts) != 3:
                continue
            name, value, unit = parts
            try:
                d[name] = (float(value), unit)
            except ValueError:
                continue
            if name not in order:
                order.append(name)
    return d, order


def main(gpath, rpath):
    g, order = read(gpath)
    r, _ = read(rpath)
    for name in r:
        if name not in order:
            order.append(name)

    w = max(len(n) for n in order)
    print("%-*s %12s %12s %8s" % (w, "case", "goose", "numpy", "goose/np"))
    print("%s %12s %12s %8s" % ("-" * w, "-" * 12, "-" * 12, "-" * 8))
    for name in order:
        gv = g.get(name)
        rv = r.get(name)
        unit = (gv or rv)[1]
        gs = "%10.2f" % gv[0] if gv else "-"
        rs = "%10.2f" % rv[0] if rv else "-"
        ratio = "%.2fx" % (gv[0] / rv[0]) if gv and rv else "-"
        print("%-*s %s %s %8s  %s" % (w, name, gs, rs, ratio, unit))
    print()
    print("goose rows are single-threaded unless the name ends in _mt, which is")
    print("the pool in mt/ over the same kernels. Those have no numpy column:")
    print("comparing them against single-threaded BLAS would be a claim about")
    print("threads, not about code. numpy's matmul itself dispatches to")
    print("Accelerate, which uses AMX on Apple silicon, so read the matmul rows")
    print("as 'distance to the hardware accelerator' and the GB/s rows -- which")
    print("are not BLAS -- as the like-for-like comparison.")


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2])
