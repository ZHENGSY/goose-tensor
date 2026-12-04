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
    print("goose is single-threaded and scalar/NEON; numpy is single-threaded")
    print("but its matmul dispatches to Accelerate, which uses AMX on Apple")
    print("silicon. Treat the GB/s rows as the like-for-like comparison and")
    print("the matmul rows as 'distance to the hardware accelerator'.")


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2])
