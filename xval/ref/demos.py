"""ref/demos.py -- the ported examples, checked against NumPy.

Each demo is a Goose program under xval/demos/ that reproduces a published
example from another tensor library: the NumPy broadcasting guide, the Eigen
"Getting started" tutorial, PyTorch's scaled-dot-product attention and
LayerNorm, and the ggml / llama.cpp operator conventions.

The program prints `<key> <value>` lines. This module recomputes the same numbers
in NumPy -- from the same inputs, written out again below -- and compares them.
The demos are executed with `goose run`, so a demo that stops compiling or
starts printing something else fails here too.
"""

import os
import subprocess

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
GOOSE = os.environ.get("GOOSE", "goose")


# --- inputs, transcribed from the demo programs -------------------------------
#
# The literals below are the same literals the demos carry. They are written
# twice on purpose: a shared input file would turn one mistake into two matching
# mistakes, which is the failure mode a cross-check exists to prevent.

def broadcast_case():
    col = np.array([1.0, 2.0, 3.0], dtype=np.float32).reshape(3, 1)
    row = np.array([10.0, 20.0, 30.0, 40.0], dtype=np.float32).reshape(1, 4)
    x = np.arange(1.0, 13.0, dtype=np.float32).reshape(3, 4)
    mu = x.mean(axis=0)
    e = {}
    for i in range(3):
        for j in range(4):
            e["sum_%d_%d" % (i, j)] = col[i, 0] + row[0, j]
            e["outer_%d_%d" % (i, j)] = col[i, 0] * row[0, j]
            e["centred_%d_%d" % (i, j)] = x[i, j] - mu[j]
    for j in range(4):
        e["colmean_%d" % j] = mu[j]
    e["total_0"] = x.sum()
    return e


def eigen_case():
    a = np.array([[1.0, 2.0], [3.0, 4.0], [5.0, 6.0]], dtype=np.float32)
    b = np.array([[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]], dtype=np.float32)
    m3 = a @ b
    e = {}
    for i in range(3):
        for j in range(3):
            e["m3_%d_%d" % (i, j)] = m3[i, j]
    for i in range(2):
        for j in range(3):
            e["tr_%d_%d" % (i, j)] = a.T[i, j]
    for j in range(3):
        e["colsum_%d" % j] = m3.sum(axis=0)[j]
    for i in range(3):
        e["rowmax_%d" % i] = m3.max(axis=1)[i]
    e["total_0"] = m3.sum()
    mv = a @ np.array([1.0, 2.0], dtype=np.float32)
    for i in range(3):
        e["mv_%d" % i] = mv[i]
    return e


def attention_case():
    q = np.array([[0.5, -0.2, 0.1, 0.3],
                  [0.1, 0.4, -0.3, 0.2],
                  [-0.2, 0.1, 0.6, -0.4]], dtype=np.float32)
    k = np.array([[0.3, 0.1, -0.2, 0.5],
                  [-0.1, 0.2, 0.4, -0.3],
                  [0.2, -0.5, 0.1, 0.3]], dtype=np.float32)
    v = np.array([[1.0, 0.0, -1.0, 0.5],
                  [0.0, 1.0, 0.5, -0.5],
                  [-1.0, 0.5, 0.0, 1.0]], dtype=np.float32)
    x = q.copy()
    gamma = np.array([1.0, 1.0, 1.5, 0.5], dtype=np.float32)
    beta = np.array([0.1, 0.0, -0.1, 0.2], dtype=np.float32)
    eps = 1e-5

    scores = (q @ k.T) * np.float32(0.5)
    p = np.exp(scores - scores.max(axis=1, keepdims=True))
    p = p / p.sum(axis=1, keepdims=True)
    attn = p @ v

    mu = x.mean(axis=1, keepdims=True)
    var = ((x - mu) ** 2).mean(axis=1, keepdims=True)   # biased, as LayerNorm is
    ln = ((x - mu) / np.sqrt(var + eps)) * gamma + beta

    e = {}
    for i in range(3):
        for j in range(3):
            e["scores_%d_%d" % (i, j)] = scores[i, j]
            e["probs_%d_%d" % (i, j)] = p[i, j]
        for j in range(4):
            e["attn_%d_%d" % (i, j)] = attn[i, j]
            e["ln_%d_%d" % (i, j)] = ln[i, j]
        e["mean_%d" % i] = mu[i, 0]
        e["var_%d" % i] = var[i, 0]
    return e


def ggml_case():
    a = np.array([[0.5, -0.25, 1.0],
                  [0.1, 0.75, -0.5]], dtype=np.float32)     # ne = {3, 2}
    b = np.array([[0.2, -0.4, 0.6],
                  [1.0, 0.5, -0.1],
                  [-0.3, 0.8, 0.25]], dtype=np.float32)     # ne = {3, 3}
    eps = 1e-6

    # ggml_mul_mat(a, b) with a (n, k) and b (m, k): result (m, n) = b @ a^T.
    r = b @ a.T
    p = np.exp(a - a.max(axis=1, keepdims=True))
    p = p / p.sum(axis=1, keepdims=True)
    rms = a / np.sqrt((a * a).mean(axis=1, keepdims=True) + eps)
    mu = a.mean(axis=1, keepdims=True)
    ln = (a - mu) / np.sqrt(((a - mu) ** 2).mean(axis=1, keepdims=True) + eps)

    e = {}
    for i in range(3):
        for j in range(2):
            e["mulmat_%d_%d" % (i, j)] = r[i, j]
    for i in range(2):
        for j in range(3):
            e["softmax_%d_%d" % (i, j)] = p[i, j]
            e["rmsnorm_%d_%d" % (i, j)] = rms[i, j]
            e["ln_%d_%d" % (i, j)] = ln[i, j]
    return e


def tinygrad_case():
    """The two README fragments, recomputed from the same literals."""
    three = np.array([1.0, 2.0, 3.0], dtype=np.float32)
    A = np.array([[1.0, 2.0, 3.0], [4.0, 5.0, 6.0], [7.0, 8.0, 9.0]], dtype=np.float32)
    B = np.array([[1.0, 0.0, 1.0], [0.0, 1.0, 1.0], [1.0, 1.0, 0.0]], dtype=np.float32)
    e = {}
    for i in range(3):
        e["tg_add1_%d" % i] = three[i] + 1.0

    # (a.reshape(N,1,N) * b.T.reshape(1,N,N)).sum(axis=2), with N = 3.
    bcast = (A.reshape(3, 1, 3) * B.T.reshape(1, 3, 3)).sum(axis=2)
    direct = A @ B
    for i in range(3):
        for j in range(3):
            e["tg_bcast_mm_%d_%d" % (i, j)] = bcast[i, j]
            e["tg_direct_mm_%d_%d" % (i, j)] = direct[i, j]

    # x.flatten(1).dot(l1).relu().dot(l2)
    X = np.array([[1.0, 2.0], [3.0, 4.0], [5.0, 6.0], [7.0, 8.0]],
                 dtype=np.float32).reshape(2, 2, 2)
    L1 = np.array([[0.5, -0.25, 0.125], [0.25, 0.5, -0.125],
                   [-0.5, 0.125, 0.25], [0.125, -0.5, 0.5]], dtype=np.float32)
    L2 = np.array([[1.0, 0.0, -1.0], [0.5, 0.5, 0.5], [-0.5, 0.25, 0.0]],
                  dtype=np.float32)
    h = np.maximum(X.reshape(2, 4) @ L1, 0.0)
    y = h @ L2
    for i in range(2):
        for j in range(3):
            e["tg_linear_%d_%d" % (i, j)] = y[i, j]
    return e


def xtensor_case():
    """The README's three examples, at the shapes it shows."""
    e = {}
    arr1 = np.array([[1.0, 2.0, 3.0], [2.0, 5.0, 7.0], [2.0, 5.0, 7.0]], dtype=np.float32)
    arr2 = np.array([5.0, 6.0, 7.0], dtype=np.float32)
    res = arr1[1] + arr2                      # README: {7, 11, 14}
    for j in range(3):
        e["xt_view_add_%d" % j] = res[j]

    nine = np.arange(1.0, 10.0, dtype=np.float32).reshape(3, 3)
    for i in range(3):
        for j in range(3):
            e["xt_reshape_%d_%d" % (i, j)] = nine[i, j]

    lhs = np.arange(1.0, 9.0, dtype=np.float32).reshape(4, 2, 1)
    rhs = np.arange(1.0, 7.0, dtype=np.float32).reshape(2, 3)
    s3 = lhs + rhs                            # (4,2,3)
    for i in range(4):
        for j in range(2):
            for k in range(3):
                e["xt_bcast_%d_%d_%d" % (i, j, k)] = s3[i, j, k]

    # The tail-alignment rule: (2,) reaches (4,2) but not (2,3). numpy raises on
    # the second, which is the same answer the library's predicate gives.
    two = np.arange(2.0, dtype=np.float32)
    try:
        np.broadcast_shapes(two.shape, (2, 3))
        e["xt_bcast_rejects_2_to_23"] = 0.0
    except ValueError:
        e["xt_bcast_rejects_2_to_23"] = 1.0
    try:
        np.broadcast_shapes(two.shape, (4, 2))
        e["xt_bcast_accepts_2_to_42"] = 1.0
    except ValueError:
        e["xt_bcast_accepts_2_to_42"] = 0.0
    return e


DEMOS = [
    ("broadcast", "xval/demos/broadcast.goose", broadcast_case),
    ("eigen", "xval/demos/eigen.goose", eigen_case),
    ("attention", "xval/demos/attention.goose", attention_case),
    ("ggml", "xval/demos/ggml.goose", ggml_case),
    ("tinygrad", "xval/demos/tinygrad.goose", tinygrad_case),
    ("xtensor", "xval/demos/xtensor.goose", xtensor_case),
]


def _run(rel_path):
    """Run a demo, return ({key: value}, "") or (None, why)."""
    try:
        p = subprocess.run([GOOSE, "run", os.path.join(ROOT, rel_path)],
                           capture_output=True, text=True, timeout=300)
    except FileNotFoundError:
        return None, "goose is not on PATH (set GOOSE)"
    except subprocess.TimeoutExpired:
        return None, "timed out"
    if p.returncode != 0:
        tail = (p.stderr or p.stdout).strip().splitlines()
        return None, (tail[-1] if tail else "exit %d" % p.returncode)
    got = {}
    for line in p.stdout.splitlines():
        parts = line.split()
        if len(parts) != 2:
            continue
        try:
            got[parts[0]] = float(parts[1])
        except ValueError:
            continue
    return got, ""


def run(check, close, diff, documented):
    print("== ported demos (numpy, eigen, pytorch, ggml, tinygrad, xtensor) ==")
    for name, path, build in DEMOS:
        got, err = _run(path)
        if got is None:
            check("demo %s runs" % name, False, err)
            continue
        check("demo %s runs" % name, True)
        expect = build()
        missing = sorted(set(expect) - set(got))
        extra = sorted(set(got) - set(expect))
        check("demo %s prints every expected value" % name, not missing,
              "missing %s" % missing[:4] if missing else "")
        check("demo %s prints nothing unexpected" % name, not extra,
              "extra %s" % extra[:4] if extra else "")
        bad = []
        for key in sorted(expect):
            if key not in got:
                continue
            want = float(expect[key])
            if abs(got[key] - want) > 2e-5 * max(1.0, abs(want)):
                bad.append("%s %.8g vs %.8g" % (key, got[key], want))
        check("demo %s matches numpy" % name, not bad,
              "%d values differ, e.g. %s" % (len(bad), bad[:2]))
