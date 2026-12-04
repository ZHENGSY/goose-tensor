// Stands in for the LLM layer: a monomorphic f32 Tensor that wraps the generic
// library's Buffer as a *nested* growable, and returns itself from a function.
namespace derived;

import std;
import base from "../base";

struct Tensor {
    shape: i64[4],
    rank:  i64,
    buf:   base::Buffer<f32>,
}

fn empty() -> Tensor {
    var t = Tensor { shape: [0, 0, 0, 0], rank: 0, buf: base::buffer<f32>() };
    return t;
}

fn zeros(dims: const i64[:]) -> Tensor {
    var t = empty();
    base::reserve(t.buf, dims);
    for i in base::numel(t.buf) {
        t.buf.data[i] = 0.0;
    }
    for i in dims.len { t.shape[i] = dims[i]; }
    t.rank = dims.len;
    return t;
}

// The borrowed view crosses the package boundary too.
fn slice(t: Tensor&) -> f32[:] {
    return base::view(t.buf);
}

fn fill(t: Tensor&, v: f32) {
    var s = slice(t);
    for i in s.len { s[i] = v; }
}
