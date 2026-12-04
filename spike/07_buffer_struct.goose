// spike/07 -- can a generic struct own a growable (`T[>..]`) as its last
// field, and can a function resize and fill it? This decides whether a
// Buffer<T> owner type is expressible, i.e. whether `zeros`-style helpers can
// exist without the caller spelling the length at compile time.

import std;

struct Buffer<T> {
    shape: i64[4],
    rank:  i64,
    data:  T[>..],
}

// Resize through a borrowed buffer, keeping the storage when the count matches.
fn reset<T>(b: Buffer<T>&, dims: const i64[:]) {
    var n: i64 = 1;
    for i in dims.len { n *= dims[i]; }
    if b.data.len != n { b.data.resize(n, default<T>()); }
    for i in dims.len { b.shape[i] = dims[i]; }
    b.rank = dims.len;
}

fn fill<T>(b: Buffer<T>&, v: T) {
    for i in b.data.len { b.data[i] = v; }
}

fn main() {
    var b: Buffer<f32> = Buffer<f32> { shape: [0, 0, 0, 0], rank: 0, data: [] };
    reset(b, [2, 3]);
    fill(b, 1.5);
    print("len=", b.data.len, " rank=", b.rank, " v=", b.data[5]);
    reset(b, [6]);
    print("reuse len=", b.data.len, " v=", b.data[0]);
    reset(b, [2, 2]);
    print("shrink len=", b.data.len);
}
