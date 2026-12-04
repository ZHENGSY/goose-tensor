// Stands in for the generic library: a generic owning Buffer plus a borrowed
// view, exactly the shape goose-tensor exports as `tensor`.
namespace base;

import std;

let MAX_RANK = 4;

struct Buffer<T> {
    shape: i64[MAX_RANK],
    rank:  i64,
    data:  T[>..],
}

fn buffer<T>() -> Buffer<T> {
    return Buffer<T> { shape: [0, 0, 0, 0], rank: 0, data: [] };
}

fn reserve<T>(b: Buffer<T>&, dims: const i64[:]) {
    var n: i64 = 1;
    for i in dims.len { n *= dims[i]; }
    if b.data.len != n { b.data.resize(n, default<T>()); }
    for i in dims.len { b.shape[i] = dims[i]; }
    b.rank = dims.len;
}

fn view<T>(b: Buffer<T>&) -> T[:] {
    return b.data[..];
}

fn numel<T>(b: Buffer<T>&) -> i64 {
    return b.data.len;
}
