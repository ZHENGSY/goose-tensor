// tensor/core.goose -- the borrowed N-d view and its indexing.
//
// The library owns nothing. A View is a slice plus shape and strides; the
// caller's buffer is the storage and the compiler checks its lifetime. Nothing
// here allocates.
//
// Goose fact that shapes this type: a type parameter is always a type, never a
// size (`fn f<N>(a: i64[N])` is rejected), so the rank cannot be encoded in the
// type. Shape and strides are run-time metadata bounded by MAX_RANK.

namespace tensor;

import std;

let MAX_RANK = 4;

struct View<T> {
    data:    T[:],
    shape:   i64[MAX_RANK],
    strides: i64[MAX_RANK],
    rank:    i64,
}

fn fail(what: u8[:]) {
    abort(str("tensor: ", what));
}

fn numel<T>(v: View<T>) -> i64 {
    var n: i64 = 1;
    for i in v.rank { n *= v.shape[i]; }
    return n;
}

fn last_dim<T>(v: View<T>) -> i64 {
    if v.rank < 1 { fail("last_dim: rank must be at least 1"); }
    return v.shape[v.rank - 1];
}

// Physical offset of a logical index; every axis is bounds-checked.
fn offset<T>(v: View<T>, idx: const i64[:]) -> i64 {
    if idx.len != v.rank { fail("index rank does not match the view rank"); }
    var off: i64 = 0;
    for i in idx.len {
        if idx[i] < 0 || idx[i] >= v.shape[i] { fail("index out of bounds"); }
        off += idx[i] * v.strides[i];
    }
    return off;
}

fn get<T>(v: View<T>, idx: const i64[:]) -> T {
    return v.data[offset(v, idx)];
}

fn set<T>(v: View<T>&, idx: const i64[:], value: T) {
    v.data[offset(v, idx)] = value;
}

// Offset of the `linear`-th element in row-major logical order. The operators
// iterate a logical linear index, so they never assume a contiguous view.
fn lin_offset(shape: const i64[:], strides: const i64[:], linear: i64) -> i64 {
    var off: i64  = 0;
    var rem: i64  = linear;
    for d in shape.len {
        let k = shape.len - 1 - d;
        let x = rem % shape[k];
        rem = rem / shape[k];
        off += x * strides[k];
    }
    return off;
}

fn at_linear<T>(v: View<T>, linear: i64) -> i64 {
    return lin_offset(v.shape[..v.rank], v.strides[..v.rank], linear);
}
