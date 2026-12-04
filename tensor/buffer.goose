// tensor/buffer.goose -- the one owning type in the package.
//
// A `View<T>` borrows storage the caller declared. That is the right default for
// a library with no heap, but it forces the caller to spell a length at compile
// time. A `Buffer<T>` removes that: it holds a growable and the shape that goes
// with it, and `reserve` sizes it.
//
// The growable must be the last field (Goose allows one resizable field per
// struct, and it must not be followed by anything whose address moves). A Buffer
// may be returned from a function and nested inside another struct; spike 10 and
// spike 09 verify both. Pass it by reference when the callee is meant to grow the
// caller's storage, which is also how a loop reuses one allocation:
//
//   var w = tensor::buffer<f32>();
//   tensor::zeros(w, [128, 64]);
//   ...
//   tensor::zeros(w, [128, 64]);    // same element count: no growth, no copy
//
// Growth happens only inside `reserve`, `zeros` and `filled`, and always fills
// with a value: Goose never exposes an uninitialised slot.

namespace tensor;

import std;
import core;
import views;
import ops;

struct Buffer<T> {
    shape:   i64[MAX_RANK],
    strides: i64[MAX_RANK],
    rank:    i64,
    data:    T[>..],
}

fn buffer<T>() -> Buffer<T> {
    return Buffer<T> {
        shape:   [0, 0, 0, 0],
        strides: [0, 0, 0, 0],
        rank:    0,
        data:    [],
    };
}

// Size the storage for `dims`, keeping it when the element count is unchanged.
// Elements are left as whatever the buffer held or as the fill a growth used;
// use `zeros` or `filled` when the values matter.
fn reserve<T>(b: Buffer<T>&, dims: const i64[:]) {
    if dims.len < 1 || dims.len > MAX_RANK {
        fail(str("reserve: rank must be 1..", MAX_RANK, ", got ", dims.len));
    }
    var n: i64 = 1;
    for i in dims.len {
        if dims[i] < 0 { fail(str("reserve: axis ", i, " is negative")); }
        n *= dims[i];
    }
    if b.data.len != n { b.data.resize(n, default<T>()); }
    var s: i64 = 1;
    var strides: i64[MAX_RANK] = [0, 0, 0, 0];
    for i in dims.len {
        let k = dims.len - 1 - i;
        strides[k] = s;
        s *= dims[k];
    }
    for i in dims.len { b.shape[i] = dims[i]; }
    for i in MAX_RANK { b.strides[i] = strides[i]; }
    b.rank = dims.len;
}

fn view<T>(b: Buffer<T>&) -> View<T> {
    if b.rank < 1 { fail("view: the buffer has no shape; call zeros or reserve first"); }
    return View<T> { data: b.data[..], shape: b.shape, strides: b.strides, rank: b.rank };
}

fn zeros<T>(b: Buffer<T>&, dims: const i64[:]) {
    reserve(b, dims);
    var v = view(b);
    fill_into(v, default<T>());
}

fn filled<T>(b: Buffer<T>&, dims: const i64[:], value: T) {
    reserve(b, dims);
    var v = view(b);
    fill_into(v, value);
}

// The shape-independent element count, so a loop can compare before reserving.
fn buffer_numel<T>(b: Buffer<T>&) -> i64 {
    return b.data.len;
}
