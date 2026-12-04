// tensor/views.goose -- constructing views: contiguous, broadcast, transpose,
// reshape and row slicing. Every operation here is metadata-only; none copies.
//
// The two operators the design leans on:
//   * broadcast_to sets a stride to 0, so the logical axis re-reads one value;
//   * transpose swaps the last two strides, so `x @ w^T` needs no copy of w.

namespace tensor;

import std;
import core;

fn is_contiguous<T>(v: View<T>) -> bool {
    var s: i64 = 1;
    for i in v.rank {
        let k = v.rank - 1 - i;
        if v.strides[k] != s { return false; }
        s *= v.shape[k];
    }
    return true;
}

fn contiguous<T>(data: T[:], dims: const i64[:]) -> View<T> {
    if dims.len < 1 || dims.len > MAX_RANK { fail("rank must be between 1 and 4"); }
    var shape:   i64[MAX_RANK] = [0, 0, 0, 0];
    var strides: i64[MAX_RANK] = [0, 0, 0, 0];
    var n: i64 = 1;
    for i in dims.len {
        if dims[i] < 0 { fail("a dimension cannot be negative"); }
        shape[i] = dims[i];
        n *= dims[i];
    }
    if data.len != n { fail("contiguous: buffer length does not match the shape"); }
    var s: i64 = 1;
    for i in dims.len {
        let k = dims.len - 1 - i;
        strides[k] = s;
        s *= dims[k];
    }
    return View<T> { data: data, shape: shape, strides: strides, rank: dims.len };
}

// Same elements, new shape, only for a contiguous view; metadata-only.
fn reshape<T>(v: View<T>, dims: const i64[:]) -> View<T> {
    if !is_contiguous(v) { fail("reshape: the view must be contiguous"); }
    var n: i64 = 1;
    for i in dims.len { n *= dims[i]; }
    if n != numel(v) { fail("reshape: the new shape changes the element count"); }
    return contiguous(v.data, dims);
}

// NumPy's rule, as a metadata transform: align from the tail, a size-1 axis
// broadcasts to anything, missing leading axes are size 1. A stride of 0
// makes the axis re-read one value.
fn broadcast_to<T>(v: View<T>, dims: const i64[:]) -> View<T> {
    if dims.len < v.rank || dims.len > MAX_RANK {
        fail("broadcast_to: incompatible rank");
    }
    var shape:   i64[MAX_RANK] = [0, 0, 0, 0];
    var strides: i64[MAX_RANK] = [0, 0, 0, 0];
    let lead = dims.len - v.rank;
    for i in dims.len {
        if i < lead {
            shape[i] = dims[i];
            strides[i] = 0;
        } else {
            let k = i - lead;
            if v.shape[k] == dims[i] {
                shape[i] = dims[i];
                strides[i] = v.strides[k];
            } else if v.shape[k] == 1 {
                shape[i] = dims[i];
                strides[i] = 0;
            } else {
                fail("broadcast_to: incompatible shapes");
            }
        }
    }
    return View<T> { data: v.data, shape: shape, strides: strides, rank: dims.len };
}

// Swap the last two axes' shape and strides. The data is untouched, so a
// transposed weight is a view, which is what makes `x @ w^T` copy-free.
fn transpose<T>(v: View<T>) -> View<T> {
    if v.rank < 2 { fail("transpose: rank must be at least 2"); }
    var shape = v.shape;
    var strides = v.strides;
    let a = v.rank - 2;
    let b = v.rank - 1;
    let ts = shape[a];
    shape[a] = shape[b];
    shape[b] = ts;
    let tv = strides[a];
    strides[a] = strides[b];
    strides[b] = tv;
    return View<T> { data: v.data, shape: shape, strides: strides, rank: v.rank };
}

// Rows [from, to) of a rank-2 view, as a contiguous sub-slice of its buffer.
fn rows<T>(v: View<T>, from: i64, to: i64) -> View<T> {
    if v.rank != 2 { fail("rows: a rank-2 view is required"); }
    if from < 0 || to < from || to > v.shape[0] { fail("rows: range out of bounds"); }
    let off = from * v.strides[0];
    let n = (to - from) * v.shape[1];
    var shape = v.shape;
    shape[0] = to - from;
    return View<T> { data: v.data[off..off + n], shape: shape, strides: v.strides, rank: 2 };
}
