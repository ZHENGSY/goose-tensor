// tensor/views.goose -- constructing views: contiguous, narrow, reshape,
// broadcast, transpose, permute, squeeze/unsqueeze, flatten, concat.
//
// Everything here is metadata-only except `concat_into`, which copies because
// two separate buffers cannot be joined by a stride. A view never allocates and
// never copies elements.
//
// The two transforms the operators lean on:
//   * broadcast_to sets a stride to 0, so a logical axis re-reads one value;
//   * transpose swaps the last two strides, so `x @ w^T` needs no copy of w.

namespace tensor;

import std;
import core;
import kernels;

fn is_contiguous<T>(v: View<T>) -> bool {
    var s: i64 = 1;
    for i in v.rank {
        let k = v.rank - 1 - i;
        // A size-1 axis is reachable at one offset only, so its stride is
        // irrelevant: `unsqueeze` parks a 0 there and the view stays flat.
        if v.shape[k] > 1 && v.strides[k] != s { return false; }
        s *= v.shape[k];
    }
    return true;
}

fn contiguous<T>(data: T[:], dims: const i64[:]) -> View<T> {
    if dims.len < 1 || dims.len > MAX_RANK {
        fail(str("contiguous: rank must be 1..", MAX_RANK, ", got ", dims.len));
    }
    var shape:   i64[MAX_RANK] = [0, 0, 0, 0];
    var strides: i64[MAX_RANK] = [0, 0, 0, 0];
    var n: i64 = 1;
    for i in dims.len {
        if dims[i] < 0 { fail(str("contiguous: axis ", i, " is negative")); }
        shape[i] = dims[i];
        n *= dims[i];
    }
    if data.len != n {
        fail(str("contiguous: buffer holds ", data.len, " elements, shape needs ", n));
    }
    var s: i64 = 1;
    for i in dims.len {
        let k = dims.len - 1 - i;
        strides[k] = s;
        s *= dims[k];
    }
    return View<T> { data: data, shape: shape, strides: strides, rank: dims.len };
}

// The one constructor that takes the layout from the caller: NumPy's
// `as_strided`, Eigen's `Map<Matrix, Stride>`, Torch's `as_strided`. Every other
// constructor derives the strides; this one is handed them, so it validates
// what the operators assume -- rank in 1..MAX_RANK, non-negative extents, and
// every reachable offset inside `data`.
//
// Strides are in elements and non-negative. No function in this package
// produces a negative stride, and `span` -- which the operators and this
// predicate both use -- assumes the largest offset is reached by positive
// steps. A stride of 0 is legal and means a broadcast axis.
fn can_view_of(data_len: i64, dims: const i64[:], steps: const i64[:]) -> bool {
    if dims.len != steps.len { return false; }
    if dims.len < 1 || dims.len > MAX_RANK { return false; }
    var empty = false;
    for i in dims.len {
        if dims[i] < 0 || (steps[i] < 0 && dims[i] > 1) { return false; }
        if dims[i] == 0 { empty = true; }
    }
    if empty { return true; }
    var reach: i64 = 1;
    for i in dims.len { reach += (dims[i] - 1) * steps[i]; }
    return reach <= data_len;
}

// A view over a caller's layout. `data` is trimmed to the slice the view can
// reach, so a view never carries a claim on elements it cannot address: that is
// what lets the contiguous fast paths fire (`data.len == numel`).
fn view_of<T>(data: T[:], dims: const i64[:], steps: const i64[:]) -> View<T> {
    if !can_view_of(data.len, dims, steps) {
        fail(str("view_of: shape and strides do not fit a buffer of ", data.len));
    }
    var shape:   i64[MAX_RANK] = [0, 0, 0, 0];
    var strides: i64[MAX_RANK] = [0, 0, 0, 0];
    var reach:   i64 = 1;
    var empty = false;
    for i in dims.len {
        shape[i] = dims[i];
        strides[i] = steps[i];
        if dims[i] == 0 { empty = true; }
    }
    if empty {
        reach = 0;
    } else {
        for i in dims.len { reach += (dims[i] - 1) * steps[i]; }
    }
    return View<T> {
        data: data[0..reach], shape: shape, strides: strides, rank: dims.len
    };
}

// Same elements, new shape, only for a contiguous view; metadata-only.
fn reshape<T>(v: View<T>, dims: const i64[:]) -> View<T> {
    if !is_contiguous(v) { fail("reshape: the view must be contiguous; copy it first"); }
    var n: i64 = 1;
    for i in dims.len { n *= dims[i]; }
    if n != numel(v) {
        fail(str("reshape: ", numel(v), " elements cannot become ", n));
    }
    return contiguous(v.data, dims);
}

fn flatten<T>(v: View<T>) -> View<T> {
    var d: i64[1] = [numel(v)];
    return reshape(v, d);
}

// NumPy's rule, as a metadata transform: align from the tail, a size-1 axis
// broadcasts to anything, missing leading axes are size 1. A stride of 0
// makes the axis re-read one value.
fn can_broadcast_to<T>(v: View<T>, dims: const i64[:]) -> bool {
    if dims.len < v.rank || dims.len > MAX_RANK { return false; }
    let lead = dims.len - v.rank;
    for i in dims.len {
        if i < lead {
            if dims[i] < 0 { return false; }
        } else {
            let k = i - lead;
            if v.shape[k] != dims[i] && v.shape[k] != 1 { return false; }
            if dims[i] < 0 { return false; }
        }
    }
    return true;
}

fn broadcast_to<T>(v: View<T>, dims: const i64[:]) -> View<T> {
    if !can_broadcast_to(v, dims) {
        fail(str("broadcast_to: a rank-", v.rank, " view does not fit rank ", dims.len));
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
            shape[i] = dims[i];
            strides[i] = if v.shape[k] == dims[i] { v.strides[k] } else { 0 };
        }
    }
    return View<T> { data: v.data, shape: shape, strides: strides, rank: dims.len };
}

// Swap the last two axes' shape and strides. The data is untouched, so a
// transposed weight is a view, which is what makes `x @ w^T` copy-free.
fn transpose<T>(v: View<T>) -> View<T> {
    if v.rank < 2 { fail("transpose: rank must be at least 2"); }
    var order: i64[MAX_RANK] = [0, 1, 2, 3];
    order[v.rank - 2] = v.rank - 1;
    order[v.rank - 1] = v.rank - 2;
    return permute(v, order[..v.rank]);
}

// General axis permutation: `order[i]` is the source axis that becomes axis i.
fn permute<T>(v: View<T>, order: const i64[:]) -> View<T> {
    if order.len != v.rank {
        fail(str("permute: an order of ", v.rank, " axes is required"));
    }
    var seen:    bool[MAX_RANK] = [false, false, false, false];
    var shape:   i64[MAX_RANK]  = [0, 0, 0, 0];
    var strides: i64[MAX_RANK]  = [0, 0, 0, 0];
    for i in order.len {
        let k = order[i];
        if k < 0 || k >= v.rank { fail(str("permute: axis ", k, " out of range")); }
        if seen[k] { fail(str("permute: axis ", k, " appears twice")); }
        seen[k] = true;
        shape[i] = v.shape[k];
        strides[i] = v.strides[k];
    }
    return View<T> { data: v.data, shape: shape, strides: strides, rank: v.rank };
}

// A sub-range of one axis, all other axes full. The data slice covers exactly
// the reachable span, so the result is valid even when the source is strided.
fn narrow<T>(v: View<T>, axis: i64, start: i64, count: i64) -> View<T> {
    if axis < 0 || axis >= v.rank { fail(str("narrow: axis ", axis, " out of range")); }
    if start < 0 || count < 0 || start + count > v.shape[axis] {
        fail(str("narrow: [", start, ", ", start + count, ") is outside axis ",
                 axis, " of size ", v.shape[axis]));
    }
    var shape = v.shape;
    shape[axis] = count;
    let probe = View<T> { data: v.data, shape: shape, strides: v.strides, rank: v.rank };
    let off = start * v.strides[axis];
    let sp = span(probe);
    return View<T> {
        data: v.data[off..off + sp],
        shape: shape,
        strides: v.strides,
        rank: v.rank,
    };
}

// Rows [from, to) of a rank-2 view.
fn rows<T>(v: View<T>, from: i64, to: i64) -> View<T> {
    if v.rank != 2 { fail("rows: a rank-2 view is required"); }
    return narrow(v, 0, from, to - from);
}

fn squeeze<T>(v: View<T>, axis: i64) -> View<T> {
    if axis < 0 || axis >= v.rank { fail(str("squeeze: axis ", axis, " out of range")); }
    if v.shape[axis] != 1 {
        fail(str("squeeze: axis ", axis, " has ", v.shape[axis], " elements, not 1"));
    }
    if v.rank == 1 { fail("squeeze: cannot remove the only axis"); }
    var shape:   i64[MAX_RANK] = [0, 0, 0, 0];
    var strides: i64[MAX_RANK] = [0, 0, 0, 0];
    var j: i64 = 0;
    for d in v.rank {
        if d != axis {
            shape[j] = v.shape[d];
            strides[j] = v.strides[d];
            j += 1;
        }
    }
    return View<T> { data: v.data, shape: shape, strides: strides, rank: v.rank - 1 };
}

// Insert a size-1 axis. Its stride is 0: only index 0 is ever used, and
// `is_contiguous` ignores size-1 axes, so the view stays flat.
fn unsqueeze<T>(v: View<T>, axis: i64) -> View<T> {
    if axis < 0 || axis > v.rank { fail(str("unsqueeze: axis ", axis, " out of range")); }
    if v.rank + 1 > MAX_RANK { fail(str("unsqueeze: rank ", MAX_RANK, " is the maximum")); }
    var shape:   i64[MAX_RANK] = [0, 0, 0, 0];
    var strides: i64[MAX_RANK] = [0, 0, 0, 0];
    var j: i64 = 0;
    for d in v.rank + 1 {
        if d == axis {
            shape[d] = 1;
            strides[d] = 0;
        } else {
            shape[d] = v.shape[j];
            strides[d] = v.strides[j];
            j += 1;
        }
    }
    return View<T> { data: v.data, shape: shape, strides: strides, rank: v.rank + 1 };
}

// Join two views along `axis`. This is the one copy in the module: two buffers
// cannot be addressed as one by any stride.
fn concat_into<T>(dst: View<T>&, a: View<T>, b: View<T>, axis: i64) {
    if a.rank != b.rank || a.rank != dst.rank {
        fail(str("concat: ranks must match, got ", a.rank, ", ", b.rank, ", ", dst.rank));
    }
    if axis < 0 || axis >= dst.rank { fail(str("concat: axis ", axis, " out of range")); }
    for d in dst.rank {
        if d == axis { continue; }
        if a.shape[d] != b.shape[d] || dst.shape[d] != a.shape[d] {
            fail(str("concat: axis ", d, " must agree in both inputs and the destination"));
        }
    }
    if dst.shape[axis] != a.shape[axis] + b.shape[axis] {
        fail(str("concat: the destination needs ", a.shape[axis] + b.shape[axis],
                 " elements on axis ", axis, ", has ", dst.shape[axis]));
    }
    let na = numel(a);
    let nb = numel(b);
    if axis == 0 && is_contiguous(dst) && is_contiguous(a) && is_contiguous(b) {
        copy_k(dst.data[..na], a.data[..na]);
        copy_k(dst.data[na..na + nb], b.data[..nb]);
        return;
    }
    let split = a.shape[axis];
    let n = numel(dst);
    for i in n {
        var rem:    i64 = i;
        var dof:    i64 = 0;
        var aof:    i64 = 0;
        var bof:    i64 = 0;
        var use_b: bool = false;
        for d in dst.rank {
            let k = dst.rank - 1 - d;
            let x = rem % dst.shape[k];
            rem = rem / dst.shape[k];
            dof += x * dst.strides[k];
            if k == axis && x >= split {
                use_b = true;
                bof += (x - split) * b.strides[k];
            } else if k == axis {
                aof += x * a.strides[k];
            } else {
                aof += x * a.strides[k];
                bof += x * b.strides[k];
            }
        }
        dst.data[dof] = if use_b { b.data[bof] } else { a.data[aof] };
    }
}
