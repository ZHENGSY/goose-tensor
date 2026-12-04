// tensor/reduce.goose -- full and single-axis reductions.
//
// Single-axis only for now; multi-axis and keepdims are a later layer. The
// axis reduction walks the source in logical order and maps each coordinate to
// the destination with one dimension removed, so either side may be strided.

namespace tensor;

import std;
import core;
import views;
import ops;

fn sum_all<T>(v: View<T>) -> T {
    var s = default<T>();
    let n = numel(v);
    for i in n { s += v.data[at_linear(v, i)]; }
    return s;
}

fn max_all<T>(v: View<T>) -> T {
    let n = numel(v);
    if n == 0 { fail("max_all: empty view"); }
    var m = v.data[at_linear(v, 0)];
    for i in 1..n {
        let x = v.data[at_linear(v, i)];
        if x > m { m = x; }
    }
    return m;
}

fn mean_all<T>(v: View<T>) -> T {
    let n = numel(v);
    if n == 0 { fail("mean_all: empty view"); }
    return sum_all(v) / n;
}

// dst rank = src rank - 1, with `axis` removed.
fn sum_axis_into<T>(dst: View<T>&, src: View<T>, axis: i64) {
    if axis < 0 || axis >= src.rank { fail("sum_axis: axis out of range"); }
    if dst.rank != src.rank - 1 { fail("sum_axis: destination rank must be one less"); }
    var map: i64[MAX_RANK] = [0, 0, 0, 0];
    var j: i64 = 0;
    for d in src.rank {
        if d != axis {
            if dst.shape[j] != src.shape[d] { fail("sum_axis: destination shape mismatch"); }
            map[d] = j;
            j += 1;
        }
    }
    fill_into(dst, default<T>());
    let n = numel(src);
    for linear in n {
        var rem = linear;
        var so:  i64 = 0;
        var dof: i64 = 0;
        for d in src.rank {
            let k = src.rank - 1 - d;
            let x = rem % src.shape[k];
            rem = rem / src.shape[k];
            so += x * src.strides[k];
            if k != axis { dof += x * dst.strides[map[k]]; }
        }
        dst.data[dof] += src.data[so];
    }
}

fn mean_axis_into<T>(dst: View<T>&, src: View<T>, axis: i64) {
    sum_axis_into(dst, src, axis);
    let d = src.shape[axis];
    let n = numel(dst);
    for i in n {
        let off = at_linear(dst, i);
        dst.data[off] = dst.data[off] / d;
    }
}
