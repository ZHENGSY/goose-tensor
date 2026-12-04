// tensor/linalg.goose -- the transforms that are not a single elementwise map
// or a plain reduction: currently softmax along one axis.
//
// Softmax is computed per region (all coordinates of the other axes fixed) with
// three passes over that region and one scalar per region: max for stability,
// then exp into the destination while summing, then the normalisation. No
// temporary buffer is needed, which is why it fits a library that cannot
// allocate.
//
// The destination must have the same shape as the source and must not alias it:
// the exp values overwrite the source's inputs as they are read.

namespace tensor;

import std;
import math;
import core;
import views;
import ops;

fn softmax_axis_into<T>(dst: View<T>&, src: View<T>, axis: i64) {
    if !same_shape(dst, src) {
        fail("softmax: the destination must have the source's shape");
    }
    if axis < 0 || axis >= src.rank {
        fail(str("softmax: axis ", axis, " out of range for rank ", src.rank));
    }
    let len = src.shape[axis];
    if len == 0 { fail("softmax: an empty axis has no distribution"); }
    let regions = numel(src) / len;
    let sa = src.strides[axis];
    let da = dst.strides[axis];
    for r in regions {
        let base  = region_offset(src, axis, r);
        let dbase = region_offset(dst, axis, r);
        var m = src.data[base];
        for i in 1..len {
            let x = src.data[base + i * sa];
            if x > m { m = x; }
        }
        var s = default<T>();
        for i in len {
            let e = exp(src.data[base + i * sa] - m);
            dst.data[dbase + i * da] = e;
            s += e;
        }
        for i in len {
            let o = dbase + i * da;
            dst.data[o] = dst.data[o] / s;
        }
    }
}

// Softmax over the last axis: the row-wise form of a logit matrix.
fn softmax_into<T>(dst: View<T>&, src: View<T>) {
    softmax_axis_into(dst, src, src.rank - 1);
}
