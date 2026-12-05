// linalg.goose -- the transforms that are not a single elementwise map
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
//
// Two loops over the same three passes, chosen like the elementwise operators:
// the region is unit-stride in both views (the row of a row-major view, which
// is every softmax over the last axis), the passes run over a slice in the
// `checkfree` kernel; otherwise they run over the strided reference loop. The
// split is worth 5x on 256x256, because the reference loop carries two bounds
// checks and two multiplies per element and neither pass vectorises.

namespace tensor;

import std;
import math;
import core;
import views;
import ops;
import kernels;

// Three passes over one contiguous region of `len` starting at `off`. Not
// `simd`: there are two reductions here (the max and the sum) and a vectorised
// reassociation would change the last bits, for the same reason `sum_k` is not
// `simd`.
//
// The region is (offset, length) rather than a slice because `checkfree` cannot
// relate the bounds of a slice built inside the kernel to the length it was
// built from; with the offset it can put `off + i < len` together from the
// `assert` below and the loop condition.
// Three passes over one contiguous region of `len`, given as a slice of exactly
// that length. Not `simd`: there are two reductions here (the max and the sum)
// and a vectorised reassociation would change the last bits, for the same
// reason `sum_k` is not `simd`.
//
// A slice rather than (offset, length) because `checkfree` proves element
// indices against a slice's own length, and cannot relate an offset it is given
// to the length of the buffer it indexes into. The slice is built by the
// caller, once per region.
checkfree fn softmax_run_k<T>(dst: T[:], src: const T[:], len: i64) {
    assert(len > 0);
    assert(dst.len >= len);
    assert(src.len >= len);
    var m = src[0];
    for i in 1..len {
        let x = src[i];
        if x > m { m = x; }
    }
    var s = default<T>();
    for i in len {
        let e = exp(src[i] - m);
        dst[i] = e;
        s += e;
    }
    // One reciprocal for the region, not one division per element: the divisor
    // is the same for every element of the region.
    let inv = (1.0 as T) / s;
    for i in len { dst[i] = dst[i] * inv; }
}

// The same, for a whole buffer of consecutive regions. The slices are built
// here, where a bounds check per region costs nothing against three passes over
// its elements.
fn softmax_flat_k<T>(dst: T[:], src: const T[:], len: i64) {
    if dst.len != src.len {
        fail("softmax: the destination must have the source's shape");
    }
    let n = src.len;
    var off: i64 = 0;
    while off + len <= n {
        softmax_run_k(dst[off..off + len], src[off..off + len], len);
        off += len;
    }
}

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
    if sa == 1 && da == 1 {
        if is_contiguous(src) && is_contiguous(dst) && axis == src.rank - 1 {
            let n = numel(src);
            softmax_flat_k(flat(dst, n), flat(src, n), len);
            return;
        }
        // Unit-stride regions that are not consecutive: one kernel call each.
        for r in regions {
            let base  = region_offset(src, axis, r);
            let dbase = region_offset(dst, axis, r);
            softmax_run_k(dst.data[dbase..dbase + len],
                          src.data[base..base + len], len);
        }
        return;
    }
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
        // The same reciprocal the kernel above uses, and for the same reason:
        // `x / s` and `x * (1/s)` do not round alike, and this path must agree
        // with the kernel bit for bit or the result depends on the layout.
        let inv = (1.0 as T) / s;
        for i in len {
            let o = dbase + i * da;
            dst.data[o] = dst.data[o] * inv;
        }
    }
}

// Softmax over the last axis: the row-wise form of a logit matrix.
fn softmax_into<T>(dst: View<T>&, src: View<T>) {
    softmax_axis_into(dst, src, src.rank - 1);
}
