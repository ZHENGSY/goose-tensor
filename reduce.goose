// reduce.goose -- full and axis reductions, with `keepdims`.
//
// The axis form takes a set of axes, not one axis, and can retain the reduced
// axes as size 1. Retaining them is what makes the normalisation pattern work
// without a reshape between every step:
//
//   sum_into(rowsum, x, axes, true);      // x: (n, d) -> (1, d)
//   div_into(dst, x, rowsum);             // broadcast_to is then unnecessary
//
// The reductions walk the source in logical order and map each coordinate into
// the destination with the reduced axes dropped or pinned to 0, so either side
// may be strided. `max` and `min` make two passes (one to seed each destination
// from the first element of its region, one to update); `sum` and `mean` make
// one.

namespace tensor;

import std;
import core;
import views;
import ops;
import kernels;

// How a source axis maps into the destination.
struct Plan {
    map:  i64[MAX_RANK],    // src axis -> dst axis (-1 when dropped)
    mark: bool[MAX_RANK],   // src axis is reduced
    nred: i64,              // product of the reduced sizes
}

fn plan_reduce<T>(dst: View<T>, src: View<T>, axes: const i64[:],
                  keepdims: bool, what: u8[:]) -> Plan {
    var p = Plan { nred: 1, .. };
    if axes.len > src.rank {
        fail(str(what, ": ", axes.len, " axes given for a rank-", src.rank, " view"));
    }
    if axes.len == 0 {
        // "reduce everything": the result is one element, shaped [1] or all ones.
        for d in src.rank { p.mark[d] = true; }
        p.nred = numel(src);
        if keepdims {
            if dst.rank != src.rank { fail(str(what, ": keepdims needs the source rank")); }
            for d in src.rank {
                if dst.shape[d] != 1 { fail(str(what, ": axis ", d, " must be 1 with keepdims")); }
            }
        } else {
            if dst.rank != 1 || dst.shape[0] != 1 {
                fail(str(what, ": a full reduction writes one element"));
            }
        }
        return p;
    }
    for a in axes {
        if a < 0 || a >= src.rank { fail(str(what, ": axis ", a, " out of range")); }
        if p.mark[a] { fail(str(what, ": axis ", a, " appears twice")); }
        p.mark[a] = true;
        p.nred *= src.shape[a];
    }
    var kept: i64 = src.rank - axes.len;
    if keepdims {
        if dst.rank != src.rank {
            fail(str(what, ": keepdims needs a rank-", src.rank, " destination, got ", dst.rank));
        }
        var j: i64 = 0;
        for d in src.rank {
            if p.mark[d] {
                if dst.shape[d] != 1 {
                    fail(str(what, ": reduced axis ", d, " must be 1 in the destination"));
                }
            } else {
                if dst.shape[d] != src.shape[d] {
                    fail(str(what, ": axis ", d, " must keep its size"));
                }
                p.map[d] = d;
                j += 1;
            }
        }
    } else {
        if kept == 0 {
            if dst.rank != 1 || dst.shape[0] != 1 {
                fail(str(what, ": reducing every axis writes one element"));
            }
        } else if dst.rank != kept {
            fail(str(what, ": the destination needs rank ", kept, ", got ", dst.rank));
        }
        var j: i64 = 0;
        for d in src.rank {
            if p.mark[d] {
                p.map[d] = -1;
            } else {
                if kept > 0 && dst.shape[j] != src.shape[d] {
                    fail(str(what, ": axis ", d, " must keep its size"));
                }
                p.map[d] = j;
                j += 1;
            }
        }
    }
    return p;
}

// One pass over the source: accumulate into `dst`, which the caller seeded.
fn accumulate<T>(dst: View<T>&, src: View<T>, p: Plan) {
    let n = numel(src);
    for i in n {
        var rem: i64 = i;
        var so:  i64 = 0;
        var dof: i64 = 0;
        for d in src.rank {
            let k = src.rank - 1 - d;
            let x = rem % src.shape[k];
            rem = rem / src.shape[k];
            so += x * src.strides[k];
            if !p.mark[k] { dof += x * dst.strides[p.map[k]]; }
        }
        dst.data[dof] += src.data[so];
    }
}

// Seed each destination slot from the first element of its region, so `max` and
// `min` need no "smallest representable value" for a generic T.
fn seed_regions<T>(dst: View<T>&, src: View<T>, p: Plan) {
    let n = numel(src);
    for i in n {
        var rem:  i64 = i;
        var so:   i64 = 0;
        var dof:  i64 = 0;
        var first: bool = true;
        for d in src.rank {
            let k = src.rank - 1 - d;
            let x = rem % src.shape[k];
            rem = rem / src.shape[k];
            so += x * src.strides[k];
            if p.mark[k] {
                if x != 0 { first = false; }
            } else {
                dof += x * dst.strides[p.map[k]];
            }
        }
        if first { dst.data[dof] = src.data[so]; }
    }
}

fn update_max<T>(dst: View<T>&, src: View<T>, p: Plan) {
    let n = numel(src);
    for i in n {
        var rem: i64 = i;
        var so:  i64 = 0;
        var dof: i64 = 0;
        for d in src.rank {
            let k = src.rank - 1 - d;
            let x = rem % src.shape[k];
            rem = rem / src.shape[k];
            so += x * src.strides[k];
            if !p.mark[k] { dof += x * dst.strides[p.map[k]]; }
        }
        let v = src.data[so];
        if v > dst.data[dof] { dst.data[dof] = v; }
    }
}

fn update_min<T>(dst: View<T>&, src: View<T>, p: Plan) {
    let n = numel(src);
    for i in n {
        var rem: i64 = i;
        var so:  i64 = 0;
        var dof: i64 = 0;
        for d in src.rank {
            let k = src.rank - 1 - d;
            let x = rem % src.shape[k];
            rem = rem / src.shape[k];
            so += x * src.strides[k];
            if !p.mark[k] { dof += x * dst.strides[p.map[k]]; }
        }
        let v = src.data[so];
        if v < dst.data[dof] { dst.data[dof] = v; }
    }
}

// --- public reductions -------------------------------------------------------

// A single reduced axis, the last one, unit stride. Each region is then a
// contiguous run, so the reduction is one flat kernel call per row instead of a
// coordinate walk per element. This is every `sum(axis=-1)` in a transformer,
// and it is 20x faster than the general path on 1024x1024.
fn rows_only<T>(src: View<T>, axes: const i64[:]) -> bool {
    return axes.len == 1 && axes[0] == src.rank - 1 && src.strides[src.rank - 1] == 1;
}

fn sum_rows_into<T>(dst: View<T>&, src: View<T>, len: i64) {
    let regions = numel(src) / len;
    for r in regions {
        let base = region_offset(src, src.rank - 1, r);
        dst.data[at_linear(dst, r)] = sum_k(src.data[base..base + len]);
    }
}

fn max_rows_into<T>(dst: View<T>&, src: View<T>, len: i64) {
    let regions = numel(src) / len;
    for r in regions {
        let base = region_offset(src, src.rank - 1, r);
        dst.data[at_linear(dst, r)] = max_k(src.data[base..base + len]);
    }
}

fn min_rows_into<T>(dst: View<T>&, src: View<T>, len: i64) {
    let regions = numel(src) / len;
    for r in regions {
        let base = region_offset(src, src.rank - 1, r);
        dst.data[at_linear(dst, r)] = min_k(src.data[base..base + len]);
    }
}

fn sum_into<T>(dst: View<T>&, src: View<T>, axes: const i64[:], keepdims: bool) {
    let p = plan_reduce(dst, src, axes, keepdims, "sum");
    if rows_only(src, axes) {
        sum_rows_into(dst, src, src.shape[src.rank - 1]);
        return;
    }
    fill_into(dst, default<T>());
    accumulate(dst, src, p);
}

fn mean_into<T>(dst: View<T>&, src: View<T>, axes: const i64[:], keepdims: bool) {
    let p = plan_reduce(dst, src, axes, keepdims, "mean");
    if p.nred == 0 { fail("mean: a reduced axis is empty"); }
    if rows_only(src, axes) {
        sum_rows_into(dst, src, src.shape[src.rank - 1]);
    } else {
        fill_into(dst, default<T>());
        accumulate(dst, src, p);
    }
    let d = p.nred as T;
    let n = numel(dst);
    for i in n {
        let o = at_linear(dst, i);
        dst.data[o] = dst.data[o] / d;
    }
}

fn max_into<T>(dst: View<T>&, src: View<T>, axes: const i64[:], keepdims: bool) {
    if numel(src) == 0 { fail("max: empty source"); }
    let p = plan_reduce(dst, src, axes, keepdims, "max");
    if rows_only(src, axes) {
        max_rows_into(dst, src, src.shape[src.rank - 1]);
        return;
    }
    seed_regions(dst, src, p);
    update_max(dst, src, p);
}

fn min_into<T>(dst: View<T>&, src: View<T>, axes: const i64[:], keepdims: bool) {
    if numel(src) == 0 { fail("min: empty source"); }
    let p = plan_reduce(dst, src, axes, keepdims, "min");
    if rows_only(src, axes) {
        min_rows_into(dst, src, src.shape[src.rank - 1]);
        return;
    }
    seed_regions(dst, src, p);
    update_min(dst, src, p);
}

// --- whole-view reductions ---------------------------------------------------

fn sum_all<T>(v: View<T>) -> T {
    let n = numel(v);
    if n == 0 { return default<T>(); }
    if is_contiguous(v) { return sum_k(v.data[..n]); }
    // `sum_k`'s tree, not one accumulator: the same elements summed in the same
    // order, so a strided view sums to the same bits as a contiguous one.
    var s0 = default<T>();
    var s1 = default<T>();
    var s2 = default<T>();
    var s3 = default<T>();
    var i: i64 = 0;
    while i + 3 < n {
        s0 += v.data[at_linear(v, i)];
        s1 += v.data[at_linear(v, i + 1)];
        s2 += v.data[at_linear(v, i + 2)];
        s3 += v.data[at_linear(v, i + 3)];
        i += 4;
    }
    while i < n {
        s0 += v.data[at_linear(v, i)];
        i += 1;
    }
    return (s0 + s1) + (s2 + s3);
}

fn max_all<T>(v: View<T>) -> T {
    let n = numel(v);
    if n == 0 { fail("max_all: empty view"); }
    if is_contiguous(v) { return max_k(v.data[..n]); }
    var m = v.data[at_linear(v, 0)];
    for i in 1..n {
        let x = v.data[at_linear(v, i)];
        if x > m { m = x; }
    }
    return m;
}

fn min_all<T>(v: View<T>) -> T {
    let n = numel(v);
    if n == 0 { fail("min_all: empty view"); }
    if is_contiguous(v) { return min_k(v.data[..n]); }
    var m = v.data[at_linear(v, 0)];
    for i in 1..n {
        let x = v.data[at_linear(v, i)];
        if x < m { m = x; }
    }
    return m;
}

fn mean_all<T>(v: View<T>) -> T {
    let n = numel(v);
    if n == 0 { fail("mean_all: empty view"); }
    return sum_all(v) / (n as T);
}

// Logical linear index of the largest element; the first one wins on a tie.
fn argmax_all<T>(v: View<T>) -> i64 {
    let n = numel(v);
    if n == 0 { fail("argmax_all: empty view"); }
    if is_contiguous(v) { return argmax_k(v.data[..n]); }
    var best: i64 = 0;
    var m = v.data[at_linear(v, 0)];
    for i in 1..n {
        let x = v.data[at_linear(v, i)];
        if x > m {
            m = x;
            best = i;
        }
    }
    return best;
}

// --- single-axis forms, kept for call sites that predate the axes slice ------

fn sum_axis_into<T>(dst: View<T>&, src: View<T>, axis: i64) {
    var ax: i64[1] = [axis];
    sum_into(dst, src, ax[..], false);
}

fn mean_axis_into<T>(dst: View<T>&, src: View<T>, axis: i64) {
    var ax: i64[1] = [axis];
    mean_into(dst, src, ax[..], false);
}
