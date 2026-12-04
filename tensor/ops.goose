// tensor/ops.goose -- elementwise operators over views.
//
// Operators require exactly equal shapes and never broadcast implicitly:
// broadcast is a view transform (`broadcast_to`), kept separate from the loop
// so the contiguous case stays a tight linear pass. Destination-passing only;
// the library has no storage to return a new tensor from.

namespace tensor;

import std;
import core;
import views;

fn same_shape<T>(a: View<T>, b: View<T>) -> bool {
    if a.rank != b.rank { return false; }
    for i in a.rank {
        if a.shape[i] != b.shape[i] { return false; }
    }
    return true;
}

fn three_same<T>(dst: View<T>, a: View<T>, b: View<T>) -> bool {
    return same_shape(dst, a) && same_shape(a, b);
}

fn add_into<T>(dst: View<T>&, a: View<T>, b: View<T>) {
    if !three_same(dst, a, b) { fail("add: shapes must match exactly; broadcast first"); }
    let n = numel(dst);
    if is_contiguous(dst) && is_contiguous(a) && is_contiguous(b) {
        for i in n { dst.data[i] = a.data[i] + b.data[i]; }
    } else {
        for i in n {
            dst.data[at_linear(dst, i)] = a.data[at_linear(a, i)] + b.data[at_linear(b, i)];
        }
    }
}

fn sub_into<T>(dst: View<T>&, a: View<T>, b: View<T>) {
    if !three_same(dst, a, b) { fail("sub: shapes must match exactly; broadcast first"); }
    let n = numel(dst);
    if is_contiguous(dst) && is_contiguous(a) && is_contiguous(b) {
        for i in n { dst.data[i] = a.data[i] - b.data[i]; }
    } else {
        for i in n {
            dst.data[at_linear(dst, i)] = a.data[at_linear(a, i)] - b.data[at_linear(b, i)];
        }
    }
}

fn mul_into<T>(dst: View<T>&, a: View<T>, b: View<T>) {
    if !three_same(dst, a, b) { fail("mul: shapes must match exactly; broadcast first"); }
    let n = numel(dst);
    if is_contiguous(dst) && is_contiguous(a) && is_contiguous(b) {
        for i in n { dst.data[i] = a.data[i] * b.data[i]; }
    } else {
        for i in n {
            dst.data[at_linear(dst, i)] = a.data[at_linear(a, i)] * b.data[at_linear(b, i)];
        }
    }
}

fn div_into<T>(dst: View<T>&, a: View<T>, b: View<T>) {
    if !three_same(dst, a, b) { fail("div: shapes must match exactly; broadcast first"); }
    let n = numel(dst);
    if is_contiguous(dst) && is_contiguous(a) && is_contiguous(b) {
        for i in n { dst.data[i] = a.data[i] / b.data[i]; }
    } else {
        for i in n {
            dst.data[at_linear(dst, i)] = a.data[at_linear(a, i)] / b.data[at_linear(b, i)];
        }
    }
}

fn fill_into<T>(dst: View<T>&, value: T) {
    let n = numel(dst);
    if is_contiguous(dst) {
        for i in n { dst.data[i] = value; }
    } else {
        for i in n { dst.data[at_linear(dst, i)] = value; }
    }
}

fn copy_into<T>(dst: View<T>&, src: View<T>) {
    if !same_shape(dst, src) { fail("copy: shapes must match"); }
    let n = numel(dst);
    if is_contiguous(dst) && is_contiguous(src) {
        for i in n { dst.data[i] = src.data[i]; }
    } else {
        for i in n { dst.data[at_linear(dst, i)] = src.data[at_linear(src, i)]; }
    }
}
