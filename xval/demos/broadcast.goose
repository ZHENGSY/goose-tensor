// xval/demos/broadcast.goose -- NEP 13 broadcasting, ported from the NumPy
// "Broadcasting" user guide.
//
// The guide's first example combines a (3, 1) column with a (1, 4) row into a
// (3, 4) result; its second normalises a matrix by the mean of each column,
// which is the shapes-kept form of a reduction. NumPy never materialises the
// stretched operand -- `np.broadcast_to` returns a view with a 0 stride -- and
// neither does this library, so the port needs no temporary buffer.
//
//   goose run xval/demos/broadcast.goose
//
// Every line is `<key> <value>`, which ref/demos.py parses and compares against
// the same computation in NumPy.

import std;
import tensor from "../../tensor";

fn emit(key: u8[:], i: i64, j: i64, v: f32) {
    print(key, "_", i, "_", j, " ", v);
}

fn emit1(key: u8[:], i: i64, v: f32) {
    print(key, "_", i, " ", v);
}

fn main() {
    // (3, 1) + (1, 4) -> (3, 4): the column and the row from the guide.
    var col: f32[3] = [1.0, 2.0, 3.0];
    var row: f32[4] = [10.0, 20.0, 30.0, 40.0];
    var cv = tensor::contiguous(col[..], [3, 1]);
    var rv = tensor::contiguous(row[..], [1, 4]);

    var sum = tensor::buffer<f32>();
    tensor::zeros(sum, [3, 4]);
    var sv = tensor::view(sum);
    var cc = tensor::broadcast_to(cv, [3, 4]);      // strides 1, 0
    var rr = tensor::broadcast_to(rv, [3, 4]);      // strides 0, 1
    tensor::add_into(sv, cc, rr);
    for i in 3 { for j in 4 { emit("sum", i, j, sum.data[i * 4 + j]); } }

    // The outer product is the same broadcast with mul, and the guide's point
    // is that both operands keep their storage.
    var outer = tensor::buffer<f32>();
    tensor::zeros(outer, [3, 4]);
    var ov = tensor::view(outer);
    tensor::mul_into(ov, cc, rr);
    for i in 3 { for j in 4 { emit("outer", i, j, outer.data[i * 4 + j]); } }

    // Column means of a (3, 4), kept as (1, 4) so the subtraction broadcasts.
    var x: f32[12] = [1.0, 2.0, 3.0, 4.0,
                      5.0, 6.0, 7.0, 8.0,
                      9.0, 10.0, 11.0, 12.0];
    var xv = tensor::contiguous(x[..], [3, 4]);
    var ax: i64[1] = [0];
    var mu = tensor::buffer<f32>();
    tensor::zeros(mu, [1, 4]);
    var muv = tensor::view(mu);
    tensor::mean_into(muv, xv, ax, true);
    for j in 4 { emit1("colmean", j, mu.data[j]); }

    // x - mean(x, axis=0): the reduction keeps the axis, so no reshape is
    // needed between the two steps.
    var centred = tensor::buffer<f32>();
    tensor::zeros(centred, [3, 4]);
    var cvv = tensor::view(centred);
    tensor::sub_into(cvv, xv, tensor::broadcast_to(muv, [3, 4]));
    for i in 3 { for j in 4 { emit("centred", i, j, centred.data[i * 4 + j]); } }

    // The sum over both axes: reducing every axis writes one element, shaped [1].
    var both: i64[2] = [0, 1];
    var total = tensor::buffer<f32>();
    tensor::zeros(total, [1]);
    var tv = tensor::view(total);
    tensor::sum_into(tv, xv, both, false);
    print("total_0 ", total.data[0]);
}
