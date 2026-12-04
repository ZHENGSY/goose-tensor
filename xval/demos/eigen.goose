// xval/demos/eigen.goose -- the Eigen "Getting started" tutorial, ported.
//
// The tutorial's matrices are small and fixed: a 3x2 times a 2x3, a transpose, a
// column sum, a row maximum, and a matrix-vector product. In Eigen a transpose
// is a lazy expression and `colwise().sum()` is a partial reduction; here the
// transpose is a view with the strides swapped and the reductions are
// `*_into(dst, src, axes, keepdims)`, so the port keeps the tutorial's shape of
// the code rather than flattening it into manual loops.
//
//   goose run xval/demos/eigen.goose
//
// Eigen's `<<` fills column-major; the arrays below are written row-major and
// the comment on each line says which Eigen matrix they stand for.

import std;
import tensor from "../../tensor";

fn emit(key: u8[:], i: i64, j: i64, v: f32) {
    print(key, "_", i, "_", j, " ", v);
}

fn emit1(key: u8[:], i: i64, v: f32) {
    print(key, "_", i, " ", v);
}

fn main() {
    // MatrixXf m1(3,2); m1 << 1,2, 3,4, 5,6;
    var a: f32[6] = [1.0, 2.0,
                     3.0, 4.0,
                     5.0, 6.0];
    // MatrixXf m2(2,3); m2 << 1,2,3, 4,5,6;
    var b: f32[6] = [1.0, 2.0, 3.0,
                     4.0, 5.0, 6.0];
    var av = tensor::contiguous(a[..], [3, 2]);
    var bv = tensor::contiguous(b[..], [2, 3]);

    // MatrixXf m3 = m1 * m2;                        // 3x3
    var m3 = tensor::buffer<f32>();
    tensor::zeros(m3, [3, 3]);
    var m3v = tensor::view(m3);
    tensor::matmul_into(m3v, av, bv);
    for i in 3 { for j in 3 { emit("m3", i, j, m3.data[i * 3 + j]); } }

    // cout << m1.transpose();                       // 2x3, no copy
    var tr = tensor::transpose(av);
    for i in 2 { for j in 3 { emit("tr", i, j, tensor::get(tr, [i, j])); } }

    // VectorXf v = m3.colwise().sum();              // 1x3
    var ax0: i64[1] = [0];
    var colsum = tensor::buffer<f32>();
    tensor::zeros(colsum, [3]);
    var csv = tensor::view(colsum);
    tensor::sum_into(csv, m3v, ax0, false);
    for j in 3 { emit1("colsum", j, colsum.data[j]); }

    // VectorXf w = m3.rowwise().maxCoeff();         // 3x1
    var ax1: i64[1] = [1];
    var rowmax = tensor::buffer<f32>();
    tensor::zeros(rowmax, [3]);
    var rmv = tensor::view(rowmax);
    tensor::max_into(rmv, m3v, ax1, false);
    for i in 3 { emit1("rowmax", i, rowmax.data[i]); }

    // float s = m3.sum();
    var both: i64[2] = [0, 1];
    var total = tensor::buffer<f32>();
    tensor::zeros(total, [1]);
    var tv = tensor::view(total);
    tensor::sum_into(tv, m3v, both, false);
    print("total_0 ", total.data[0]);

    // VectorXf u = m1 * v;  with v = (1, 2) as a 2x1: a matrix-vector product is
    // a matrix product with one column.
    var v: f32[2] = [1.0, 2.0];
    var vv = tensor::contiguous(v[..], [2, 1]);
    var mv = tensor::buffer<f32>();
    tensor::zeros(mv, [3, 1]);
    var mvv = tensor::view(mv);
    tensor::matmul_into(mvv, av, vv);
    for i in 3 { emit1("mv", i, mv.data[i]); }
}
