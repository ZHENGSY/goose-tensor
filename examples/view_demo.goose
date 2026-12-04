// examples/view_demo.goose -- a projection, a softmax and a column sum, with no
// copies of the weight and no allocation behind the caller's back.
//
//   goose run examples/view_demo.goose
//
// w is (out, in) as a checkpoint stores it; matmul_transb reads it through a
// transposed view. The outputs live in `Buffer<T>`s, which the library sizes.

import std;
import tensor from "../tensor";

fn main() {
    var x: f32[6] = [0.1, 0.2, 0.3, 0.4, 0.5, 0.6];      // (2, 3)
    var w: f32[6] = [0.7, 0.8, 0.9, 1.0, 1.1, 1.2];      // (2, 3) = (out, in)

    // Projection: (2,3) @ (2,3)^T -> (2,2).
    var y = tensor::buffer<f32>();
    tensor::zeros(y, [2, 2]);
    var yv = tensor::view(y);
    tensor::matmul_transb_into(yv,
        tensor::contiguous(x[..], [2, 3]),
        tensor::contiguous(w[..], [2, 3]));
    print("projection     ", y.data[0], " ", y.data[1], "  ",
          y.data[2], " ", y.data[3]);

    // Softmax over each row: a per-region scan, no temporary buffer.
    var p = tensor::buffer<f32>();
    tensor::zeros(p, [2, 2]);
    var pv = tensor::view(p);
    tensor::softmax_into(pv, yv);
    print("softmax        ", p.data[0], " ", p.data[1], "  ",
          p.data[2], " ", p.data[3]);
    print("row sums       ", p.data[0] + p.data[1], " ",
          p.data[2] + p.data[3]);

    // Column sums: reduce over axis 0 without retaining it.
    var ax: i64[1] = [0];
    var colsum = tensor::buffer<f32>();
    tensor::zeros(colsum, [2]);
    var csv = tensor::view(colsum);
    tensor::sum_into(csv, pv, ax[..], false);
    print("column sums    ", colsum.data[0], " ", colsum.data[1]);

    // A transposed read of the projection is a stride swap, not a copy.
    let yt = tensor::transpose(yv);
    var t_idx: i64[2] = [1, 0];
    print("transposed[1,0] ", tensor::get(yt, t_idx), "  (== projection[0,1])");
}
