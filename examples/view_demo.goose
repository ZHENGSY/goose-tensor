// examples/view_demo.goose -- a projection and a broadcast, no copies.
//
//   goose run examples/view_demo.goose
//
// w is (out, in) as a checkpoint stores it; matmul_transb reads it through a
// transposed view, so the weight is never copied.

import std;
import tensor from "../tensor";

fn main() {
    var x: f32[3] = [1.0, 2.0, 3.0];
    var w: f32[6] = [7.0, 8.0, 9.0, 10.0, 11.0, 12.0];   // (2, 3) = (out, in)
    var y: f32[2] = [0.0, 0.0];

    var xv = tensor::contiguous(x[..], [1, 3]);
    var wv = tensor::contiguous(w[..], [2, 3]);
    var yv = tensor::contiguous(y[..], [1, 2]);

    tensor::matmul_transb_into(yv, xv, wv);
    print("y     = ", y[0], " ", y[1]);

    // A bias is a rank-1 view broadcast over the rows; adding is then elementwise.
    var bias: f32[2] = [0.5, -0.5];
    var bv = tensor::contiguous(bias[..], [2]);
    var bb = tensor::broadcast_to(bv, [1, 2]);

    var z: f32[2] = [0.0, 0.0];
    var zv = tensor::contiguous(z[..], [1, 2]);
    tensor::add_into(zv, yv, bb);
    print("y + b = ", z[0], " ", z[1]);
}
