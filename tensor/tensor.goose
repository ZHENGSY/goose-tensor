// tensor/tensor.goose -- package entry point. `import tensor from "..."` loads
// this file, which pulls in every module. All modules share `namespace tensor`.
//
// The API works on borrowed `View<T>` values over caller-owned buffers:
//
//   var buf: f32[6] = [1.0, 2.0, 3.0, 4.0, 5.0, 6.0];
//   var a = tensor::contiguous(buf[..], [2, 3]);
//   tensor::fill_into(a, 0.0);
//
// Nothing in the package allocates.

namespace tensor;

import std;
import core;
import views;
import ops;
import reduce;
import matmul;
