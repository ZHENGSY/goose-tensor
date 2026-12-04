// tensor/tensor.goose -- package entry point. `import tensor from "..."` loads
// this file, which pulls in every module. All modules share `namespace tensor`.
//
// The API works on borrowed `View<T>` values over caller-owned buffers, or on a
// `Buffer<T>` when the caller wants the library to size the storage:
//
//   var buf = tensor::buffer<f32>();
//   tensor::zeros(buf, [2, 3]);
//   var a = tensor::view(buf);
//   tensor::fill_into(a, 0.0);
//
// Nothing in the package allocates behind the caller's back: a Buffer grows only
// inside an explicit `zeros`/`filled`/`reserve` call.

namespace tensor;

import std;
import core;
import kernels;
import vecops;
import views;
import ops;
import reduce;
import matmul;
import linalg;
import half;
import buffer;
