// tests/vec_test.goose -- the overload dispatch, and that both tails work.
//
// The point is not arithmetic (the C test does bit-for-bit comparison): it is
// that a call from generic code with `T = f32` binds `add_run(dst: f32[:], ...)`
// in vecops.goose and reaches the C kernel, while `T = i32` binds the generic
// fallback in kernels.goose. If that ever broke, the package would still
// compile and the numbers would still be right -- just slower -- so the checks
// here are the ones that would notice.
//
// Run it both ways:
//   goose run tests/vec_test.goose      TinyCC: C kernels take the scalar path
//   goose build tests/vec_test.goose    clang: NEON or SSE2/AVX2

import std;
import tensor from "../tensor";

fn main() {
    // --- f32: elementwise, reduction, product --------------------------------
    var a: f32[8] = [1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0];
    var b: f32[8] = [1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0];
    var c: f32[8];

    var va = tensor::view_of(a[..], [2, 4], [4, 1]);
    var vb = tensor::view_of(b[..], [2, 4], [4, 1]);
    var vc = tensor::view_of(c[..], [2, 4], [4, 1]);

    tensor::add_into(vc, va, vb);
    for i in 8 { assert(c[i] == a[i] + 1.0); }

    tensor::mul_scalar_into(vc, va, 2.0);
    for i in 8 { assert(c[i] == a[i] * 2.0); }

    // sum over the last axis: [1+2+3+4, 5+6+7+8] = [10, 26]
    var rows: f32[2];
    var vr = tensor::view_of(rows[..], [2], [1]);
    tensor::sum_axis_into(vr, va, 1);
    assert(rows[0] == 10.0);
    assert(rows[1] == 26.0);

    // max, min, dot
    assert(tensor::max_all(va) == 8.0);
    assert(tensor::min_all(va) == 1.0);
    assert(tensor::dot(va, vb) == 36.0);

    // a (2,2) @ b^T with b in the (n, k) layout: [[5, 11], [11, 25]]
    var ma: f32[4] = [1.0, 2.0, 3.0, 4.0];
    var mb: f32[4] = [1.0, 2.0, 3.0, 4.0];
    var md: f32[4];
    var vma = tensor::view_of(ma[..], [2, 2], [2, 1]);
    var vmb = tensor::view_of(mb[..], [2, 2], [2, 1]);
    var vmd = tensor::view_of(md[..], [2, 2], [2, 1]);
    tensor::matmul_transb_into(vmd, vma, vmb);
    assert(md[0] == 5.0);
    assert(md[1] == 11.0);
    assert(md[2] == 11.0);
    assert(md[3] == 25.0);

    // --- f64: the second concrete overload -----------------------------------
    var da: f64[4] = [0.5, 1.5, 2.5, 3.5];
    var db: f64[4] = [2.0, 2.0, 2.0, 2.0];
    var dc: f64[4];
    var vda = tensor::view_of(da[..], [4], [1]);
    var vdb = tensor::view_of(db[..], [4], [1]);
    var vdc = tensor::view_of(dc[..], [4], [1]);
    tensor::div_into(vdc, vda, vdb);
    for i in 4 { assert(dc[i] == da[i] / 2.0); }
    assert(tensor::sum_all(vda) == 8.0);
    assert(tensor::dot(vda, vdb) == 16.0);

    // --- i32: the generic fallback, which must still be reachable -------------
    var ia: i32[4] = [1, 2, 3, 4];
    var ib: i32[4] = [10, 20, 30, 40];
    var ic: i32[4];
    var via = tensor::view_of(ia[..], [4], [1]);
    var vib = tensor::view_of(ib[..], [4], [1]);
    var vic = tensor::view_of(ic[..], [4], [1]);
    tensor::add_into(vic, via, vib);
    for i in 4 { assert(ic[i] == ia[i] + ib[i]); }
    assert(tensor::dot(via, vib) == 300);

    print("vec_test: ok");
}
