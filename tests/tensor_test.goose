// tests/tensor_test.goose -- unit checks for the view-based tensor package.
//
//   goose run tests/tensor_test.goose
//
// Every check prints ok or FAIL; the process exits non-zero if any failed.
// The f32, f64 and i32 cases exist on purpose: Goose checks a generic body per
// instantiation, so each element type must be exercised.

import std;
import tensor from "../tensor";

var passed: i64 = 0;
var failed: i64 = 0;

fn check(name: u8[:], ok: bool) {
    if ok {
        passed += 1;
        print("ok   ", name);
    } else {
        failed += 1;
        print("FAIL ", name);
    }
}

fn main() {
    // --- construction, indexing, contiguity ---------------------------------
    var a: f32[6] = [1.0, 2.0, 3.0, 4.0, 5.0, 6.0];
    var av = tensor::contiguous(a[..], [2, 3]);
    check("numel", tensor::numel(av) == 6);
    check("rank", av.rank == 2);
    check("shape", av.shape[0] == 2 && av.shape[1] == 3);
    check("strides", av.strides[0] == 3 && av.strides[1] == 1);
    check("is_contiguous", tensor::is_contiguous(av));

    var idx: i64[2] = [1, 2];
    check("get", tensor::get(av, idx) == 6.0);
    tensor::set(av, idx, 9.0);
    check("set", tensor::get(av, idx) == 9.0);
    tensor::set(av, idx, 6.0);

    let flat = tensor::reshape(av, [3, 2]);
    var flat_idx: i64[2] = [1, 0];
    check("reshape", tensor::get(flat, flat_idx) == 3.0 && flat.shape[1] == 2);

    // --- elementwise, contiguous fast path ----------------------------------
    var xs: f32[6] = [1.0, 2.0, 3.0, 4.0, 5.0, 6.0];
    var ys: f32[6] = [10.0, 20.0, 30.0, 40.0, 50.0, 60.0];
    var ds: f32[6] = [0.0, 0.0, 0.0, 0.0, 0.0, 0.0];
    var dv = tensor::contiguous(ds[..], [2, 3]);
    tensor::add_into(dv,
        tensor::contiguous(xs[..], [2, 3]),
        tensor::contiguous(ys[..], [2, 3]));
    check("add", ds[0] == 11.0 && ds[5] == 66.0);

    tensor::sub_into(dv,
        tensor::contiguous(ys[..], [2, 3]),
        tensor::contiguous(xs[..], [2, 3]));
    check("sub", ds[0] == 9.0 && ds[5] == 54.0);

    tensor::mul_into(dv,
        tensor::contiguous(xs[..], [2, 3]),
        tensor::contiguous(ys[..], [2, 3]));
    check("mul", ds[0] == 10.0 && ds[5] == 360.0);

    tensor::fill_into(dv, 0.0);
    check("fill", ds[0] == 0.0 && ds[5] == 0.0);

    // --- broadcast as a view, then elementwise ------------------------------
    var row: f32[3] = [10.0, 20.0, 30.0];
    var rv = tensor::contiguous(row[..], [3]);
    var rb = tensor::broadcast_to(rv, [2, 3]);
    check("broadcast stride is 0", rb.strides[0] == 0 && rb.strides[1] == 1);
    check("broadcast is not contiguous", !tensor::is_contiguous(rb));
    tensor::add_into(dv, tensor::contiguous(xs[..], [2, 3]), rb);
    check("add broadcast", ds[0] == 11.0 && ds[3] == 14.0 && ds[5] == 36.0);

    // --- transpose is a view; matmul reads through strides -------------------
    var m: f32[6] = [1.0, 2.0, 3.0, 4.0, 5.0, 6.0];        // (2,3)
    var n: f32[6] = [7.0, 8.0, 9.0, 10.0, 11.0, 12.0];     // (3,2)
    var out: f32[4] = [0.0, 0.0, 0.0, 0.0];
    var ov = tensor::contiguous(out[..], [2, 2]);
    tensor::matmul_into(ov,
        tensor::contiguous(m[..], [2, 3]),
        tensor::contiguous(n[..], [3, 2]));
    check("matmul", out[0] == 58.0 && out[3] == 154.0);

    var mt = tensor::transpose(tensor::contiguous(m[..], [2, 3]));
    check("transpose shape", mt.shape[0] == 3 && mt.shape[1] == 2);
    var t01: i64[2] = [0, 1];
    var t10: i64[2] = [1, 0];
    check("transpose values", tensor::get(mt, t01) == 4.0 && tensor::get(mt, t10) == 2.0);

    // x (1,3) @ w (2,3)^T + nothing: the GGUF (out, in) weight, used in place.
    var w: f32[6] = [7.0, 8.0, 9.0, 10.0, 11.0, 12.0];
    var xr: f32[3] = [1.0, 1.0, 1.0];
    var proj: f32[2] = [0.0, 0.0];
    var pv = tensor::contiguous(proj[..], [1, 2]);
    tensor::matmul_transb_into(pv,
        tensor::contiguous(xr[..], [1, 3]),
        tensor::contiguous(w[..], [2, 3]));
    check("matmul_transb", proj[0] == 24.0 && proj[1] == 33.0);

    // --- row subview ---------------------------------------------------------
    var r1 = tensor::rows(tensor::contiguous(m[..], [2, 3]), 1, 2);
    check("rows shape", r1.shape[0] == 1 && r1.shape[1] == 3);
    check("rows value", r1.data[0] == 4.0 && r1.data[2] == 6.0);

    // --- reductions ----------------------------------------------------------
    check("sum_all", tensor::sum_all(tensor::contiguous(m[..], [2, 3])) == 21.0);
    check("max_all", tensor::max_all(tensor::contiguous(m[..], [2, 3])) == 6.0);
    check("mean_all", tensor::mean_all(tensor::contiguous(m[..], [2, 3])) == 3.5);

    var sums: f32[2] = [0.0, 0.0];
    var sv = tensor::contiguous(sums[..], [2]);
    tensor::sum_axis_into(sv, tensor::contiguous(m[..], [2, 3]), 1);
    check("sum_axis", sums[0] == 6.0 && sums[1] == 15.0);

    tensor::mean_axis_into(sv, tensor::contiguous(m[..], [2, 3]), 1);
    check("mean_axis", sums[0] == 2.0 && sums[1] == 5.0);

    // --- generic over an integer element type -------------------------------
    var ia: i32[4] = [1, 2, 3, 4];
    var ib: i32[4] = [10, 20, 30, 40];
    var id: i32[4] = [0, 0, 0, 0];
    var idv = tensor::contiguous(id[..], [2, 2]);
    tensor::add_into(idv,
        tensor::contiguous(ia[..], [2, 2]),
        tensor::contiguous(ib[..], [2, 2]));
    check("i32 add", id[0] == 11 && id[3] == 44);
    check("i32 sum", tensor::sum_all(tensor::contiguous(ia[..], [4])) == 10);

    // --- generic over f64 ----------------------------------------------------
    var da: f64[2] = [1.5, 2.5];
    var db: f64[2] = [0.5, 0.5];
    var dd: f64[2] = [0.0, 0.0];
    var ddv = tensor::contiguous(dd[..], [2]);
    tensor::add_into(ddv,
        tensor::contiguous(da[..], [2]),
        tensor::contiguous(db[..], [2]));
    check("f64 add", dd[0] == 2.0 && dd[1] == 3.0);

    print(passed, " passed, ", failed, " failed");
    if failed > 0 { exit(1); }
}
