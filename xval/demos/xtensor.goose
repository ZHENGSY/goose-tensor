// xval/demos/xtensor.goose -- three examples from the xtensor README, ported.
//
// xtensor's README demonstrates three things that matter for a library like this
// one, and each maps onto a different mechanism here:
//
//   xt::xarray res = xt::view(arr1, 1) + arr2;   // a row view plus a broadcast
//   arr.reshape({3, 3});                         // metadata only
//   (4,2,1) + (2,3) -> (4,2,3)                   // the alignment rule
//
// The first is a *partial* view: `xt::view(arr1, 1)` is row 1 of a 3x3 array, two
// dimensional in xtensor's expression system but a 1-D row here (`rows`). Adding
// a 3-vector to it broadcasts along that row.
//
// The third is the rule that trips people up: broadcasting aligns on the *tail*
// of the shape, so (4,2,1) and (2,3) both reach out to (4,2,3), and a (2,)
// against a (2,3) does not broadcast to (2,2,3). This is the same rule NumPy
// documents in NEP 13, and the demo's expected values are xtensor's.
//
//   goose run xval/demos/xtensor.goose

import std;
import tensor from "../../tensor";

fn emit(key: u8[:], i: i64, v: f32) {
    print(key, "_", i, " ", v);
}

fn emit2(key: u8[:], i: i64, j: i64, v: f32) {
    print(key, "_", i, "_", j, " ", v);
}

fn emit3(key: u8[:], i: i64, j: i64, k: i64, v: f32) {
    print(key, "_", i, "_", j, "_", k, " ", v);
}

fn main() {
    // --- xt::view(arr1, 1) + arr2 ---------------------------------------------
    //
    //   xt::xarray arr1 {{1.0, 2.0, 3.0}, {2.0, 5.0, 7.0}, {2.0, 5.0, 7.0}};
    //   xt::xarray arr2 {5.0, 6.0, 7.0};
    //   xt::xarray res = xt::view(arr1, 1) + arr2;    // {7, 11, 14}
    var arr1: f32[9] = [1.0, 2.0, 3.0,
                        2.0, 5.0, 7.0,
                        2.0, 5.0, 7.0];
    var arr2: f32[3] = [5.0, 6.0, 7.0];
    var a1 = tensor::contiguous(arr1[..], [3, 3]);
    var a2 = tensor::contiguous(arr2[..], [3]);

    // xt::view(arr1, 1): row 1, still a view of arr1.
    var row1 = tensor::rows(a1, 1, 2);                 // (1, 3)
    // broadcast along the row: (1,3) + (3,) is a (1,3) result
    var res = tensor::buffer<f32>();
    tensor::zeros(res, [1, 3]);
    var rv = tensor::view(res);
    var add = tensor::buffer<f32>();
    tensor::zeros(add, [1, 3]);
    var addv = tensor::view(add);
    tensor::add_into(addv, row1, tensor::broadcast_to(a2, [1, 3]));
    for j in 3 { emit("xt_view_add", j, add.data[j]); }

    // --- arr.reshape({3, 3}) ---------------------------------------------------
    //
    //   xt::xarray arr {1, 2, 3, 4, 5, 6, 7, 8, 9};
    //   arr.reshape({3, 3});
    var nine: f32[9] = [1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0, 9.0];
    var flat = tensor::contiguous(nine[..], [9]);
    var shaped = tensor::reshape(flat, [3, 3]);
    for i in 3 {
        for j in 3 { emit2("xt_reshape", i, j,
                           shaped.data[i * shaped.strides[0] + j * shaped.strides[1]]); }
    }

    // --- (4,2,1) + (2,3) -> (4,2,3) --------------------------------------------
    //
    // The README's shape diagram. The values are 1..8 and 1..6 so that a
    // mis-aligned broadcast shows up as a wrong number rather than a shape error.
    var lhs: f32[8] = [1.0, 2.0,
                       3.0, 4.0,
                       5.0, 6.0,
                       7.0, 8.0];
    var rhs: f32[6] = [1.0, 2.0, 3.0,
                       4.0, 5.0, 6.0];
    var l0 = tensor::contiguous(lhs[..], [4, 2, 1]);
    // (2,3) -> (1,2,3) -> (4,2,3): the leading axis is the one that broadcasts.
    var r0 = tensor::unsqueeze(tensor::contiguous(rhs[..], [2, 3]), 0);
    var d3: i64[3] = [4, 2, 3];
    var lb = tensor::broadcast_to(l0, d3[..]);
    var rb = tensor::broadcast_to(r0, d3[..]);
    var sum = tensor::buffer<f32>();
    tensor::zeros(sum, [4, 2, 3]);
    var sv = tensor::view(sum);
    tensor::add_into(sv, lb, rb);
    for i in 4 {
        for j in 2 {
            for k in 3 { emit3("xt_bcast", i, j, k, sum.data[(i * 2 + j) * 3 + k]); }
        }
    }

    // The rule that does *not* hold: (2,) against (2,3). The library refuses at
    // the view layer (`can_broadcast_to`) rather than producing a silently wrong
    // result, so the demo prints the predicate instead of relying on a crash.
    var two: f32[2] = [1.0, 2.0];
    var t2 = tensor::contiguous(two[..], [2]);
    var want: i64[2] = [2, 3];
    // 1 means "rejected", so the key and the value say the same thing.
    print("xt_bcast_rejects_2_to_23 ", if tensor::can_broadcast_to(t2, want[..]) { 0.0 } else { 1.0 });
    // The shape that does work: (2,) -> (4,2) aligns on the tail.
    var want2: i64[2] = [4, 2];
    print("xt_bcast_accepts_2_to_42 ", if tensor::can_broadcast_to(t2, want2[..]) { 1.0 } else { 0.0 });
}
