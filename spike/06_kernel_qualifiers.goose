// spike/06 -- can a hot kernel be `checkfree simd fn`, generic over T, over
// flat slices? This decides whether kernels.goose can exist as a zero-check,
// vectorized layer under the checked view API.

import std;

// Generic + checkfree + simd, with an assert outside the loop.
checkfree simd fn axpy<T>(dst: T[:], x: T[:], a: T) {
    assert(dst.len == x.len);
    for i in x.len { dst[i] += x[i] * a; }
}

// Two-slice reduction, the shape a dot product kernel takes.
checkfree simd fn dot<T>(a: T[:], b: T[:]) -> T {
    assert(a.len == b.len);
    var s = default<T>();
    for i in a.len { s += a[i] * b[i]; }
    return s;
}

fn main() {
    var d: f32[4] = [1.0, 2.0, 3.0, 4.0];
    var x: f32[4] = [10.0, 20.0, 30.0, 40.0];
    axpy(d[..], x[..], 0.5);
    print(d[0], " ", d[3], " | ", dot(d[..], x[..]));

    var di: i32[3] = [1, 2, 3];
    var xi: i32[3] = [4, 5, 6];
    axpy(di[..], xi[..], 2);
    print(di[0], " ", di[2], " | ", dot(di[..], xi[..]));

    var dd: f64[2] = [1.5, 2.5];
    var xd: f64[2] = [2.0, 4.0];
    axpy(dd[..], xd[..], 2.0);
    print(dd[0], " ", dot(dd[..], xd[..]));
}
