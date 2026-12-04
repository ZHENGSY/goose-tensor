// Spike 4: several read-only views over one buffer, one of them broadcast
// (strides[0] = 0). This is the core of a view layer: logical index -> offset.
import std;

struct View {
    data: f32[:],
    shape: i64[2],
    strides: i64[2],
}

fn at(v: View, i: i64, j: i64) -> f32 {
    return v.data[i * v.strides[0] + j * v.strides[1]];
}

fn main() {
    let s: f32[6] = [1.0, 2.0, 3.0, 4.0, 5.0, 6.0];
    let m = View { data: s[..], shape: [2, 3], strides: [3, 1] };
    // A row broadcast over two rows: the same 3 values, read twice.
    let b = View { data: s[..3], shape: [2, 3], strides: [0, 1] };
    print("m[1][2]=", at(m, 1, 2), " b[0][1]=", at(b, 0, 1),
        " b[1][1]=", at(b, 1, 1));
}
