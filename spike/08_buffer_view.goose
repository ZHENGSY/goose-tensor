// spike/08 -- two facts needed before adding a Buffer<T> owner:
//   1. a view over a growable field of a struct parameter can be returned to
//      the caller (so `view(buf)` is expressible);
//   2. `str()` renders integers, for error messages that carry the shapes.

import std;

struct Buf<T> {
    shape: i64[4],
    rank:  i64,
    data:  T[>..],
}

fn shape_of<T>(b: Buf<T>&) -> View<T> {
    return View<T> {
        data: b.data[..],
        shape: b.shape,
        strides: [b.shape[1] * b.shape[2] * b.shape[3], b.shape[2] * b.shape[3], b.shape[3], 1],
        rank: b.rank,
    };
}

struct View<T> {
    data:    T[:],
    shape:   i64[4],
    strides: i64[4],
    rank:    i64,
}

fn main() {
    var b: Buf<f32> = Buf<f32> { shape: [2, 3, 0, 0], rank: 2, data: [] };
    b.data.resize(6, 0.0);
    var v = shape_of(b);
    v.data[4] = 42.0;
    print("view len=", v.data.len, " rank=", v.rank, " strides=", v.strides[0], ",", v.strides[1]);
    print("write through to buffer: ", b.data[4]);
    print(str("msg ", 6, " vs ", 2));
}
