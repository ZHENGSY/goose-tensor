// Spike 1: a generic struct with a fixed compile-time length.
// Question: can `struct Mat<T> { data: T[4] }` be declared and instantiated?
import std;

struct Mat<T> {
    data: T[4],
    rows: i64,
}

fn main() {
    var m = Mat<f32> { data: [1.0, 2.0, 3.0, 4.0], rows: 2 };
    print("rows=", m.rows, " first=", m.data[0]);
}
