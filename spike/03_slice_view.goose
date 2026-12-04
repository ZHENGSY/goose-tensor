// Spike 3: a slice as a struct field, returned as a view and read through.
// Question: can a view struct borrow a slice, escape the function that built
// it, and be passed to another function without copying?
import std;

struct View {
    data: f32[:],
    rows: i64,
    cols: i64,
}

fn view_of(x: f32[:], rows: i64, cols: i64) -> View {
    return View { data: x, rows: rows, cols: cols };
}

fn total(v: View) -> f32 {
    var s: f32 = 0.0;
    for i in v.data.len { s += v.data[i]; }
    return s;
}

fn main() {
    var buf: f32[>..] = [];
    buf.push(1.0);
    buf.push(2.0);
    buf.push(3.0);
    let v = view_of(buf[..], 1, 3);
    print("rows=", v.rows, " total=", total(v));
}
