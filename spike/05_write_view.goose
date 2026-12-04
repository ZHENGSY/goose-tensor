// Spike 5: a writable view writes through to the caller's storage.
import std;

struct WView {
    data: f32[:],
    n: i64,
}

fn fill(v: WView&, value: f32) {
    for i in v.n { v.data[i] = value; }
}

fn main() {
    var s: f32[3] = [1.0, 2.0, 3.0];
    var w = WView { data: s[..], n: 3 };
    fill(w, 7.0);
    print(s[0], " ", s[1], " ", s[2]);
}
