// Spike 2 (expected to FAIL): a type parameter used as an array length.
// The reference says `fn f<N>(a: i64[N])` is an error, because a type
// parameter is always a type, never a size. This file records the exact error.
fn f<N>(a: i64[N]) -> i64 {
    return a[0];
}

fn main() {
    var a: i64[3] = [1, 2, 3];
    print(f(a));
}
