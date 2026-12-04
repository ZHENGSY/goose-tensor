// Two edges: returning a generic owning Buffer itself across a package
// boundary, and what the compiler says when two packages want one name.
namespace base;

fn make_buf(n: i64) -> Buffer<f32> {
    var b = buffer<f32>();
    var d: i64[1] = [n];
    reserve(b, d[..]);
    return b;
}
