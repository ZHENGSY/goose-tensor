// Root file: declares both packages, which is the only place a package line is
// a declaration rather than a requirement.
import std;
import base from "./pkgdep/base";
import derived from "./pkgdep/derived";

fn main() {
    var t = derived::zeros([2, 3]);
    print("numel ", base::numel(t.buf), " rank ", t.rank, "\n");

    derived::fill(t, 2.5);
    var s = derived::slice(t);
    print("sum-ish ", s[0], " ", s[5], "\n");

    // The destination-passing form the real API relies on.
    var u = derived::empty();
    derived::fill(u, 1.0);
    print("empty numel ", base::numel(u.buf), "\n");
}
