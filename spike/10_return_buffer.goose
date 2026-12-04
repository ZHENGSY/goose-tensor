// Does a generic owning Buffer survive being returned across a package edge?
// A package's extra modules need `import name.other;` in the root.
import std;
import base from "./pkgdep/base";
import base.extra;

fn main() {
    var b = base::make_buf(4);
    print("len ", base::numel(b), "\n");
}
