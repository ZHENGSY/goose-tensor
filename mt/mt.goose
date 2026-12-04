// mt/mt.goose -- the multi-threaded matrix products, as a package of their own.
//
// A separate package, because a Goose program that spawns threads needs a real
// C compiler: `goose run` compiles in process with TinyCC, which cannot place
// thread-local storage, and it refuses the whole program the moment any module
// in it holds a `thread_fn` that uses a queue -- even one nothing calls. Putting
// this next to the serial kernels would take `goose run` away from every user of
// `tensor`, including its own unit tests. So the parallel forms live here, and a
// program that imports this package is a program that builds with `goose build`:
//
//   import mt from "../mt";
//   mt::matmul_transb_into(dst, a, b);      // same contract as tensor's
//
// The language shapes the design more than the algorithm does. Goose threads
// share no memory -- a worker is a separate program with its own data stacks and
// its own copy of every global -- and the only way a value crosses is a typed
// queue, which copies a *flat* value: no references, no slices. So a worker
// cannot be handed the caller's buffer. Each worker is handed a copy of the
// block it needs, computes into a local block, and sends that back; the caller
// scatters the blocks into `dst`. Per call that moves
//
//   rows split:    nt x |b| + |a| + |out|
//   columns split: nt x |a| + |b| + |out|
//
// which is why the split axis is chosen to duplicate the *smaller* operand, why
// the pool shrinks when one copy of it is already large (`MAX_REPLICATED`), and
// why a memory-bound product declines outright (`worth_it`): crossing a thread
// boundary is a copy, and copies do not get cheaper as the pool grows.
//
// Numerics: a block is computed by the same kernels the serial path uses, on the
// same `k` order, so every element carries the summation tree it would have had
// serially. Splitting the work cannot change a bit -- `tests/mt_test.goose`
// compares the two results with `==`, not a tolerance.

namespace mt;

import std;
import tensor from "../tensor";

// Workers the caller asked for; 0 means "ask the machine".
var g_workers: i64 = 0;
// Calls that actually went through a pool, so a caller (and the test) can tell
// the threaded path from the fallback instead of assuming it.
var g_threaded: i64 = 0;

// Multiply-adds below this are not worth a spawn plus two copies.
let MIN_WORK: i64 = 1 << 23;
// Ceiling on the bytes of duplicated operand a single call may queue. Every
// worker holds its own copy of the replicated operand, so a wide projection
// (4096 x 4096 f32 = 64 MB) would otherwise put nt copies in the queue at once.
let MAX_REPLICATED: i64 = 1 << 28;
// The hard ceiling on an explicit request, and the cap `auto` stops at. The
// second is lower on purpose: these kernels saturate memory before the core
// count, and on a hybrid CPU the extra cores are efficiency cores. On an M3 Pro,
// 1024 cubed at 11 workers is 5% slower than at 8, and 512 cubed is flat from 6.
let MAX_WORKERS: i64 = 16;
let AUTO_WORKERS: i64 = 8;
// A block narrower than this stops amortising its copy of the replicated
// operand, so the pool is cut to give each worker at least this many rows (or
// columns, when that is the split axis).
let MIN_BLOCK: i64 = 64;

fn threaded_calls() -> i64 { return g_threaded; }
fn reset_threaded_calls() { g_threaded = 0; }

// 0 restores the default, a negative count is treated as 0.
fn set_threads(n: i64) {
    g_workers = if n < 0 { 0 } else { n };
}

// The worker count a call would use, before it is capped by the shape.
fn num_threads() -> i64 {
    var n = g_workers;
    if n <= 0 {
        n = hardware_threads();
        if n > AUTO_WORKERS { n = AUTO_WORKERS; }
    } else if n > MAX_WORKERS {
        n = MAX_WORKERS;
    }
    if n < 1 { n = 1; }
    return n;
}

// The pool for an axis of `dim` outputs: never more than one block of MIN_BLOCK
// per worker, but two as soon as the axis can be halved.
fn pool(dim: i64) -> i64 {
    var n = num_threads();
    let by_block = dim / MIN_BLOCK;
    if by_block < 2 {
        n = if dim >= 2 { 2 } else { 1 };
    } else if n > by_block {
        n = by_block;
    }
    return n;
}

// Whether a product is worth a pool at all.
//
// Two tests, and the second one is the one that matters. The first is a floor:
// below MIN_WORK a spawn costs more than the arithmetic. The second is the ratio
// of arithmetic to bytes moved. One pass over each operand plus the queue's copy
// of it, so roughly three passes: 3 x (k*n + m*k) elements in, m*n out. A
// single-token projection (m = 1, k = n = 4096) moves 200 MB to do 33 MFLOP,
// which is 0.17 flops per byte -- memory-bound, and eight workers only make the
// traffic worse; the serial kernel at 12 GFLOP/s wins. Requiring two
// multiply-adds per byte moved sends that case to the serial path and keeps the
// ones that scale.
fn worth_it(m: i64, k: i64, n: i64) -> bool {
    if m <= 0 || k <= 0 || n <= 0 { return false; }
    let ops = m * k * n;
    if ops < MIN_WORK { return false; }
    let bytes = 4 * (3 * (k * n + m * k) + m * n);
    return ops >= 2 * bytes;
}

// --- the message types -------------------------------------------------------
//
// A struct with a `T[]` field is variable-size but flat: contiguous, no
// reference inside, so it crosses a queue as one copy. `transposed` selects the
// kernel, and with it the meaning of `b`: the whole (n, k) operand when the rows
// were split, one contiguous band of it when the columns were.

struct Block {
    a: f32[], b: f32[],
    k: i64, n: i64,
    i0: i64, i1: i64, j0: i64, j1: i64,
    transposed: bool,
}

struct Result { i0: i64, j0: i64, rows: i64, cols: i64, vals: f32[] }

struct Block64 {
    a: f64[], b: f64[],
    k: i64, n: i64,
    i0: i64, i1: i64, j0: i64, j1: i64,
    transposed: bool,
}

struct Result64 { i0: i64, j0: i64, rows: i64, cols: i64, vals: f64[] }

// --- the workers -------------------------------------------------------------
//
// Both call the package's own operators on views of their private copies. That
// keeps one implementation of each inner loop, and it is why a block's result is
// bit-identical to the serial one: it is the same kernel over the same k order,
// with only the block's origin changed.

thread_fn worker() {
    let job = qget<Block>();
    let rows = job.i1 - job.i0;
    let cols = job.j1 - job.j0;
    var vals: f32[>..] = [];
    vals.resize(rows * cols, 0.0);
    var dv = tensor::view_of(vals[..], [rows, cols], [cols, 1]);
    var av = tensor::view_of(job.a[..], [rows, job.k], [job.k, 1]);
    if job.transposed {
        // `job.b` is (cols, k): the weight rows this block owns.
        var bv = tensor::view_of(job.b[..], [cols, job.k], [job.k, 1]);
        tensor::matmul_transb_into(dv, av, bv);
    } else {
        // Row split only, so `job.b` is the whole (k, n) operand and cols == n.
        var bv = tensor::view_of(job.b[..], [job.k, cols], [cols, 1]);
        tensor::matmul_into(dv, av, bv);
    }
    qput(Result { i0: job.i0, j0: job.j0, rows: rows, cols: cols, vals: copy(vals) });
}

thread_fn worker64() {
    let job = qget<Block64>();
    let rows = job.i1 - job.i0;
    let cols = job.j1 - job.j0;
    var vals: f64[>..] = [];
    vals.resize(rows * cols, 0.0);
    var dv = tensor::view_of(vals[..], [rows, cols], [cols, 1]);
    var av = tensor::view_of(job.a[..], [rows, job.k], [job.k, 1]);
    if job.transposed {
        var bv = tensor::view_of(job.b[..], [cols, job.k], [job.k, 1]);
        tensor::matmul_transb_into(dv, av, bv);
    } else {
        var bv = tensor::view_of(job.b[..], [job.k, cols], [cols, 1]);
        tensor::matmul_into(dv, av, bv);
    }
    qput(Result64 { i0: job.i0, j0: job.j0, rows: rows, cols: cols, vals: copy(vals) });
}

// --- one copy, flat ----------------------------------------------------------
//
// A slice cannot cross a queue, so the operand is flattened into a `T[]` first.
// `copy` takes a value, not a slice, so the array is built by appending the slice
// to a growable array and copying that: two memory passes, which is what the
// message needs anyway. Going through `resize` + `copy_into` instead -- to make
// the first pass a vector kernel -- measured *slower*, 356 us against 210 us for
// 8 MB, because `resize` fills the new elements before they are overwritten.

fn flatten_f32(s: f32[:]) -> f32[] {
    var v: f32[>..] = [];
    v.append(s);
    return copy(v);
}

fn flatten_f64(s: f64[:]) -> f64[] {
    var v: f64[>..] = [];
    v.append(s);
    return copy(v);
}

// --- the drivers -------------------------------------------------------------

fn run_f32(dst: f32[:], a: f32[:], b: f32[:],
           m: i64, k: i64, n: i64, transposed: bool) -> bool {
    // Rows split duplicates all of `b`; columns split duplicates all of `a`.
    // Duplicate whichever is smaller, and keep shrinking the pool while one copy
    // of it is too big to put in the queue nt times.
    var split_rows = true;
    if transposed && n > m { split_rows = false; }
    var nt = if split_rows { pool(m) } else { pool(n) };
    let dup = (if split_rows { n } else { m }) * k * 4;
    while nt > 1 && nt * dup > MAX_REPLICATED { nt -= 1; }
    if nt < 2 { return false; }

    var queued: i64 = 0;
    if split_rows {
        for w in nt {
            let i0 = (m * w) / nt;
            let i1 = (m * (w + 1)) / nt;
            qput(Block { a: flatten_f32(a[i0 * k .. i1 * k]), b: flatten_f32(b),
                         k: k, n: n, i0: i0, i1: i1, j0: 0, j1: n,
                         transposed: transposed });
            queued += 1;
        }
    } else {
        let whole = flatten_f32(a);
        for w in nt {
            let j0 = (n * w) / nt;
            let j1 = (n * (w + 1)) / nt;
            qput(Block { a: copy(whole), b: flatten_f32(b[j0 * k .. j1 * k]),
                         k: k, n: n, i0: 0, i1: m, j0: j0, j1: j1,
                         transposed: true });
            queued += 1;
        }
    }

    var ids: i64[>..] = [];
    for w in queued { ids.push(thread_spawn(worker)); }
    var dv = tensor::view_of(dst, [m, n], [n, 1]);
    for w in queued {
        let r = qget<Result>();
        var band = tensor::narrow(tensor::narrow(dv, 0, r.i0, r.rows), 1, r.j0, r.cols);
        tensor::copy_into(band, tensor::view_of(r.vals[..], [r.rows, r.cols], [r.cols, 1]));
    }
    for id in ids { thread_wait(id); }
    g_threaded += 1;
    return true;
}

fn run_f64(dst: f64[:], a: f64[:], b: f64[:],
           m: i64, k: i64, n: i64, transposed: bool) -> bool {
    var split_rows = true;
    if transposed && n > m { split_rows = false; }
    var nt = if split_rows { pool(m) } else { pool(n) };
    let dup = (if split_rows { n } else { m }) * k * 8;
    while nt > 1 && nt * dup > MAX_REPLICATED { nt -= 1; }
    if nt < 2 { return false; }

    var queued: i64 = 0;
    if split_rows {
        for w in nt {
            let i0 = (m * w) / nt;
            let i1 = (m * (w + 1)) / nt;
            qput(Block64 { a: flatten_f64(a[i0 * k .. i1 * k]), b: flatten_f64(b),
                           k: k, n: n, i0: i0, i1: i1, j0: 0, j1: n,
                           transposed: transposed });
            queued += 1;
        }
    } else {
        let whole = flatten_f64(a);
        for w in nt {
            let j0 = (n * w) / nt;
            let j1 = (n * (w + 1)) / nt;
            qput(Block64 { a: copy(whole), b: flatten_f64(b[j0 * k .. j1 * k]),
                           k: k, n: n, i0: 0, i1: m, j0: j0, j1: j1,
                           transposed: true });
            queued += 1;
        }
    }

    var ids: i64[>..] = [];
    for w in queued { ids.push(thread_spawn(worker64)); }
    var dv = tensor::view_of(dst, [m, n], [n, 1]);
    for w in queued {
        let r = qget<Result64>();
        var band = tensor::narrow(tensor::narrow(dv, 0, r.i0, r.rows), 1, r.j0, r.cols);
        tensor::copy_into(band, tensor::view_of(r.vals[..], [r.rows, r.cols], [r.cols, 1]));
    }
    for id in ids { thread_wait(id); }
    g_threaded += 1;
    return true;
}

// `false` means "not worth threading": the caller keeps the serial operator. The
// generic form is that answer for every other element type; f32 and f64 override
// it. Same monomorphise-then-resolve trick as `tensor/vecops.goose`.
fn run<T>(dst: T[:], a: T[:], b: T[:],
          m: i64, k: i64, n: i64, transposed: bool) -> bool {
    return false;
}

fn run(dst: f32[:], a: f32[:], b: f32[:],
       m: i64, k: i64, n: i64, transposed: bool) -> bool {
    return run_f32(dst, a, b, m, k, n, transposed);
}

fn run(dst: f64[:], a: f64[:], b: f64[:],
       m: i64, k: i64, n: i64, transposed: bool) -> bool {
    return run_f64(dst, a, b, m, k, n, transposed);
}

// --- the entry points --------------------------------------------------------
//
// Drop-in for `tensor::matmul_into` / `tensor::matmul_transb_into`: same
// contract, same validation, same result. Anything the parallel path cannot
// take -- a strided view, a shape below the work threshold, a pool of one --
// falls through to the serial operator rather than failing.
//
// One at a time, please. The queues are one per type for the whole process, so
// two threads calling these concurrently would mix up their blocks and their
// operands. Nothing here is thread-safe, and Goose has no locks to make it so.

fn matmul_into<T>(dst: tensor::View<T>&, a: tensor::View<T>, b: tensor::View<T>) {
    if a.rank == 2 && b.rank == 2 && dst.rank == 2 &&
       a.shape[1] == b.shape[0] &&
       dst.shape[0] == a.shape[0] && dst.shape[1] == b.shape[1] &&
       tensor::is_contiguous(a) && tensor::is_contiguous(b) && tensor::is_contiguous(dst) &&
       a.data.len == a.shape[0] * a.shape[1] &&
       b.data.len == b.shape[0] * b.shape[1] &&
       dst.data.len == dst.shape[0] * dst.shape[1] {
        let m = a.shape[0];
        let k = a.shape[1];
        let n = b.shape[1];
        if worth_it(m, k, n) && run(dst.data, a.data, b.data, m, k, n, false) { return; }
    }
    tensor::matmul_into(dst, a, b);
}

fn matmul_transb_into<T>(dst: tensor::View<T>&, a: tensor::View<T>, b: tensor::View<T>) {
    if a.rank == 2 && b.rank == 2 && dst.rank == 2 &&
       b.shape[1] == a.shape[1] &&
       dst.shape[0] == a.shape[0] && dst.shape[1] == b.shape[0] &&
       tensor::is_contiguous(a) && tensor::is_contiguous(b) && tensor::is_contiguous(dst) &&
       a.data.len == a.shape[0] * a.shape[1] &&
       b.data.len == b.shape[0] * b.shape[1] &&
       dst.data.len == dst.shape[0] * dst.shape[1] {
        let m = a.shape[0];
        let k = a.shape[1];
        let n = b.shape[0];
        if worth_it(m, k, n) && run(dst.data, a.data, b.data, m, k, n, true) { return; }
    }
    tensor::matmul_transb_into(dst, a, b);
}
