# goose-tensor

A borrowed N-d tensor library for [Goose](https://github.com/aardappel/goose).

No heap, no allocator, no ownership. A tensor is a `View<T>`: a slice over the
caller's buffer plus shape and strides. Every operator writes into a
caller-provided destination. The library never allocates and never frees; the one
owning type, `Buffer<T>`, grows only inside an explicit `zeros`, `filled` or
`reserve` call.

Status: **v0.7.0**, 143 unit checks -- 12 of them path-equivalence, the same
operator through every physical route compared with `==` -- 37
threaded-vs-serial check groups, 508 cross-checks plus an exhaustive f16 check
against NumPy, benchmarked against NumPy in both [columns](#performance).
Explicit NEON and SSE2/AVX2 kernels, no BLAS; a thread pool in `mt.goose` over
the same kernels, 2-4x the serial products.

## Installing

A package is a directory whose entry file is named after the package, and the
name is the one the root imports it by. So this repository *is* the package
`tensor`: `tensor.goose` sits at the root, and `mt.goose` beside it is the module
`tensor.mt`.

```goose
import tensor from "ZHENGSY/goose-tensor@v0.7.0";   // the serial package
import tensor.mt;                                    // optional: the thread pool
```

A git source needs a ref: a tag, a branch, or a **full** 40-character commit --
`git fetch` will not resolve an abbreviated hash from a remote. A path works too
and skips the fetch entirely:

```goose
import tensor from "../goose-tensor";
```

Anything importing `tensor.mt` must be built with `goose build`; see
[Threads](#threads) for why.

```goose
import std;
import tensor from "ZHENGSY/goose-tensor@v0.7.0";

fn main() {
    var x: f32[3] = [1.0, 2.0, 3.0];
    var w: f32[6] = [7.0, 8.0, 9.0, 10.0, 11.0, 12.0];   // (out, in)
    var y: f32[2] = [0.0, 0.0];

    var xv = tensor::contiguous(x[..], [1, 3]);
    var wv = tensor::contiguous(w[..], [2, 3]);
    var yv = tensor::contiguous(y[..], [1, 2]);

    tensor::matmul_transb_into(yv, xv, wv);   // x @ w^T, w used in place
    print(y[0], " ", y[1]);                    // 50.0 68.0
}
```

When the shape is not known at compile time, let the library size the storage:

```goose
var buf = tensor::buffer<f32>();
tensor::zeros(buf, [rows, cols]);
var v = tensor::view(buf);
```

Run `sh tests/run.sh` for the typecheck (which fails on any warning), 143 unit
checks and the example;
`sh xval/run.sh` cross-validates the operators against NumPy
([Cross-validation](#cross-validation)); `sh bench/run.sh` measures against NumPy
([Performance](#performance)).
`docs/api.md` is the reference: every function, its preconditions and its cost.

## Why there is no `Tensor<T, [N]>`

The obvious design — rank and shape in the type, zero metadata — is not
expressible in Goose. A type parameter is always a type, never a size:

> A type parameter is always a type, never a size: `fn f<N>(a: i64[N])` is an
> error. Take a slice `T[:]` instead, which every array kind converts to.
> — *Goose for C++ and Rust Programmers*, §Generics

The compiler confirms it (`spike/02_length_param.goose`):

```
error: array size N names a type parameter, not a constant
fn f<N>(a: i64[N]) -> i64 {
```

So the rank is run-time metadata bounded by `MAX_RANK = 4`, and the element type
is the only type parameter.

## What the view layer buys

A `View<T>` is `{ data: T[:], shape: i64[4], strides: i64[4], rank: i64 }`.
Because operators index through strides instead of assuming contiguity:

- **Broadcast is a stride of 0.** `broadcast_to` sets the stride of a stretched
  axis to 0; reads then re-fetch one value.
- **Transpose is a stride swap.** `matmul_transb_into(dst, a, w)` computes
  `a @ w^T` by transposing `w`'s last two strides. A GGUF `(out, in)` weight is
  used in place; there is no `B^T` copy.
- **Narrow is a data slice.** `narrow(v, axis, start, count)` cuts the borrow to
  exactly the reachable span, so it is correct on a strided view too.
- **Several views share one buffer**, read-only or writable, checked by the
  compiler.
- **Reshape and flatten are metadata-only** for a contiguous view.

## Cross-validation

`tests/` checks this library against expectations written beside it, which
cannot catch a misreading of what an operator is *supposed* to compute. `xval/`
checks it against NumPy, over NumPy's own memory:

- **508 property checks** — every operator, on random inputs, in six physical
  layouts (contiguous, transposed, rank-3 axis swap, strided column, broadcast,
  plain), compared against `ref/model.py`, which states each operator as the
  NumPy primitive that defines it. Plus the cases where "close enough" is wrong:
  NaN and infinity propagation, the signed zero, softmax at 1e30, size-1 axes,
  reductions over a broadcast axis.
- **Six ported demos** — the NumPy broadcasting guide, the Eigen "Getting
  started" tutorial, PyTorch's `scaled_dot_product_attention` + `LayerNorm`,
  the ggml / llama.cpp conventions for `mul_mat`, `soft_max`, `norm`,
  `rms_norm`, tinygrad's broadcast-and-sum matmul (the README's own fragment),
  and xtensor's row-view broadcast plus its `(4,2,1) + (2,3)` alignment rule —
  each a Goose program whose printed numbers are recomputed in NumPy and
  compared.
- **An exhaustive f16 check** — all 65536 half patterns decode bit-exactly
  against numpy's `float16`, and 40k values encode bit-exactly including 103
  exact ties, through three independent implementations.

The two sides meet through a C ABI (`xval/capi.goose`) that passes
`(data, shape, strides)`, so a transposed or broadcast array crosses as it lies
in memory. `tensor::view_of` is the entry point that makes this possible, and
the reason it exists in the public API. Deliberate differences from NumPy
(reduction with no axes, NaN in `max`, 0-d results, negative strides) are
asserted rather than papered over: see [docs/xval.md](docs/xval.md).

## Performance

`sh bench/run.sh`, Apple M3 Pro, single thread, clang `-O2`. The NumPy column is
the same shapes, same byte accounting, same best-of-five, with the BLAS thread
count forced to one:

| path | shape | goose | numpy | ratio |
|---|---|---|---|---|
| `add_into` | 1M f32 × 20 | 120.4 GB/s | 118.0 GB/s | 1.02x |
| `add_into`, broadcast bias | 1024×1024 × 5 | 125.8 GB/s | 105.5 GB/s | 1.19x |
| `sum_into`, last axis | 1024×1024 × 10 | 32.3 GB/s | 33.1 GB/s | 0.97x |
| `dot` | 1M f32 × 20 | 46.5 GB/s | 616.0 GB/s | 0.08x |
| `softmax_into` | 256×256 × 10 | 11.4 GB/s | 11.6 GB/s | 0.98x |
| `exp_into` | 1M f32 × 10 | 6.9 GB/s | 6.2 GB/s | 1.10x |
| `sqrt_into` | 1M f32 × 10 | 64.9 GB/s | 64.6 GB/s | 1.00x |
| `matmul_transb_into` | 256³ × 5 | 23.5 GFLOP/s | 1103.2 GFLOP/s | 0.02x |
| `matmul_into` | 256³ × 5 | 14.4 GFLOP/s | 1213.2 GFLOP/s | 0.01x |
| `bmm_into` | 8×256³ × 2 | 14.4 GFLOP/s | 1445.3 GFLOP/s | 0.01x |
| `bmm_transb_into` | 8×256³ × 2 | 23.3 GFLOP/s | 1267.8 GFLOP/s | 0.02x |
| `half_decode_into` | 1M × 20 | 123.7 GB/s | 122.4 GB/s | 1.01x |
| `half_dot` | 1M × 20 | 25.2 GB/s | 3.2 GB/s | 7.85x |
| `half_matmul_transb_into` | 256³ × 5 | 10.4 GFLOP/s | 1097.7 GFLOP/s | 0.01x |

`exp` and `sqrt` are libm calls, not vector work: their GB/s is the operator's
rate at one read and one write per element, and matching NumPy there is the
whole point -- they used to pay `at_linear` twice per element and ran 3.8x and
21x slower. `bmm` is one `matmul_into` per layer; `bmm_transb_into` is the
projection shape a transformer uses, where every output element is one dot.

Three things to read carefully.

**Measure on a quiet machine.** A run taken while another build is executing
reads up to a third low on the bandwidth-bound rows (82.8 GB/s for `add` against
120.4 idle). The numbers below are the best of three runs.

**Use `goose build`, not `goose run`, for numbers.** `goose run` compiles in
process with TinyCC, which does not vectorise: the same contiguous `add` measures
4.3 GB/s there against 112 from a clang build. Every performance figure this
README carried before v0.4.0 was taken the wrong way and was 10x too low.

**The matmul rows are a hardware comparison, not an implementation one.**
Accelerate dispatches `sgemm` to AMX, the matrix coprocessor on Apple silicon,
worth ~1.3 TFLOP/s from one core. Measured against the NEON FMA peak instead --
4 lanes × 2 flops × 3.5 GHz, ~28 GFLOP/s -- `matmul_transb_into` is at 84% and
`matmul_into` at 51%, the difference being that `(k, n)` weights are read down
their columns. `docs/design.md` §13 has the breakdown.

### Threads

`mt.goose` is a module of the same package over the same kernels. Its numbers, same machine, same
`goose build`, serial against a pool of eight:

| path | shape | serial | 8 workers | |
|---|---|---|---|---|
| `matmul_transb_into` | 256³ | 22.5 GFLOP/s | 49.3 | 2.19x |
| `matmul_transb_into` | 512³ | 17.8 | 63.8 | 3.58x |
| `matmul_transb_into` | 1024³ | 15.4 | 60.7 | 3.94x |
| `matmul_into` | 512³ | 12.8 | 38.4 | 2.99x |
| `matmul_transb_into` | 1×4096×4096 | 12.1 | 12.1 | falls back |

The serial column here is from the same run as the worker column, so it differs
by a few percent from the table above -- the ratio is the point, not the absolute
speed.

The last row is the interesting one. Goose threads share no memory, so a worker
is a separate program that gets a *copy* of its block: crossing a thread boundary
is a copy, and copies do not get cheaper as the pool grows. A single-token
projection moves 200 MB to do 33 MFLOP -- 0.17 flops per byte -- so the pool
declines it and the serial kernel runs instead. `mt::worth_it` is that judgement,
and it is why this is not the default.

Not the default for a second reason: a Goose program that holds a `thread_fn`
using a queue cannot be run by `goose run` (TinyCC cannot place thread-local
storage), so importing the pool would take the fast edit-run loop away from every
user of `tensor`. `docs/design.md` §16 has the protocol and the measurements.

## f16

Half precision is a storage format, not an element type: weights sit in
`View<u16>` and every operator converts to f32 and accumulates in f32.

```goose
tensor::half_encode_into(w16, w32);      // f32 weights -> half
tensor::half_matmul_transb_into(y, x, w16);   // x @ w16^T, no decoded copy
```

The conversion is exhaustive-checked against numpy's `float16` over all 65536
half patterns, in three implementations that agree bit for bit (a `_Float16`
`fcvt`, its integer fallback for TinyCC, and the Goose reference). What it buys
is bandwidth, not arithmetic: a half matmul is ~half the speed of the f32 one
because each weight must be converted before it can multiply.

## API

| module | surface |
|---|---|
| `core` | `View<T>`, `numel`, `is_empty`, `last_dim`, `offset`, `get`, `set`, `at_linear`, `span` |
| `views` | `contiguous`, `view_of`, `can_view_of`, `is_contiguous`, `reshape`, `flatten`, `broadcast_to`, `can_broadcast_to`, `transpose`, `permute`, `narrow`, `rows`, `squeeze`, `unsqueeze`, `concat_into` |
| `kernels` | flat-slice `checkfree` kernels: `add_k` … `argmax_k` |
| `ops` | `add_into` … `clamp_into`, `sqrt/exp/log/tanh_into`, `dot` |
| `reduce` | `sum/mean/max/min_into(dst, src, axes, keepdims)`, `*_all`, `argmax_all` |
| `matmul` | `matmul_into`, `matmul_transb_into`, `bmm_into`, `bmm_transb_into`, `linear_into`, `can_matmul` |
| `linalg` | `softmax_axis_into`, `softmax_into` |
| `half` | `half_to_f32`, `f32_to_half`, `half_decode_into`, `half_encode_into`, `half_dot`, `half_matmul_transb_into` |
| `buffer` | `Buffer<T>`, `buffer`, `reserve`, `view`, `zeros`, `filled` |

[`docs/api.md`](docs/api.md) documents each one.

## Contract

1. **The caller owns storage.** Pass `buf[..]` to `contiguous`; the view borrows
   it. The compiler checks the lifetime. `Buffer<T>` is the opt-in owner.
2. **Operators are destination-passing.** `dst` must be a distinct variable from
   the inputs, and already have the output shape.
3. **Shapes must match exactly.** `add_into` does not broadcast implicitly; call
   `broadcast_to` first. This keeps the operator loop a single pass.
4. **Rank is 1–4 at run time.** A rank outside it aborts with a message naming
   the operation.
5. **A violated precondition aborts.** Goose has no exceptions. Shapes from
   untrusted input go through `can_broadcast_to` / `can_matmul` first.
6. **No negative strides, no dtype conversion, no aliasing destination.**

## Spike record

The design was gated on compiler facts, each a file in `spike/`:

| spike | question | result |
|---|---|---|
| `01_generic_struct.goose` | generic struct with a fixed length | compiles and runs |
| `02_length_param.goose` | type parameter as array length | **rejected** by the compiler |
| `03_slice_view.goose` | slice as a struct field, returned and read | compiles and runs |
| `04_multi_view.goose` | several views over one buffer, stride 0 broadcast | runs: `b[0][1] == b[1][1]` |
| `05_write_view.goose` | writable view writes through | runs: storage becomes `7 7 7` |
| `06_kernel_qualifiers.goose` | generic `checkfree simd fn` over slices | compiles and runs for f32/f64/i32 |
| `07_buffer_struct.goose` | generic struct owning a growable | compiles: grow, reuse, shrink |
| `08_buffer_view.goose` | a view over a `Buffer`'s growable escapes | runs: writes reach the buffer |

`spike/02` is expected to fail; `tests/run.sh` does not run the directory.

## Limits and next steps

- **Single-threaded unless you ask.** No BLAS. The vector kernels are explicit
  (`include/simd.h`): SSE2 baseline plus run-time AVX2 on x86-64, NEON on arm64.
  Reductions deliberately do not use FMA, so a sum is the same bits on every
  ISA; that costs about half the peak FLOPs on those paths.
- **Threading is a module, and one call at a time.** `import tensor.mt;` needs
  `goose build`, and its queues are one per type per process, so two threads
  calling `mt::matmul_into` concurrently would mix their blocks. One at a time.
- **AVX2 is chosen at run time, AVX-512 is not used.** An x86 build carries both
  the SSE2 and the AVX2 kernel; the first call to any operator asks cpuid once.
- **f16 is storage, not an element type.** Weights live in `View<u16>` and every
  operator converts to f32, so there is no `f16` arithmetic and no implicit
  promotion; bf16 is not implemented. `T` is the buffer's element type.
- **No negative strides** and no arbitrary axis permutation beyond `permute`.
- **`bmm` is one `matmul_into` per batch layer**, so a contiguous batch reaches
  the flat kernel and a strided one the four-column loop. `bmm_transb_into` is
  the (batch, m, k) @ (batch, n, k) form a projection uses, and it is 1.6-2.4x
  faster than `bmm_into` because each output element becomes one dot product.
- **`max`/`min` reductions make two passes** to avoid needing a smallest value
  for a generic `T`.
- **No sort, no gather/scatter, no FFT.** Out of scope for v0.2.
- Next: a C/BLAS kernel backend behind `kernels.goose`, a blocked `matmul_flat`,
  and f16 weights fed straight to the matrix kernels.

## When to use this

The measured split is stark and decides most cases: elementwise and reduction
work is **at NumPy parity** (0.98-1.17x), while a GEMM is **50-70x behind** a BLAS
that reaches a matrix coprocessor. So this library is the right choice unless
your profile is dominated by large matrix products.

[docs/when-to-use.md](docs/when-to-use.md) is the long form: the six-case
decision table, what a C/C++ wrapper does and does not buy, where to put the
seam if you wrap (at the kernel, not the type), and the checklist.

## Where this sits

[`goose-llm`](../goose-llm) is the inference layer: an f32 `Tensor` that owns a
growable buffer, the fused transformer kernels (norms, softmax, SwiGLU), and a C
ABI for a host. It depends on this package for views, strides, broadcasting,
multi-axis reduction and the flat kernels.

[AIinGoose](../AIinGoose) is the engine above it — GGUF loading, sampler, KV
cache, CLI and TUI.

The split is: general mechanisms here, LLM-specific fusion there, application
above.
