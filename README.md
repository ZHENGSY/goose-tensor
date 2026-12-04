# goose-tensor

A borrowed N-d tensor library for [Goose](https://github.com/aardappel/goose).

No heap, no allocator, no ownership. A tensor is a `View<T>`: a slice over the
caller's buffer plus shape and strides. Every operator writes into a
caller-provided destination. The library never allocates and never frees; the one
owning type, `Buffer<T>`, grows only inside an explicit `zeros`, `filled` or
`reserve` call.

Status: **v0.3.0**, 118 unit checks, 481 cross-checks against NumPy,
benchmarked. Single-threaded, scalar kernels — see
[Performance](#performance) for what that means in numbers.

```goose
import std;
import tensor from "../tensor";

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

Run `sh tests/run.sh` for the typecheck, 118 unit checks and the example;
`sh xval/run.sh` cross-validates the operators against NumPy
([Cross-validation](#cross-validation)).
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

- **481 property checks** — every operator, on random inputs, in six physical
  layouts (contiguous, transposed, rank-3 axis swap, strided column, broadcast,
  plain), compared against `ref/model.py`, which states each operator as the
  NumPy primitive that defines it.
- **Four ported demos** — the NumPy broadcasting guide, the Eigen "Getting
  started" tutorial, PyTorch's `scaled_dot_product_attention` + `LayerNorm`, and
  the ggml / llama.cpp conventions for `mul_mat`, `soft_max`, `norm`,
  `rms_norm` — each a Goose program whose printed numbers are recomputed in
  NumPy and compared.

The two sides meet through a C ABI (`xval/capi.goose`) that passes
`(data, shape, strides)`, so a transposed or broadcast array crosses as it lies
in memory. `tensor::view_of` is the entry point that makes this possible, and
the reason it exists in the public API. Deliberate differences from NumPy
(reduction with no axes, NaN in `max`, 0-d results, negative strides) are
asserted rather than papered over: see [docs/xval.md](docs/xval.md).

## Performance

Measured with `goose run bench/tensor_bench.goose`, Apple M3 Pro, single thread,
`goose v2026.4`, default build:

| path | shape | result |
|---|---|---|
| `add_into`, contiguous | 1M f32 × 20 | 7.3–8.1 GB/s |
| `add_into`, broadcast bias | 1024×1024 × 5 | 7.7–8.2 GB/s |
| `matmul_transb_into` | 256×256×256 × 5 | 1.42–1.46 GFLOP/s |
| `matmul_into` | 256×256×256 × 5 | 1.09–1.11 GFLOP/s |
| `softmax_into` | 256×256 × 10 | 0.75–0.76 GB/s |

The broadcast row matters: before the run split (see
[design.md](docs/design.md#9-the-run-split)) a bias add measured 0.16 GB/s,
because the strided path computed six integer divisions per element. Splitting
the last axis into runs and handing each run to the flat kernel closed the gap.

These are scalar kernels: no BLAS, no threads, no explicit SIMD. A 256³ f32
matmul at 1.4 GFLOP/s is the honest number for a no-allocator library that has
not yet grown a C backend. `kernels.goose` is the seam where one goes.

## API

| module | surface |
|---|---|
| `core` | `View<T>`, `numel`, `is_empty`, `last_dim`, `offset`, `get`, `set`, `at_linear`, `span` |
| `views` | `contiguous`, `view_of`, `can_view_of`, `is_contiguous`, `reshape`, `flatten`, `broadcast_to`, `can_broadcast_to`, `transpose`, `permute`, `narrow`, `rows`, `squeeze`, `unsqueeze`, `concat_into` |
| `kernels` | flat-slice `checkfree` kernels: `add_k` … `argmax_k` |
| `ops` | `add_into` … `clamp_into`, `sqrt/exp/log/tanh_into`, `dot` |
| `reduce` | `sum/mean/max/min_into(dst, src, axes, keepdims)`, `*_all`, `argmax_all` |
| `matmul` | `matmul_into`, `matmul_transb_into`, `bmm_into`, `can_matmul` |
| `linalg` | `softmax_axis_into`, `softmax_into` |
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

- **Single-threaded, scalar.** No thread pool, no BLAS, no explicit NEON/AVX.
  The `simd` qualifier is on the elementwise kernels but the backend only turns
  it into per-ISA clones on x86.
- **No f16/bf16** and no dtype promotion. `T` is the buffer's element type.
- **No negative strides** and no arbitrary axis permutation beyond `permute`.
- **`bmm` is a reference loop**, not a blocked kernel; it exists for correctness
  and for shapes that do not fit `matmul_transb`.
- **`max`/`min` reductions make two passes** to avoid needing a smallest value
  for a generic `T`.
- **No sort, no gather/scatter, no FFT.** Out of scope for v0.2.
- Next: a C/BLAS kernel backend behind `kernels.goose`, a threaded `matmul`, and
  f16 storage with f32 accumulation.

## Where this sits

[`goose-llm`](../goose-llm) is the inference layer: an f32 `Tensor` that owns a
growable buffer, the fused transformer kernels (norms, softmax, SwiGLU), and a C
ABI for a host. It depends on this package for views, strides, broadcasting,
multi-axis reduction and the flat kernels.

[AIinGoose](../AIinGoose) is the engine above it — GGUF loading, sampler, KV
cache, CLI and TUI.

The split is: general mechanisms here, LLM-specific fusion there, application
above.
