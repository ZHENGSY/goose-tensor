# goose-tensor

A borrowed N-d tensor view library for [Goose](https://github.com/aardappel/goose).

No heap, no allocator, no ownership. A tensor is a `View<T>`: a slice over the
caller's buffer plus shape and strides. Every operator writes into a
caller-provided destination. The library never allocates and never frees.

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

Run `sh tests/run.sh` for 29 unit checks, a typecheck and an example.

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

So the rank is run-time metadata bounded by `MAX_RANK = 4`, and the element
type is the only type parameter. This is the one structural departure from the
reference design; everything else it proposed is implemented.

## What the view layer buys

A `View<T>` is `{ data: T[:], shape: i64[4], strides: i64[4], rank: i64 }`.
Because operators index through strides instead of assuming contiguity:

- **Broadcast is a stride of 0.** `broadcast_to` sets the stride of a size-1
  axis to 0; reads then re-fetch one value. No copy, no special-case loop.
- **Transpose is a stride swap.** `matmul_transb_into(dst, a, w)` computes
  `a @ w^T` by transposing `w`'s last two strides. A GGUF `(out, in)` weight is
  used in place; there is no `B^T` copy.
- **Several views share one buffer.** A read-only slice and a broadcast view
  coexist; a writable view writes through to the caller's storage. All checked
  by the compiler, none by the library.
- **Reshape is metadata-only** for a contiguous view; it does not copy.

## API

Core (`tensor/core.goose`):

```goose
View<T> { data, shape, strides, rank }
numel(v)  last_dim(v)  offset(v, idx)  get(v, idx)  set(v, idx, value)
at_linear(v, i)   // logical linear index -> physical offset
```

Views (`tensor/views.goose`), all metadata-only except `contiguous`'s check:

```goose
contiguous(data, dims)     is_contiguous(v)
reshape(v, dims)           broadcast_to(v, dims)     transpose(v)
rows(v, from, to)
```

Elementwise (`tensor/ops.goose`), destination-passing:

```goose
add_into(dst, a, b)  sub_into  mul_into  div_into
fill_into(dst, value)  copy_into(dst, src)
```

Reductions (`tensor/reduce.goose`):

```goose
sum_all(v)  max_all(v)  mean_all(v)
sum_axis_into(dst, src, axis)   mean_axis_into(dst, src, axis)
```

Matrix multiply (`tensor/matmul.goose`):

```goose
matmul_into(dst, a, b)          // (m,k) @ (k,n)
matmul_transb_into(dst, a, b)   // (m,k) @ (n,k)^T
```

## Contract

1. **The caller owns storage.** Pass `buf[..]` to `contiguous`; the view borrows
   it. The compiler checks the lifetime. The library has no `empty`, `zeros` or
   any constructor that allocates.
2. **Operators are destination-passing.** `dst` must be a distinct variable from
   the inputs. There is no allocating form, because there is nothing to allocate
   from.
3. **Shapes must match exactly.** `add_into` does not broadcast implicitly;
   call `broadcast_to` first. This keeps the operator loop a single linear pass
   in the contiguous case.
4. **Rank is 1–4 at run time.** `MAX_RANK` is a constant; a rank outside it
   aborts with a message that names the operation.
5. **No negative strides, no dtype conversion, no views of views that outlive
   their base.** A view is always a slice of a buffer that outlives it.

## Spike record

The design was gated on four compiler facts, each a file in `spike/`:

| spike | question | result |
|---|---|---|
| `01_generic_struct.goose` | generic struct with a fixed length | compiles and runs |
| `02_length_param.goose` | type parameter as array length | **rejected** by the compiler |
| `03_slice_view.goose` | slice as a struct field, returned and read | compiles and runs |
| `04_multi_view.goose` | several views over one buffer, stride 0 broadcast | runs: `b[0][1] == b[1][1]` |
| `05_write_view.goose` | writable view writes through | runs: storage becomes `7 7 7` |

These are kept as evidence, not as tests: `spike/02` is expected to fail, so
`tests/run.sh` does not run the directory.

## Limits and next steps

- **Single-axis reductions.** Multi-axis and `keepdims` are not implemented.
  `keepdims` matters for the norm pattern `x - mean(x, axis, keepdims)`.
- **No SIMD seam yet.** The contiguous path is a plain loop the C compiler can
  vectorize; the strided path recomputes a coordinate per element. A
  `kernels.goose` layer with `simd fn`, replaceable by C, is the next step.
- **No f16 / bf16, no dtype promotion.** `T` is whatever the buffer holds.
- **No C ABI.** That belongs to a host binding, not to the view layer.
- **No negative strides or arbitrary axis permutation.** `transpose` swaps the
  last two axes; a general permutation is straightforward but not needed yet.

## Relation to AIinGoose

[AIinGoose](../AIinGoose) has its own `tensor/` package: an f32-only inference
layer that owns a growable buffer, allocates destinations, and exports a C ABI.
This repository is the opposite trade: no ownership, no allocation, a generic
element type, and views. They do not share code.
