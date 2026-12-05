# API reference

Everything in `namespace tensor`, plus the module `tensor.mt` (its own
`namespace mt`). The package root is this repository: `tensor.goose` at the
root, `mt.goose` beside it. `import tensor from "ZHENGSY/goose-tensor@v0.7.0";`
declares the package and imports the entry module; `import tensor.mt;` imports
the pool. Anything not listed here is internal and may change without a version
bump: `Run`, `Run1`, `Plan`, `run_base`, `run_base1`,
`plan_reduce`, `accumulate`, `seed_regions`, `update_max`, `update_min`, `flat`,
`lin_offset`, `fail`.

## Conventions

**Destination-passing.** Every operator has one form, `*_into(dst, ...)`, and
writes into a view the caller built. Nothing returns a newly allocated tensor,
because there is nowhere to allocate from. The destination's shape must already
be the output shape; `dst` must be a distinct variable from the inputs.

`dst` is a `View<T>&`, so it must be a **place**, not a value: `d = tensor::view(b)`
then `add_into(d, a, b)` compiles, while `add_into(tensor::view(b), a, b)` does
not ("no matching overload"). This is deliberate. Only the operators that replace
the destination's shape or strides -- `reshape_into`, `permute`, `transpose` --
need the reference, but the signature is uniform so a destination always looks
like one.

**Abort model.** Goose has no exceptions and no error returns. A violated
precondition aborts the process with `tensor: <message>`. This is programmer
error, in the same sense as an out-of-range slice. For shapes that come from a
file or a network peer, test with the `can_*` predicates first:

```goose
if !tensor::can_broadcast_to(bias, [rows, cols]) { /* handle */ }
if !tensor::can_matmul(a, b) { /* handle */ }
```

**Rank 1..4.** `MAX_RANK = 4`. A rank outside the range aborts. The element type
`T` is the only type parameter; Goose rejects a length as a type parameter, so
shapes are run-time metadata.

**Strides and contiguity.** A view is row-major contiguous when, from the last
axis backwards, each stride equals the product of the sizes after it. Size-1 axes
are ignored, so `unsqueeze` costs nothing. Negative strides are not produced by
any function in the package and are not supported.

**Aliasing.** Inputs may alias each other (they are read-only). `dst` must not
alias an input, with two documented exceptions: `axpy_into` allows `dst` and `x`
to be the same view, and `copy_into` behaves like `memmove` when it is not (a
properly overlapping copy through a strided path is undefined, so copy via a
different buffer if the views overlap partially).

**Paths.** Each elementwise operator picks one of three paths: all-contiguous
(one `checkfree` kernel over the whole count), unit-stride last axis (one kernel
call per run), or fully strided (a reference loop). They return **the same bits**,
not merely the same values -- every path uses the same summation tree -- and
`tests/tensor_test.goose` asserts it with `==` for softmax, `dot`, `sum_all` and
`max`/`min`.

`matmul_into` and `matmul_transb_into` are different sums: `(k,n)` and `(n,k)`
layout reassociate the same product differently, so `a @ b` and `a @ b^T` of the
same numbers need not agree in the last bit. Within one of them, the contiguous
and strided routes do agree; that is what `tests/mt_test.goose` and the
`matmul` lines of the equivalence family check.

## core.goose

```goose
let MAX_RANK = 4;

struct View<T> {
    data:    T[:],          // the borrowed elements
    shape:   i64[4],
    strides: i64[4],        // in elements
    rank:    i64,
}
```

| function | semantics | precondition | cost |
|---|---|---|---|
| `numel(v)` | product of the shape | — | O(rank) |
| `is_empty(v)` | `numel(v) == 0` | — | O(rank) |
| `last_dim(v)` | `shape[rank-1]` | rank ≥ 1 | O(1) |
| `offset(v, idx)` | physical offset of a logical index | `idx.len == rank`, each index in range | O(rank) |
| `get(v, idx)` | `v.data[offset(v, idx)]` | as `offset` | O(rank) |
| `set(v&, idx, value)` | writes through | as `offset` | O(rank) |
| `at_linear(v, i)` | physical offset of the `i`-th element in logical row-major order | `0 <= i < numel(v)`; not checked | O(rank) divisions |
| `span(v)` | `max(reachable offset) + 1` | — | O(rank) |
| `region_offset(v, axis, r)` | offset of the `r`-th position of the sub-space with `axis` removed | `axis` in range | O(rank) |

`span` is what makes `narrow` safe on a strided view: the returned view's data
slice is cut to exactly the reachable elements, not to `rows * cols`.

## views.goose

Metadata-only unless stated.

| function | semantics | precondition |
|---|---|---|
| `contiguous(data, dims)` | a view over `data` with row-major strides | `1 <= dims.len <= 4`, non-negative, `data.len == product` |
| `can_view_of(data_len, dims, steps)` | predicate for a caller-supplied layout | — |
| `view_of(data, dims, steps)` | a view with explicit strides; `data` is trimmed to `span` | `can_view_of` |
| `is_contiguous(v)` | row-major check, ignoring size-1 axes | — |
| `reshape(v, dims)` | same elements, new shape | `v` contiguous, element count matches |
| `flatten(v)` | `reshape(v, [numel(v)])` | `v` contiguous |
| `can_broadcast_to(v, dims)` | NumPy rule, as a predicate | — |
| `broadcast_to(v, dims)` | strides become 0 where an axis is stretched | `can_broadcast_to` |
| `transpose(v)` | swap the last two axes' shape and strides | rank ≥ 2 |
| `permute(v, order)` | `order[i]` is the source axis that becomes axis `i` | `order.len == rank`, a permutation |
| `narrow(v, axis, start, count)` | sub-range of one axis, others full | `[start, start+count)` inside the axis |
| `rows(v, from, to)` | `narrow(v, 0, from, to-from)` | rank 2 |
| `squeeze(v, axis)` | drop a size-1 axis | `shape[axis] == 1`, rank ≥ 2 |
| `unsqueeze(v, axis)` | insert a size-1 axis with stride 0 | `rank + 1 <= 4` |
| `concat_into(dst&, a, b, axis)` | join two views along one axis | equal ranks, all other axes agree, `dst.shape[axis] == a+b` |

`concat_into` is the only copying function in this module. If `axis == 0` and all
three views are contiguous, it is two `copy_k` calls.

`view_of` is the one constructor that takes the layout from the caller, and the
only way to reach the library from another language's array: `numpy.as_strided`,
Eigen's `Map<Matrix, Stride>` and a C host's `{ptr, shape, strides}` all land
here. Strides are in elements, non-negative (a stride of 0 is a broadcast axis),
and `data` is trimmed to the slice the view can reach, so a view never claims an
element it cannot address and the contiguous fast paths still fire. `can_view_of`
is the predicate for shapes that come from outside the program.

NumPy's broadcast rule is on the **tail** of the shape, so `(3,) -> (2,3)` works
and `(2,) -> (2,1)` does not. Use `unsqueeze` first to build a column.

## kernels.goose

Flat-slice kernels over `T[:]`. Each `*_k` entry states its length precondition
once and hands the loop to `*_run`, which has an f32 and an f64 overload in
`vecops.goose` (the C kernels in `include/simd.h`) and a generic `checkfree`
fallback here. Goose resolves the overload after monomorphisation, so the choice
is made at compile time from `T`: no type test, no tag. The fallbacks are also
the reference implementations the C kernels are compared against, bit for bit.

```goose
add_k sub_k mul_k div_k maximum_k minimum_k      // (dst, a, b)
fill_k(dst, v)          copy_k(dst, src)
neg_k abs_k             clamp_k(dst, a, lo, hi)
add_scalar_k sub_scalar_k mul_scalar_k div_scalar_k max_scalar_k min_scalar_k
axpy_k(dst, x, alpha)                            // dst += alpha * x
dot_k(a, b)  sum_k(a)  max_k(a)  min_k(a)  argmax_k(a)
```

### vecops.goose

The vector seam. For each operator above (except `argmax_k`, which returns an
index) there are two concrete overloads, `f32[:]` and `f64[:]`, which call
`include/simd.h`. The generic fallback lives beside the `*_k` it belongs to, so a
call with `T = i32` still compiles and still runs the plain loop.

```goose
add_run(dst, a, b)             // f32/f64 -> C, otherwise the reference loop
sum_run(a)  dot_run(a, b)
matmul_flat_run(dst, a, b, m, k, n)
matmul_transb_run(dst, a, b, m, k, n)
```

The C kernels are SSE2 on x86-64, with an AVX2 version selected once at run time
from cpuid; NEON on arm64; plain C under TinyCC and elsewhere. Reductions keep
the same four-stream tree on every path and never use FMA, so their result does
not depend on the instruction set -- `tests/simd_check.c` compares each kernel
with the fallback using `memcmp` over the float.

These are public so a caller with a flat buffer can skip the view layer, and
because they are the seam a C, BLAS or hand-written vector backend replaces. Each
kernel's `assert` documents its length requirement.

## ops.goose

| function | semantics | notes |
|---|---|---|
| `add_into sub_into mul_into div_into` | elementwise, exact shapes | no implicit broadcast |
| `maximum_into minimum_into` | elementwise max / min | NaN propagates as the comparison does: `max(NaN, x)` keeps `x` |
| `fill_into(dst, v)` | every element becomes `v` | |
| `copy_into(dst, src)` | elementwise copy | same shape; a contiguous `dst` with a strided `src` is the `to_contiguous` operation, so no separate helper exists |
| `axpy_into(dst, x, alpha)` | `dst += alpha * x` | `dst` and `x` may be the same view |
| `add_scalar_into mul_scalar_into` | `dst = a ± s`, `dst = a * s` | |
| `neg_into abs_into relu_into` | unary | `abs` of the most negative integer aborts, as `abs` does |
| `clamp_into(dst, a, lo, hi)` | clamp to `[lo, hi]` | `lo > hi` aborts |
| `sqrt_into exp_into log_into tanh_into` | libm, one call per element | instantiate for floats only; an integer call fails to compile |
| `dot(a, b) -> T` | sum of elementwise products | same shape; empty gives `default<T>()` |

Division by zero follows IEEE for floats and aborts for integers.

## reduce.goose

```goose
sum_into(dst&, src, axes, keepdims)
mean_into(dst&, src, axes, keepdims)
max_into(dst&, src, axes, keepdims)
min_into(dst&, src, axes, keepdims)

sum_all(v)  max_all(v)  min_all(v)  mean_all(v)  argmax_all(v) -> i64
sum_axis_into(dst&, src, axis)   mean_axis_into(dst&, src, axis)   // keepdims=false
```

`axes` is a slice, so one call can reduce several axes; `axes.len == 0` reduces
everything. Destination shape:

| case | `keepdims == false` | `keepdims == true` |
|---|---|---|
| some axes reduced | rank `src.rank - axes.len`, kept axes in order | rank `src.rank`, reduced axes are 1 |
| every axis reduced | rank 1, one element | rank `src.rank`, every axis 1 |

```goose
// A row sum that can be divided straight back into x.
var ax: i64[1] = [1];
sum_into(rowsum, x, ax[..], true);   // (n, d) -> (n, 1)
div_into(dst, x, rowsum);            // broadcast not needed
```

Costs: `sum` and `mean` make one pass over the source; `max` and `min` make two
(one to seed each destination from the first element of its region, which avoids
needing a "smallest value" for a generic `T`). `mean` divides by the product of
the reduced sizes; for an integer `T` that is integer division.

`max_all` and `min_all` abort on an empty view. `argmax_all` returns the logical
row-major index of the first maximum.

NaN handling: `max`/`min` use `>` and `<`, so a NaN is ignored rather than
propagated. If a region is all NaN, the result is the seeded first element.

## matmul.goose

| function | shapes | notes |
|---|---|---|
| `matmul_into(dst&, a, b)` | `(m,k) @ (k,n) -> (m,n)` | four output columns in flight when the destination row and `b`'s row are unit-stride |
| `matmul_transb_into(dst&, a, b)` | `(m,k) @ (n,k)^T -> (m,n)` | the GGUF `(out, in)` layout; one `dot_k` per output element when both rows are unit-stride |
| `bmm_into(dst&, a, b)` | `(batch,m,k) @ (batch,k,n) -> (batch,m,n)` | one `matmul_into` per layer; a layer contiguous inside the batch reaches the flat kernel |
| `bmm_transb_into(dst&, a, b)` | `(batch,m,k) @ (batch,n,k)^T -> (batch,m,n)` | the projection shape; one `dot_k` per output element per layer |
| `linear_into(dst&, x, w, bias)` | `(m,k) @ (n,k)^T + bias(n) -> (m,n)` | one pass; `dot_k` then one add, so it equals `matmul_transb_into` plus a broadcast add bit for bit |
| `can_matmul(a, b)` | predicate for the `matmul_into` shapes | |

`bmm_into` has no flat-dot shortcut of its own: in a `(batch,k,n)` operand the
`k` axis is the middle one, so its stride is `n`, not 1. Delegating each layer
to `matmul_into` is what gives a contiguous batch the flat kernel anyway.
`bmm_transb_into` is 1.6-2.4x faster on the same shapes because every output
element becomes one contiguous dot product over `k` instead of a walked sum.

`linear_into` fuses the bias, so it saves one pass over `m x n` and nothing else:
measured 6% at 256 cubed, 1% at 512, and 2% *slower* at `m = 1`, where the
per-column `dot_k` gives up the four-column unrolling `matmul_transb` uses. It is
there for the call-site clarity and for the bit-identical guarantee, not as a
performance win.

## mt -- the thread pool

A module of the same package, `import tensor.mt;`, with the same two products and
the same contract. It is a separate module rather than part of `tensor` because a
Goose program holding a `thread_fn` that uses a queue cannot be run by `goose
run` -- TinyCC cannot place thread-local storage -- and that would take the
edit-run loop away from every user of `tensor`, including its own tests. A
program that imports `tensor.mt` is a program that builds with `goose build`.

| function | notes |
|---|---|
| `matmul_into(dst&, a, b)` | same as `tensor::matmul_into`; serial fallback when the pool cannot help |
| `matmul_transb_into(dst&, a, b)` | same as `tensor::matmul_transb_into` |
| `set_threads(n)` | `0` (default) asks the machine; capped at 16, and at 8 for auto |
| `num_threads()` | the count a call would use, before the shape caps it |
| `threaded_calls()` | calls that actually took the pool, for tests and for callers who want to check |
| `reset_threaded_calls()` | |

The fallback is total, not partial: a non-contiguous view, a shape below
`MIN_WORK` multiply-adds, a product that moves more bytes than it can amortise
(`worth_it` requires two multiply-adds per byte), or a pool of one all hand the
call to the serial operator, which validates and runs exactly as it would have.
Results are bit-identical to the serial path either way: a block is the same
kernel over the same `k` order, only its origin moves. `tests/mt_test.goose`
compares with `==`, not a tolerance.

One call at a time. The queues are one per type for the whole process, so two
threads calling these concurrently would mix their operands. Nothing in the
package is thread-safe, and Goose has no locks to make it so.

## linalg.goose

```goose
softmax_axis_into(dst&, src, axis)
softmax_into(dst&, src)              // last axis
```

Per region (all other coordinates fixed): max for stability, `exp` into the
destination while summing, then normalise. Three passes over the region, one
scalar of state, no temporary buffer. `dst` must not alias `src`. An empty axis
aborts.

## half.goose

f16 as a storage format, f32 as the compute type.

```goose
half_to_f32(h: u16) -> f32              // the reference, in Goose
f32_to_half(x: f32) -> u16              // nearest, ties to even

half_decode_into(dst&, src)             // f32 <- u16
half_encode_into(dst&, src)             // u16 <- f32
half_dot(a, b) -> f32                   // halves, accumulated in f32
half_matmul_transb_into(dst&, a, b)     // (m,n) f32 = (m,k) f32 @ (n,k)^T halves
```

A half is not an element type. `View<T>` would need `T = f16`, Goose has no f16,
and `as` converts numerically rather than reinterpreting bits -- so there is no
way to read a `u16` as a float in Goose at all. Storage is therefore `View<u16>`,
which keeps shape, stride, broadcast and transpose, and every operator that
touches halves converts to f32 and accumulates in f32. This is the same trade
ggml makes with `ggml_fp16_t`: a half adder would be slower *and* less accurate
than converting.

`half_matmul_transb_into` takes `(n, k)` halves, the GGUF weight layout, and
makes no decoded copy of the weights -- which is the point of storing them as
halves.

The two operators take the C conversion (`_Float16`, one `fcvt`); `half_to_f32`
and `f32_to_half` are the same conversion written in Goose, and are what a target
without a C compiler should call. All three agree bit for bit and are checked
against numpy's `float16` over every one of the 65536 patterns; see
[xval.md](xval.md).

`goose run` builds with TinyCC, which has no `_Float16`; the C falls back to the
same conversion in integer arithmetic, correct and about 5x slower. Build with
`goose build` for speed.

## buffer.goose

```goose
struct Buffer<T> { shape: i64[4], strides: i64[4], rank: i64, data: T[>..] }

buffer<T>()                  // an empty buffer; `data` must be the last field
reserve(b&, dims)            // size the storage, keep it when the count matches
view(b&) -> View<T>          // borrow it
zeros(b&, dims)              // reserve + fill 0
filled(b&, dims, value)      // reserve + fill value
buffer_numel(b&) -> i64      // b.data.len
```

A `Buffer` may be returned from a function and nested inside another struct
(spike 09 and 10 verify both). Pass it by reference when the callee is meant to
grow the caller's storage, which is also how a loop reuses one allocation:

```goose
var w = tensor::buffer<f32>();
tensor::zeros(w, [128, 64]);
var wv = tensor::view(w);
```

Do not hold a view across `reserve`: growing a borrowed buffer is rejected by the
compiler, which is the point.

## Error catalog

Every message starts with `tensor:` and the operation name. The list of
conditions, by operation:

| message fragment | operation | cause |
|---|---|---|
| `rank must be 1..4` | `contiguous`, `reserve` | shape with 0 or >4 axes |
| `buffer holds N elements, shape needs M` | `contiguous` | length mismatch |
| `shapes must match exactly; call broadcast_to first` | binary ops | different shapes |
| `the view must be contiguous; copy it first` | `reshape`, `flatten` | strided source |
| `axis N out of range` | `narrow`, `permute`, `squeeze`, reductions, `softmax` | bad axis |
| `inner dimensions differ, K against M` | matmul family | shape mismatch |
| `destination is AxB, needs MxN` | matmul family | wrong output shape |
| `the destination needs N elements on axis A` | `concat_into` | wrong output width |
| `empty view` / `empty source` / `empty axis` | reductions, `softmax` | no elements |
| `low bound is above the high bound` | `clamp_into` | `lo > hi` |

## Adding an operator

1. Add the `*_k` entry and a generic `checkfree *_run` to `kernels.goose`. If the
   operator is hot enough to be worth it, add an f32/f64 overload in
   `vecops.goose` and a kernel in `include/simd.h`, with the same summation tree
   as the fallback (and no FMA).
2. Add the operator to `ops.goose` (or the right module) with the three paths:
   all-contiguous, unit-stride run, strided reference.
3. Validate every precondition **before** writing to `dst`.
4. Add a check to `tests/tensor_test.goose` for each element type the operator
   instantiates, including a strided and a broadcast operand.
5. Run `sh tests/run.sh` (unit checks, the C kernels, both dispatch paths, and
   `xval`), then `sh bench/run.sh` for numbers -- never `goose run`.
6. Document it here, with its precondition and its cost.
