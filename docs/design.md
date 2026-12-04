# Design notes

This records the decisions behind `goose-tensor` and the compiler facts they
rest on. The goal was a general tensor layer, not the f32 inference tensor of
AIinGoose: caller-owned storage, borrowed views, operators that never allocate.

## 1. The constraint that changed the design

The reference design proposed `Tensor<T, [N]>` with the rank and shape in the
type, plus `fn matmul<T, [M], [N], [K]>`. Goose rejects both:

```
$ goose check spike/02_length_param.goose
spike/02_length_param.goose:4: error: array size N names a type parameter, not a constant
fn f<N>(a: i64[N]) -> i64 {
               ^
```

The language reference states the rule directly: a type parameter is always a
type, never a size. Therefore:

- the rank cannot be a type parameter;
- `[M]`, `[N]`, `[K]` cannot be type parameters, so a matmul cannot be
  specialized on compile-time dimensions;
- the only generic parameter is the element type `T`.

The design becomes `View<T>` with run-time `shape` and `strides`, bounded by
`MAX_RANK = 4`. This costs a small amount of metadata per view and prevents
compile-time loop unrolling from shape constants. It does not prevent the
compiler from vectorizing a contiguous loop, because that loop's bounds are
still run-time values the C compiler can handle.

## 2. Why a slice field, not a reference field

Goose has two ways to borrow: a reference (`T&`, possibly narrow and
pool-relative) and a slice (`T[:]`, a `{data, len}` value). A view needs a
pointer plus a length anyway, and a slice is exactly that pair.

Three facts were verified before committing to this:

1. A slice can be a struct field (`spike/03_slice_view.goose`).
2. A view containing a slice can be returned from the function that built it and
   passed to another function (`spike/03`).
3. Several views can borrow the same buffer when the borrows are read-only, and
   one writable view writes through to the buffer (`spike/04`, `spike/05`).

The reference design suggested `&T[]` and worried that a relative reference
might dangle. A slice avoids the question: it is a fat reference with a length,
the compiler tracks its lifetime, and it needs no pool. The cost is that a view
is 16 bytes of header on a 64-bit target, plus the shape/strides arrays.

`T&<u32 in pool>` was not used: it is a narrow reference tied to a named global
pool, which would make the library depend on the caller's pool layout. A slice
keeps the library independent of where the storage lives.

## 3. Operators never allocate

The reference design made destination-passing the default but kept an allocating
wrapper (`add(a, b)` building a destination). This library drops the wrapper
entirely:

- there is no `empty()`, `zeros()` or `clone()`;
- every operator is `*_into(dst, ...)`;
- `dst` is a `View<T>&` the caller constructed over its own buffer.

Reasons:

1. Goose has no heap; an allocating wrapper would have to grow a `T[>..]` owned
   by the view, which contradicts "the library owns nothing".
2. A growable may be borrowed only through a named variable, so the wrapper's
   return value could not be passed directly to another operator anyway.
3. The caller already knows the shapes in an inference or simulation loop, and
   reusing one buffer is the point.

A `Buffer<T>` owner (a struct with one `T[>..]` and a shape) is the convenience
type this design anticipated; it was added in v0.2 as a separate module without
changing any operator (§11). It exposes `view(buf)` and the same `*_into` calls.

## 4. Broadcasting is a view, not an operator feature

The reference design split broadcasting out of elementwise operators, which this
library follows:

```goose
let b = broadcast_to(bias_view, [rows, cols]);   // stride 0 on the new axis
add_into(dst, x, b);
```

`add_into` requires exactly equal shapes. Keeping the two separate means:

- the contiguous path is a flat `for i in n` loop, no per-element shape checks;
- a strided or broadcast operand takes the general path, which computes one
  coordinate per element;
- the broadcast rule (align from the tail, size-1 broadcasts, missing leading
  axes are 1) lives in one function, not in four arithmetic operators.

The cost is one extra call at the call site. The benefit is that a broadcast bug
has one place to live.

## 5. The contiguous fast path

`add_into` and friends branch once:

```goose
if is_contiguous(dst) && is_contiguous(a) && is_contiguous(b) {
    add_k(flat(dst, n), flat(a, n), flat(b, n));
} else {
    // unit-stride runs, then a strided reference loop -- see §9
}
```

For a contiguous view, the logical linear index equals the physical offset, so
the fast path is a plain array loop, handed to a `checkfree` kernel so the loop
carries no bounds check. The general path pays a multiply and two bounds checks
per element (rank ≤ 4). §9 explains the middle path that keeps broadcast shapes
on the kernel.

`is_contiguous` is itself `O(rank)`: it walks the strides from the last axis and
checks `strides[k] == running_product`, ignoring size-1 axes whose stride cannot
be observed.

## 6. Matmul and the weight layout

`matmul_into` indexes both operands through strides:

```goose
s += a.data[i * a.strides[0] + p * a.strides[1]]
   * b.data[p * b.strides[0] + j * b.strides[1]];
```

This makes `matmul_transb_into(dst, a, w)` a two-line wrapper:

```goose
let wt = transpose(w);
matmul_into(dst, a, wt);
```

No `B^T` buffer, no special kernel. For a GGUF `(out, in)` weight, `w` is
`(n, k)` and `transpose(w)` is `(k, n)`, so `x (m,k) @ w^T (k,n)` is the
projection. This is the concrete payoff of building the view layer before the
kernels.

## 7. What is deliberately missing

- **Negative strides.** They complicate bounds checks (an offset can run
  backwards) and are not needed for transpose or broadcast.
- **Arbitrary axis permutation beyond `permute`.** `permute` takes a full order,
  so a general permutation is a view; there is no axis-reversal or roll.
- **f16/bf16 and dtype promotion.** `T` is the buffer's element type; mixed
  arithmetic is not implicit.
- **Threads and a BLAS backend.** `kernels.goose` is the seam. Until one exists,
  the matmul rates in §13 are the honest numbers.
- **A C ABI.** A host binding should wrap views, not the view layer itself.

## 8. Verification

`tests/tensor_test.goose` exercises f32, f64 and i32. The three element types are
not redundant: Goose checks a generic body at each instantiation, so a function
that compiles for `f32` can still fail for `i32`.

Current state: 108 checks, 0 failures, plus a typecheck and a runnable example
(`sh tests/run.sh`). Each operator is covered on its contiguous path, on a
strided or broadcast operand, and — where it has one — on the run path.

Aborts cannot be tested in-process, since a violated precondition kills the
process. The `can_*` predicates are tested directly; the aborting paths are
reviewed and their messages are catalogued in
[api.md](api.md#error-catalog).

The spike files are kept in `spike/` as evidence. `spike/02` is expected to
fail; it is the record of the constraint that shaped the design.

## 9. The run split

The first version of every elementwise operator had two paths: fully contiguous,
or a strided reference loop that called `at_linear` per element. The benchmark
showed the cost immediately:

```
add       1048576 x 20   8.0 GB/s      (contiguous)
add bcast 1024x1024 x 5  0.16 GB/s     (a bias broadcast)
```

A bias add is the most common operation in an inference loop, and it was 50x
slower than the flat path. `at_linear` performs one division and one modulo per
axis — six integer divisions per element at rank 2, each around 20 cycles, plus
six bounds checks.

The fix is the middle path. The last axis is treated as a run: the outer axes are
walked once per run with an odometer (`run_base`), and each run is handed to the
same flat kernel when its strides are unit. For a bias broadcast, `b` has shape
`(cols)` broadcast to `(rows, cols)`, so its strides are `[0, 1]`: every run is
unit-stride on all three views and the kernel does the whole row.

```
add bcast 1024x1024 x 5  7.8 GB/s      (after)
```

Three cases per operator, in order: unit-stride run (flat kernel), a 0 stride on
the last axis (scalar kernel), otherwise the strided loop. The branch is taken
once per run, not per element.

The duplication this introduces is real: each operator states the same three-way
split. Goose cannot factor it out, because a function value is compile-time only
("function value types are compile-time only and cannot be stored" — the compiler
rejects passing `fn addop<T>` as a parameter), so there is no callback to share
the walk. An enum-and-switch design would move the branch into the inner loop,
which defeats the vectorizer. The duplication is accepted, and it is mechanical:
`run_base` holds the only non-obvious part.

`matmul_into` got the same treatment independently. A rank-1 update formulation
(accumulate into `dst` over `p`) measured 0.62 GFLOP/s because it touches the
destination `k` times; the dot formulation keeps the accumulator in a register
and measured 0.46. Four output columns in flight — one `a` value feeding four
accumulators, four neighbouring `b` loads sharing a cache line — measured 1.10.
That is the version shipped, with a tail loop for `n % 4`.

## 10. Kernel qualifiers, and what they cost

`checkfree` is a compiler-checked promise: the program is rejected if any bounds
check survives in the body. This is why kernels take `T[:]` rather than views — a
slice carries the length the promise needs.

It is also stricter than it looks. The first `dot_k` unrolled four accumulators
under the loop condition `i < n - n % 4`, and the compiler refused:

```
error: checkfree fn tensor::dot_k keeps a bounds check:
       nothing shows (i + 1) < a.len
```

`checkfree` proves only from facts it can see, and `i < n - n % 4` does not
imply `i + 3 < n` to its prover. Rewriting the condition as `i + 3 < n` states
the fact directly and the same body compiles. The lesson generalizes: in a
`checkfree` function, write the loop condition as the bound the body needs.

`simd` builds one copy per instruction-set level. It is applied to elementwise
kernels and withheld from reductions: `simd` lets the backend use FMA where the
target has it, and FMA changes the low bits of a sum. A reduction result should
not depend on which CPU it ran on, while `a * b` alone has nothing to contract.

Reproducibility in practice: `dot_k` uses four accumulators in a fixed tree, so
its summation order depends on the length, not on the data or the platform. It is
not bit-identical to `sum_all`, which sums sequentially, and `matmul_into` is not
bit-identical to `matmul_transb_into`. All three are deterministic run to run.

## 11. Buffer\<T\>

`View<T>` borrows storage the caller declared, which forces a compile-time length
at the call site. `Buffer<T>` removes that: a struct whose last field is a
growable, plus the shape that goes with it.

```goose
struct Buffer<T> { shape: i64[4], strides: i64[4], rank: i64, data: T[>..] }
```

Three facts were verified first (`spike/07`, `spike/08`): a generic struct may
own a growable in its last field; `resize(n, fill)` grows and shrinks it; and a
view built from `b.data[..]` escapes the function that built it and writes
through to the buffer.

`spike/07` also caught an API detail: `resize(n)` without a fill aborts with
"resize growth requires a fill value", because Goose never exposes an
uninitialised slot. `reserve` therefore resizes with `default<T>()`, and `zeros`
and `filled` exist because "reserve then fill" is what a caller almost always
means.

A `Buffer` cannot be returned from a function or copied: a growable may only be
borrowed through a named variable. That is a constraint on the caller, not a
defect, and it is why the type is documented as "declare it where it lives".

## 12. The error model

Goose has no exceptions and no error return values. The library therefore aborts
on a violated precondition, with a message that names the operation and, where
useful, the numbers involved:

```
tensor: matmul: inner dimensions differ, 3 against 2
tensor: narrow: [1, 4) is outside axis 1 of size 3
```

This is the same trade as an out-of-range slice: a shape bug is a programmer
error, and continuing with a half-written destination would be worse. It also
keeps the hot loops free of status propagation.

For shapes that arrive from a file or a peer, the library exposes predicates —
`can_broadcast_to`, `can_matmul` — so a caller can validate before calling. Every
operator validates all of its preconditions *before* it writes to `dst`; the
earlier AIinGoose review found a `linear_into` that wrote first and checked the
bias afterwards, leaving a half-built destination, and this package is written not
to repeat it.

## 13. Measurements

`goose run bench/tensor_bench.goose`, Apple M3 Pro, `goose v2026.4`, default
build, single thread:

| path | shape | result |
|---|---|---|
| `add_into`, contiguous | 1M f32 × 20 | 7.3–8.1 GB/s |
| `add_into`, broadcast bias | 1024×1024 × 5 | 7.7–8.2 GB/s |
| `matmul_transb_into` | 256³ × 5 | 1.42–1.46 GFLOP/s |
| `matmul_into` (four columns) | 256³ × 5 | 1.09–1.11 GFLOP/s |
| `matmul_into` (plain dot) | 256³ × 5 | 0.46 GFLOP/s |
| `matmul_into` (rank-1 update) | 256³ × 5 | 0.62 GFLOP/s |
| `softmax_into` | 256×256 × 10 | 0.75–0.76 GB/s |

Ranges are across repeated runs on the same machine.

The elementwise rates are memory-bound and near what one core can stream. The
matmul rate is compute-bound and scalar: about 0.4 flops per cycle at 3.5 GHz,
which is what a bounds-checked generic loop without FMA or SIMD achieves. That is
the gap a C/BLAS kernel backend would close, and the reason `kernels.goose` is a
separate file with `checkfree` signatures rather than loops inlined in `ops`.
