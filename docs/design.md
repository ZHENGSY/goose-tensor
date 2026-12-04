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

A future `Buffer<T>` owner (a struct with one `T[>..]` and a shape) can be added
as a separate convenience type without changing the operators; it would expose
`view(buf)` and the same `*_into` calls.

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
    for i in n { dst.data[i] = a.data[i] + b.data[i]; }
} else {
    for i in n {
        dst.data[at_linear(dst, i)] = a.data[at_linear(a, i)] + b.data[at_linear(b, i)];
    }
}
```

For a contiguous view, the logical linear index equals the physical offset, so
the fast path is a plain array loop. The general path pays an `O(rank)`
division per element (rank ≤ 4). A later kernel layer can replace the fast path
with `simd fn` or a C `extern fn` without changing the API; the general path
stays as the reference.

`is_contiguous` is itself `O(rank)`: it walks the strides from the last axis and
checks `strides[k] == running_product`.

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

- **Multi-axis / `keepdims` reductions.** `sum_axis_into` removes one axis and
  does not retain a size-1 axis. The LayerNorm pattern needs `keepdims`; it is
  the next reduction feature.
- **Negative strides.** They complicate bounds checks (an offset can run
  backwards) and are not needed for transpose or broadcast.
- **Arbitrary axis permutation.** `transpose` swaps the last two axes.
- **f16/bf16 and dtype promotion.** `T` is the buffer's element type; mixed
  arithmetic is not implicit.
- **SIMD / C kernel seam.** The next performance step, and the place where an
  `extern fn` with the same flat-slice signature would go.
- **A C ABI.** A host binding should wrap views, not the view layer itself.

## 8. Verification

`tests/tensor_test.goose` exercises f32, f64 and i32. The three element types
are not redundant: Goose checks a generic body at each instantiation, so a
function that compiles for `f32` can still fail for `i32` (or the reverse).
Current state: 29 checks, 0 failures, plus a typecheck and a runnable example.

The spike files are kept in `spike/` as evidence. `spike/02` is expected to
fail; it is the record of the constraint that shaped the design.
