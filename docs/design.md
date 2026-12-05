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

It is no longer the only path. `matmul_transb_into` has a flat kernel for the
fully contiguous case and a `dot_k` path when both rows are unit-stride, and
`transpose` + `matmul_into` is the fallback when neither holds. The view layer is
what makes the fallback correct; the two fast paths are what make a projection
competitive, and they are why `bmm_transb_into` is 1.6-2.4x `bmm_into`.

## 7. What is deliberately missing

- **Negative strides.** They complicate bounds checks (an offset can run
  backwards) and are not needed for transpose or broadcast.
- **Arbitrary axis permutation beyond `permute`.** `permute` takes a full order,
  so a general permutation is a view; there is no axis-reversal or roll.
- **bf16, and dtype promotion.** f16 arrived later as a *storage* type (§14):
  `T` is still the buffer's element type, and mixed arithmetic is still not
  implicit.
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

`simd` builds one copy per instruction-set level, and the kernels no longer use
it. What it vectorises is the loop vectoriser, so it helps a map and not a
reduction; and outside x86-64 + clang the backend emits no per-ISA copies at all
(`GS_SIMD` is 0). The explicit kernels in `include/simd.h` replace it, and §15
records what that cost and bought. The reason reductions are the hard case is
still FMA: it changes the low bits of a sum, and a reduction result should not
depend on which CPU it ran on.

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

`sh bench/run.sh` builds with clang, runs each case five times and keeps the
best, and prints the same cases from NumPy beside it. Apple M3 Pro,
`goose v2026.4`, single thread, `-O2`:

| path | shape | goose | numpy | ratio |
|---|---|---|---|---|
| `add_into`, contiguous | 1M f32 × 20 | 112.7 GB/s | 119.1 GB/s | 0.95x |
| `add_into`, broadcast bias | 1024×1024 × 5 | 108.7 GB/s | 101.9 GB/s | 1.07x |
| `sum_into`, last axis | 1024×1024 × 10 | 22.7 GB/s | 33.3 GB/s | 0.68x |
| `dot` | 1M f32 × 20 | 42.8 GB/s | 634.7 GB/s | 0.07x |
| `softmax_into` (5 passes) | 256×256 × 10 | 11.2 GB/s | 11.2 GB/s | 1.01x |
| `matmul_transb_into` | 256³ × 5 | 18.9 GFLOP/s | 1110 GFLOP/s | 0.02x |
| `matmul_into` | 256³ × 5 | 9.2 GFLOP/s | 1270 GFLOP/s | 0.01x |
| `half_decode_into` | 1M × 20 | 123.0 GB/s | 122.4 GB/s | 1.01x |
| `half_dot` | 1M × 20 | 24.7 GB/s | 3.1 GB/s | 7.9x |
| `half_matmul_transb_into` | 256³ × 5 | 10.3 GFLOP/s | 1092 GFLOP/s | 0.01x |

### Read the build, not the run

These numbers are an order of magnitude higher than the ones this document
carried before v0.4.0, and nothing about the code changed to get there. `goose
run` compiles the program in process with TinyCC, which does not vectorise; the
same contiguous `add` measures 4.3 GB/s there against 112 from a clang build.
Every earlier measurement in this file was taken the wrong way. `bench/run.sh`
now uses `goose build` and says so in its first paragraph, because a benchmark
has to measure the code a user ships.

The lesson generalises: `goose run` is for correctness, `goose build` is for
performance, and a number without the build mode beside it means nothing.

### Where the remaining gaps are

The elementwise rows are at parity with NumPy, which is where a single core
should be: `add` moves 12 bytes per element and both implementations saturate
the same bandwidth.

`dot` is 15x down because NumPy's is BLAS `sdot`, and Apple's BLAS on an M-series
core dispatches to AMX. `matmul` is the same story, more so: Accelerate reaches
1.3 TFLOP/s on a single core through the matrix coprocessor, which a NEON loop
cannot address. Against the NEON FMA peak instead -- four lanes, two flops, about
3.5 GHz, so ~28 GFLOP/s -- `matmul_transb_into` is at 63% and `matmul_into` at
33%. The gap between those two is the layout: `b` stored `(k, n)` is read down
its columns, and each cache line then yields 16 useful bytes instead of 64.

`sum_into` at 0.68x is the one row that is neither at parity nor explained by a
coprocessor. The four-accumulator split removed the dependency chain (6.0 ->
22.7 GB/s) but the rows are 4 KB, and the per-row call and slice are still
visible at that length.

`half_dot` at 7.9x the other way is not a win worth bragging about: NumPy has no
BLAS path for `float16`, so it decodes and multiplies in a generic loop.

### What a C backend would and would not buy

That estimate is worth stating because it shaped the design. `kernels.goose` was
written as a seam -- `checkfree`, flat signatures, no views -- on the assumption
that a hand-written vector kernel would be several times faster. It is not:
clang vectorises the same loops to within noise of a hand-written NEON version
(`add` 112 vs 112), and bounds checks were never the problem (5% on `add`, and
`--no-bce` is *slower* on matmul, because it also removes the checks that let the
vectoriser assume alignment). The kernel layer is still worth having for the
replaceability, but not for a performance multiplier it does not have.

The one place C does pay is f16: a `_Float16` conversion is one `fcvt`, and
Goose has no way to express it. See section 14.

## 14. f16 as a storage type

A half cannot be an element type here, and the reason is not laziness.

`View<T>` is generic, and a half would need `T = f16`. Goose has no f16, and
`as` is a numeric conversion, so there is no way to reinterpret the bits of a
`u16` as a float. A generic operator over a half would have to convert every
element on every access anyway, which is exactly the cost of not having the type.

So a half is *storage*: the weights live in `View<u16>` -- the same shape and
stride machinery, two bytes per element, broadcast and transpose included -- and
the operators that touch them convert to f32 and accumulate in f32. This is what
ggml does with `ggml_fp16_t` and llama.cpp with its quantised blocks, for the
same reason: a half adder would be slower and less accurate than converting.

Three implementations of the conversion exist, and that is deliberate:

| where | what | when |
|---|---|---|
| `half.h`, `_Float16` | one `fcvt` per element | `goose build`, clang or gcc |
| `half.h`, integer fallback | shift and rebias, exact | TinyCC, or `-DTS_FORCE_SOFT` |
| `half.goose` | the same, in Goose | the reference, and no C compiler |

`xval/half.py` compares all three against numpy's `float16` over all 65536 half
patterns in the decode direction and 40k values in the encode direction, bit for
bit, NaN compared as a class. They agree, so "faster" cannot quietly mean
"different".

### What went wrong on the way, twice

Both of these are worth recording because both were silent.

**The preprocessor condition selected the slow path on every build.** The guard
was `!defined(__SIZEOF_FLOAT16__)`, which clang does not define -- it defines
`__FLT16_MANT_DIG__` and the other limits. So every build took the software
fallback, correctly and at 10 GB/s, while the `_Float16` branch sat unexecuted
and untested. The cross-validation passed the whole time, because the software
path is right. A feature branch behind a preprocessor condition is only tested
when the condition is right; there is no other way to notice.

**`goose run` would have converted wrongly and said nothing.** TinyCC has no
`_Float16`; it does not reject the token, it treats the union member as something
else and returns the bit pattern. The first version relied on `#error` to catch
that, which made every program importing the package fail to build under `goose
run`, f16 or not. The integer fallback is the fix: correct everywhere, 5x slower
where there is no `fcvt`, and selected at compile time rather than guessed at
runtime.

### What f16 costs and buys

`half_matmul_transb_into` runs at 10.3 GFLOP/s against 18.9 for the f32 form: the
weights are half the bytes, but every one of them needs a conversion before it
can multiply, and a conversion costs more than the multiply it feeds. So f16
weights are a *bandwidth* trade, not a compute one -- worth it when the weights
do not fit in cache and the product is memory-bound, a loss when they do. The
honest summary is that this layer removes the *storage* cost of f16 and not the
*arithmetic* cost, which is the right half of the problem for a library that
cannot allocate a decoded copy of the weights.

## 15. The vector layer

### What `simd` actually did

The qualifier was read as "this function is vectorised". It is not. It makes the
backend emit one copy of the *body* per instruction-set level, and the body is
still the scalar C that Goose generates; what makes any of it fast is the C
compiler's loop vectoriser seeing a `target("avx2")` attribute. Two consequences
follow, and both were measured rather than assumed:

- **On arm64 there is no copy at all.** `GS_SIMD` is defined to 0 unless the
  target is x86-64 and the compiler is clang, so the qualifier is a no-op there
  and NEON came from the vectoriser alone.
- **A reduction is out of reach.** The vectoriser may not reassociate a sum, and
  `dot_k`'s four accumulators are written as four scalar chains; clang keeps
  them scalar. The elementwise map was 112 GB/s, and the reduction paths were
  what the scalar loop gave.

So the kernels are written out: `include/simd.h`, included through
`c_headers`, with `vecops.goose` as the seam.

### Three implementations, one tree

| target | elementwise | reduction | selected by |
|---|---|---|---|
| x86-64 | SSE2 (4×f32, 2×f64), AVX2 (8/4) | SSE2 width | `ts_x86_level()`, cpuid once |
| arm64 | NEON (4/2) | NEON width | compile time, always |
| TinyCC, other | plain C | plain C | `__TINYC__`, or neither arch |

AVX2 is not used for reductions on purpose. Eight lanes would be a different
summation tree from the scalar four, and then a `sum` would depend on the CPU.
The elementwise kernels can use the full width because a map has no order to
preserve; `matmul_flat` can too, because it vectorises across output columns and
each lane still sums over `k` in order.

`matmul_transb` is the projection an inference loop runs, and it is four output
columns in flight with four lanes over `k` inside each. Per column that is
exactly `dot`'s tree, so a row of the result is bit-identical to calling `dot` on
the same two rows -- which is what `tests/simd_check.c` asserts.

### The FMA that crept back in

`axpy` disagreed with its own scalar reference in the last bit on arm64, and the
cause was not the tree. clang's default is `-ffp-contract=on`, and it fused

```
vaddq_f32(d, vmulq_f32(x, a))     ->     vfmaq_f32(d, x, a)
```

even though the two intrinsics are on separate statements. Once they are
intrinsics in one basic block, "written as two statements" is not a barrier. The
fix is a file-scope `#pragma clang fp contract(off)` in `simd.h`; the disassembly
of the test now has zero `fmadd`/`vfma` instructions, and the C test compares
with `memcmp` rather than a tolerance because of it.

This is the trade the layer makes: no FMA on the reduction paths, so a sum is
the same bits on SSE2, AVX2 and NEON, at roughly half the peak FLOPs. On this
machine the `matmul_transb` kernel runs at 82% of the 4-lane non-FMA peak
(28 GFLOP/s), which is the number to read; an FMA version would be faster and
would answer differently on a CPU without it.

### What it moved

Apple M3 Pro, single thread, `goose build`, best of five, before → after:

| case | v0.4 | v0.5 | |
|---|---|---|---|
| `add_into`, 1M | 112.7 GB/s | 120.4 GB/s | now at memory bandwidth |
| `add_into`, broadcast | 108.7 | 123.8 | |
| `sum_into`, last axis | 22.7 | 32.2 | 0.68x → 0.98x of NumPy |
| `dot`, 1M | 42.8 | 46.5 | bandwidth-bound |
| `matmul_into`, 256³ | 9.2 GFLOP/s | 14.4 | 51% of the non-FMA peak |
| `matmul_transb_into`, 256³ | 18.9 | 23.4 | 82% |
| `softmax_into` | 11.2 | 11.4 | unchanged: `exp` is scalar |

`softmax` is left out on purpose. Two of its three passes are a max and a sum
that could vectorise, but the middle one is `exp`, which has no vector
instruction; the measurable gain was inside the noise, and vectorising the sum
would have changed its tree for nothing.

### How the x86 path is tested without an Intel machine

Rosetta runs x86-64 code on this Mac, so `tests/run.sh` cross-compiles the C
check to `x86_64-apple-macos11` and runs it: once as built (the SSE2 baseline,
since Rosetta does not advertise AVX2 in cpuid), and once with
`-DTS_FORCE_AVX2`, which makes `ts_x86_level` return 1 regardless. Both runs
compare every kernel with the scalar loops by `memcmp`, and both say
`all bit-identical`. That covers the wide kernels' arithmetic; what it cannot
cover is how fast they are on real Intel silicon, and no number in this
repository claims to. `objdump` over the same binary shows the `ymm` forms and
zero `vfmadd`/`vfmsub`, which is the other half of the claim.

The AVX2 elementwise kernels are a separate expansion from the SSE2 ones, not a
template over the width, so "the SSE2 one is right" would not have implied "the
AVX2 one is right". That is why the forced run exists rather than a note saying
the two are obviously equivalent.

### Not done, and why

- **AVX-512.** A wider elementwise kernel is a copy of the AVX2 one, but the
  reduction tree cannot widen without breaking the reproducibility rule, and the
  CPUs that have it downclock under sustained wide work. AVX2 is the useful
  target on Intel today.
- **FMA.** Above: it is a switch that trades a bit of reproducibility for about
  2x on the reduction paths. A `-DTS_SIMD_FMA` build is the obvious next step if
  a caller would rather have it; it is not on by default because the library's
  promise is that a sum does not depend on the machine.
- **Threads.** `matmul_transb` is embarrassingly parallel over rows, and eight
  cores would put it past 100 GFLOP/s. That is a different change: Goose's
  `thread_fn` needs `goose build`, and the library currently has no policy for
  how many workers a caller wants.
- **A blocked `matmul_flat`.** Its 14 GFLOP/s is a memory-traffic problem (the
  right-hand matrix is re-read once per output row), not an instruction problem.
  Tiling would fix it and is not on the path an inference loop takes.

## 16. Threads

### Why it is a second package

The first version put the pool in `tensor/` and imported it from the package
entry point. `goose run tests/tensor_test.goose` then failed with

```
JIT mode does not support threads yet (TinyCC cannot place thread-local
storage in an in-memory run)
```

for a program that calls nothing threaded at all. The compiler only emits
reachable code, which is why a `thread_fn` that nobody calls is harmless -- but a
`thread_fn` that uses a queue is not: the queue is per type for the whole
process, its storage is thread-local, and the backend gives up on the program
before it knows what is reachable. A module holding one poisons `goose run` for
everything that imports it.

That is a hard constraint, not a bug to work around, and it lines up with what
the language already says: a program with threads needs `goose build`. So the
pool lives in `mt.goose`, under its own namespace, and `import tensor.mt;` is a
statement that the program builds with a real compiler. `tensor` proper keeps its
`goose run` loop, which the unit tests, the example and the xval harness all use.

### The protocol, which the language chose for us

Goose threads share no memory. A worker is a separate program with its own data
stacks and its own copy of every global, taken at spawn; the only way a value
crosses is a typed queue, and what crosses must be **flat** -- no references and
no slices at any depth. `struct Block { a: f32[], b: f32[], ... }` qualifies: a
`T[]` is variable-size but contiguous, so the message is one copy.

So there is no way to hand a worker the caller's buffer. The shape of the code
follows:

1. Split the output. Rows when `m >= n`, columns otherwise -- the axis whose
   partitioning duplicates the *smaller* operand, since every worker needs all of
   the replicated one.
2. Queue one `Block` per worker: its band of the output rows, its `a` rows, and
   either all of `b` (rows split) or its own band of `b` (columns split).
3. Spawn, then collect one `Result` per worker and scatter it into `dst`.
4. `thread_wait` each worker.

The worker builds views over its private copies and calls the package operators
-- `matmul_transb_into`, `matmul_into` -- so there is still one implementation of
each inner loop, and a block's arithmetic is the arithmetic the serial path does.
A block's origin does not enter the summation order, so the results agree bit for
bit; `tests/mt_test.goose` uses `==`. This is the same argument as §15's, one
level up: parallelism across outputs cannot change a sum over `k`.

### What it costs, and the shape that is not worth it

Crossing the boundary is a copy, and the copies do not shrink as the pool grows.
Per call:

| split | replicated | moved |
|---|---|---|
| rows | all of `b` | nt x `n`k + `m`k + `m`n |
| columns | all of `a` | nt x `m`k + `n`k + `m`n |

At 256 cubed the block floor holds the pool at four, and the call goes from
1.56 ms to 0.66 ms: 0.39 ms of arithmetic (the serial time over four) plus about
0.3 ms of copying and spawning. A round trip of eight 256 KB messages through a
queue, with the scatter, measures 0.45 ms on its own. That is why 256 cubed gains
2.2x and not 4x from four blocks -- at that size the call is half data movement.
The traffic is not an overhead a faster core would hide; it is the price of the
memory model, and it shrinks only if the same bytes go to fewer workers.

That also produces the one negative result worth recording: a single-token
projection, 1 x 4096 x 4096. It has 33 MFLOP of work and moves 200 MB to do it,
0.17 flops per byte, so it is bound by memory and the extra copies are pure
loss -- the first measurement was 4.4 GFLOP/s against the serial kernel's 12.2,
three times slower. Hence `worth_it`: at least `1<<23` multiply-adds *and* at
least two multiply-adds per byte moved. The token shape now declines the pool and
runs the serial kernel unchanged, and the benchmark prints both rows so the
decision stays visible.

The pool sizing came from measurement, not from `hardware_threads()`:

| pool | 256³ | 512³ | 1024³ |
|---|---|---|---|
| 1 (serial) | 1.56 | 16.06 | 142 |
| 2 | 1.02 | 8.72 | 76.8 |
| 4 | 0.68 | 4.77 | 41.6 |
| 6 | -- | 4.37 | 35.4 |
| 8 | -- | 4.23 | 35.5 |
| 11 | -- | -- | 37.2 |
| 16 | -- | -- | 37.2 |

(milliseconds). The dashes are the block floor: `MIN_BLOCK` gives every worker at
least 64 rows, so a 256-row product cannot form more than four blocks and a
512-row one no more than eight, whatever the request. Two effects are visible
past that: 1024 cubed gets slower beyond eight workers because the memory system
is saturated, and on a hybrid CPU the last cores are efficiency cores. So `auto`
stops at 8 and an explicit request is capped at 16, and the block floor cuts the
pool further at small sizes.

### Not done

- **A persistent pool.** Spawning eight workers costs ~0.19 ms per call. A pool
  that lives across calls would remove it, but it needs a start and a stop in the
  API, and at the sizes where the pool pays for itself that is 20-40% of a call,
  not 90%.
- **Shared-memory workers.** `thread_fn` cannot share a buffer, so this design
  copies by construction. A C-side `pthread` kernel behind `include/simd.h` would
  skip the copies and could reach the memory bandwidth limit -- but it would also
  be a second threading model in one library, and the point here was to use the
  language's.
- **A two-dimensional split.** The 1D split sends all of `b` to every worker (or
  all of `a`, when the columns are split). Splitting both axes would cut the
  replicated bytes roughly in half at 256 cubed -- 8 copies of a 256 KB operand
  become 4 copies of half of each -- which is worth ~1.4x on a call that is
  already dominated by that copy. The block message is already rectangular, so
  the change is in the split policy, not the protocol; it needs a grid choice
  that keeps both bands above MIN_BLOCK, and at 512 cubed and up the copy is
  under 10% of the call, so the win is mostly at the small end.
- **Work stealing.** The split is static and even. A block that starts late
  (a worker the scheduler ran last) is not taken over by an idle one. With 4-8
  blocks per call and 0.3-4 ms of work each, the tail is a few percent.
- **Concurrency.** The queues are per type per process, so one threaded product
  at a time. Making that safe needs a call id in every message and a worker that
  re-queues a job it does not own; Goose has no locks, and the library has no
  place to put a policy.
- **Real Intel numbers.** As with §15, everything here is measured on an M3 Pro.
  The pool's shape does not depend on the ISA, but the 8-worker knee does.

## 17. The package is the repository

A package is a directory whose entry file is `<name>.goose` at its root, and the
name is the one the root imports it by (`docs/design/packages.md` §4.1). Package
roots in repository subdirectories is a deferred feature (§11), so this is a
rule the layout has to follow rather than wait out.

Until v0.7 the entry lived at `tensor/tensor.goose`, which meant the published
repository was not a package. Importing it by ref failed the way the compiler
says it does:

```
error: the package tensor at ~/.goose/pkg/.../v0.6.1/ has no tensor.goose
```

Path imports (`../tensor`) worked, which is why every test, the benchmark, the
examples and the cross-validation harness never saw it: they all live in this
repository and reach the entry by path. The failure only appeared in the one
program this repository does not contain -- someone else's.

### One package, or two

`mt/` had the same problem from the other side. As its own package it would have
to declare `import tensor from "../tensor"`, which resolves to a *path*; a consumer
that pulls both from git declares `tensor` by ref, and "the same package from a
different source" is an error (§4.2). Two repositories would also need two tags
that agree.

So `mt` became a **module** of the package: `mt.goose` at the root, `namespace
mt`, `import tensor.mt;`. This is the arrangement §16 already argued for, minus
the second repository: the module boundary is what keeps a `thread_fn` with a
queue out of every program that does not ask for one, and `goose run` keeps
working for all of them. The cost is that `mt.goose` must import its siblings by
module name (`import views; import ops; import matmul;`) and qualify every call
into the package as `tensor::...`, because an unqualified `matmul_into` inside
`namespace mt` binds to the pool's own overload set and the compiler reports a
call cycle.

`tensor.build` gains `exclude = ["tests", "bench", "xval", "examples", "spike",
"docs"]`, so the JIT symbol table does not look for `extern fn` in directories
that hold programs rather than modules.

### Verified from outside

The first probe was a local clone:

```
$ goose run prog.goose          # import tensor from "file:///...goose-tensor@<sha>"
git@commit ok, numel 4 rank 2
```

both `goose run` and `goose build`, plus a second program with `import
tensor.mt;` that builds and reports the pool. The same probe against the old
layout is the error above.

The one that counts is against the real remote, from a directory that has
nothing to do with this repository:

```
$ cd /tmp/gitimport && goose build probe.goose -o probe
fetching the package tensor from ZHENGSY/goose-tensor@v0.7.0
built probe
$ ./probe
50.0 68.0                          # x @ w^T through the tag

$ goose build mtprobe.goose -o mtprobe && ./mtprobe
threads=8
$ goose run mtprobe.goose
JIT mode does not support threads yet (TinyCC cannot place thread-local
storage in an in-memory run); compile with -o and a C compiler instead
```

One thing the probe taught: `@<abbreviated sha>` fails with `couldn't find remote
ref`, because `git fetch` will not resolve an abbreviation from a remote. A tag
or the full 40 characters works. The README says so, because the error message
looks like a package problem and is not.

## 18. One operator, one answer

The package promises that the result does not depend on how the caller built the
view. That is easy to state and was not true.

Three operators disagreed with themselves by one ulp:

| operator | contiguous path | strided path |
|---|---|---|
| `softmax` | `x * (1/s)` — one reciprocal per region | `x / s` |
| `dot` | four accumulators, `(s0+s1)+(s2+s3)` | one accumulator |
| `sum_all` | `sum_k`'s four accumulators | one accumulator |

Measured on the softmax pair: 490 of 2048 elements differed, maximum 1.5e-8 --
one ulp near 1.0. `dot` on 1000 elements: 33461.617 against 33461.61.

**Why the tests did not see it.** Every softmax check used `near(...)`, a 5e-4
tolerance, and the strided case compared against a decimal literal rather than
against the contiguous path. A one-ulp difference is invisible to a tolerance by
construction. The `matmul` tests were stricter -- `tests/mt_test.goose` compares
threaded blocks with `==` -- which is what made the gap look like a matmul-only
property.

**The fix is to pick one tree and use it everywhere.** The contiguous path's
four-stream tree wins: it is the faster one, it is what the C kernels implement,
and `tests/simd_check.c` already proves those agree with the scalar reference.
The strided paths now sum with the same four streams, and softmax's strided
normalisation uses the same reciprocal the kernel uses. Choosing "one
accumulator everywhere" was the other option and would have halved the
throughput of every reduction to make a slow path the definition.

**The test family is the deliverable.** `path_equivalence()` in
`tests/tensor_test.goose` runs each multi-route operator -- softmax (flat,
stride-2, row-padded), `dot`, `sum_all`, `max_all`, `min_all`, `sum` over axis 0
against axis 1 of the transpose, `bmm` against `matmul`, `linear` against
`matmul_transb` plus a bias, and `exp`/`sqrt`/`tanh` on contiguous against
strided sources -- and asserts `==`. Reverting the three fixes makes three of
them fail; that was checked before the fixes were committed, because a
regression test that cannot fail is not one.

### What the family found on the way

`bmm_into` was a three-deep loop with one accumulator per output element, which
is both the slowest route and a fourth tree. It is now one `matmul_into` per
batch layer: `view_of` trims each layer to its own span, so a layer contiguous
inside the batch reaches `matmul_flat_k` and a strided one the four-column loop,
and the result is the same quantity as calling `matmul_into` by hand. Measured
3.1 -> 7.3 GFLOP/s at 8x128 cubed, 3.1 -> 14.5 at 8x256, 4.1 -> 15.6 at
32x64. `bmm_transb_into` was added for the shape a transformer actually has:
`(batch, m, k) @ (batch, n, k)^T`, where every output element is one contiguous
dot product; it runs 1.6-2.4x the untransposed form.

### The transcendentals were paying for address arithmetic

`sqrt`, `exp`, `log` and `tanh` walked `at_linear` twice per element, and
`at_linear` is an O(rank) division per axis. The comment above them said a libm
call leaves nothing for the vectoriser, which is true and was the wrong
conclusion: the vectoriser was never the cost. On a contiguous 1024x1024,
`sqrt_into` was 21x a flat `d[i] = sqrt(a[i])` loop and `exp_into` 3.8x. They now
use `relu_into`'s three-way dispatch, and both land level with NumPy (1.00x and
1.10x). The kernels are still scalar; what was removed was the address
arithmetic.

`linear_into` is the other addition. It fuses the projection's bias into the
same pass, with `dot_k`'s tree plus one add, so it equals
`matmul_transb_into` plus a broadcast add bit for bit. The measured gain is
small -- 6% at 256 cubed, 1% at 512, 2% slower at `m = 1` where the per-column
`dot_k` gives up the four-column unrolling -- and the API is the point: one call
for the most common composition in an MLP, with a numeric guarantee rather than
an approximation of one.
