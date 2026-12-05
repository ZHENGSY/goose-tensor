# Changelog

## 0.7.0

The package is the repository, and one operator now gives one answer.

A package is a directory whose entry file `<name>.goose` sits at its **root**.
This repository kept the library in `tensor/`, so the entry was at
`tensor/tensor.goose` -- a subdirectory named after the package, which reads as
correct and is not. `import tensor from "owner/repo@v0.6.1"` failed with

```
error: the package tensor at ~/.goose/pkg/.../v0.6.1/ has no tensor.goose
```

Path imports never saw it, because every test, benchmark and example in this
repository reaches the entry by path. The only program that could see it was one
this repository does not contain: someone else's.

### Breaking

- **The entry moved to the repository root.** `tensor/tensor.goose` is now
  `tensor.goose`, and every module moved beside it. A path import changes from
  `"../tensor"` to `"../.."`; a git import keeps the same package name, so
  `import tensor from "ZHENGSY/goose-tensor@v0.7.0";` is the whole declaration.
- **`mt` is a module of `tensor`, not a second package.** It was `mt/` with its
  own root, which forced it to declare `import tensor from "../tensor"` -- a
  *path*, while a consumer declares `tensor` by *ref*, and the same package from
  two sources is an error. Now it is `mt.goose` at the root, `namespace mt`,
  `import tensor.mt;`. The `goose build` requirement did not change: a program
  importing it still needs a real compiler, and still cannot be `goose run`.
  What did change is that `tensor` alone keeps `goose run` for everyone else.

### Fixed

Four operators returned different bits depending on how the caller built the
view. Not different rounding -- different results:

| operator | contiguous | strided | cause |
|---|---|---|---|
| `softmax_into` | 490 of 2048 elements differed, max 1.5e-8 | | one path divided, the other multiplied by a reciprocal |
| `dot` | 33461.617 | 33461.61 | kernel summed four streams, fallback summed one |
| `sum_all` | 289.96002 | 289.96005 | same |
| `sum_axis_into` | same as above, per axis | | same |

`near()` in the tests hid all four, because one ulp is inside any tolerance you
would choose. The fix is structural where it can be: the strided paths now use
the same four-stream tree and the same reciprocal as the kernels, so a layout
changes the address arithmetic and never the summation.

- **`sqrt_into` / `exp_into` / `log_into` / `tanh_into`** did not take the fast
  path at all: they paid `at_linear` twice per element, which is two divisions
  each. They now dispatch the way `relu_into` does -- flat kernel for a
  contiguous view, one kernel per unit-stride run, per-element loop otherwise.
  `exp` went from 3.8x slower than NumPy to 1.10x; `sqrt` from **21x** to 1.00x.
- **`bmm_into`** ran a reference loop instead of the matrix kernel: 3.1 to 7.3
  GFLOP/s at 8x128 cubed, 3.1 to 14.5 at 8x256, 4.1 to 15.6 at 32x64. It now
  delegates per layer to `matmul_into`, which is why it is bit-identical to the
  serial path by construction rather than by coincidence.
- **Four redundant `as f32` casts** in `half.goose`; `goose check` on the
  package is now warning-free.

### Added

- `bmm_transb_into`, the attention and projection shape: batched, weights as
  `(n, k)`. 1.6-2.4x the untransposed form at the shapes a transformer uses.
- `linear_into(dst, x, w, bias)`, one operator instead of two -- 6% at 256
  cubed, 1% at 512, and **2% slower at m=1**, where fusing the bias write costs
  more than it saves. Documented with that number rather than averaged out.
- `path_equivalence()` in `tests/tensor_test.goose`: 12 checks that build the
  same tensor two ways and compare bits. 131 checks became 143. It was written
  before the fixes and failed on them -- 3 FAILs against the old code -- which
  is the only reason to trust it now. It also found the `dot` and `sum_all`
  divergences, which were not in the review that prompted this.
- `docs/when-to-use.md`, and two sections in `docs/design.md`: §17 on why the
  package is the repository, §18 on one operator one answer.

### Not done, on purpose

- **CI.** `.github/workflows/ci.yml` is written -- macos-14 for native NEON plus
  Rosetta, goose pinned to v2026.4, `sh tests/run.sh` -- and is not in this tag.
  The credential that publishes this repository carries `repo` and not
  `workflow`, and GitHub refuses the push rather than dropping the file. Add it
  from a session with that scope; the workflow itself needs no edits.

- **`to_contiguous`.** `copy_into` with a contiguous destination *is* that
  operation; a second name would be a second spelling of one thing.
- **A `goose format --check` gate in `tests/run.sh`.** 15 or more files are
  unformatted today, so the gate would either fail on arrival or need a baseline
  that hides the next real diff. It belongs in its own commit.
- **`dst` as a value.** `copy_into(at::contiguous(...), v)` reports "no matching
  overload", and that is the contract working: `dst` is a `View<T>&`, a
  reference, so it must be a place. A temporary has no place to write to.

### Measured

M3 Pro, `goose build`, single thread, best of three on an idle machine, against
NumPy with BLAS pinned to one thread:

| path | shape | v0.6.1 | v0.7.0 | |
|---|---|---|---|---|
| `exp_into` | 1M f32 | 1.8 GB/s | 6.9 GB/s | 3.8x |
| `sqrt_into` | 1M f32 | 3.1 | 64.9 | 21x |
| `bmm_into` | 8x256 cubed | 3.1 GFLOP/s | 14.4 | 4.6x |
| `bmm_transb_into` | 8x256 cubed | -- | 23.3 | new |

The rest is unchanged within run-to-run noise: `add` 120.4 GB/s, `add` with
broadcast 125.8, `sum` last axis 32.3, `dot` 46.5, `softmax` 11.4,
`matmul_transb_into` 23.5 GFLOP/s at 256 cubed, `half_decode_into` 123.7. Read
the matmul rows against the NEON FMA peak, not against NumPy: NumPy reaches AMX,
a matrix coprocessor, and that is the gap `docs/when-to-use.md` exists to size.

### Tests

143 unit checks (12 path-equivalence), 37 threaded groups, 508 cross-validation
cases, f16 twice, SSE2 and AVX2 under Rosetta, and the example -- all green.

## 0.6.1

`docs/when-to-use.md`: the answer to "when this library, when a C wrapper",
with the measurements behind it. Documentation only.

## 0.6.0

The matrix products on a thread pool, in a package of their own.

Goose threads share no memory: a worker is a separate program with its own data
stacks and its own copy of every global, and values cross only through a typed
queue, which copies a *flat* value. So a worker cannot be handed the caller's
buffer -- it is handed a copy of the block it needs, computes into a local block,
and sends that back. That shapes everything here: the split axis duplicates the
smaller operand, the pool shrinks when one copy of it is too large, and a
product that moves more bytes than it can amortise declines the pool entirely.

### Added

- `mt/`, a second package: `mt::matmul_into` and `mt::matmul_transb_into` with
  the same contract as `tensor`'s, `mt::set_threads` / `mt::num_threads`, and
  `mt::threaded_calls` so a caller can see whether the pool was taken.
- `tests/mt_test.goose`, 37 check groups: every block boundary against the
  serial operator with `==`, an all-ones product checked against arithmetic
  rather than against the other path, the shapes that must decline the pool, a
  pool of one, and a second call after a first one to prove no message is left in
  a queue.

### Why a separate package, and not a flag

A Goose program holding a `thread_fn` that uses a queue cannot be run by
`goose run` at all: TinyCC cannot place thread-local storage, and the backend
rejects the program before it knows what is reachable -- a `thread_fn` nothing
calls is harmless, a queue in one is not. In `tensor/` that took `goose run` away
from every user of the package, including its own unit tests. So the pool is its
own package: importing it is a statement that the program builds with
`goose build`, and `tensor` keeps its edit-run loop.

### Measured

M3 Pro, single thread against eight workers, `goose build`, best of three:

| path | shape | serial | 8 workers | |
|---|---|---|---|---|
| `matmul_transb_into` | 256 cubed | 22.5 GFLOP/s | 49.3 | 2.19x |
| `matmul_transb_into` | 512 cubed | 17.8 | 63.8 | 3.58x |
| `matmul_transb_into` | 1024 cubed | 15.4 | 60.7 | 3.94x |
| `matmul_into` | 512 cubed | 12.8 | 38.4 | 2.99x |
| `matmul_transb_into` | 1x4096x4096 | 12.1 | 12.1 | declines |

A single-token projection moves 200 MB to do 33 MFLOP. Before the
arithmetic-to-bytes test in `worth_it`, the pool made it three times slower (4.4
against 12.2 GFLOP/s); it now declines and runs the serial kernel unchanged. Auto stops at eight workers, not `hardware_threads()`: past
that the memory system saturates, and on a hybrid CPU the extra cores are
efficiency cores.

## 0.5.0

Explicit vector kernels, and one answer on every instruction set.

`simd fn` was doing less than the documentation claimed. It makes the backend
emit one copy of a body per instruction set, but the body is still scalar C, and
what made it fast was the loop vectoriser: that works for an elementwise map,
does not work for a reduction with a fixed summation tree, and on arm64 Goose
emits no per-ISA copies at all (`GS_SIMD` is 0 outside x86-64 + clang). The
kernels are now written out.

### Added

- `tensor/include/simd.h`: hand-written f32 and f64 kernels -- SSE2 as the x86-64
  baseline, AVX2 chosen once at run time from cpuid (with the OS XSAVE check),
  NEON on arm64, plain C for TinyCC and anything else. Elementwise binary and
  unary, scalar operand, `clamp`, `axpy`, `fill`, `copy`, `sum`/`max`/`min`,
  `dot`, `matmul_flat`, `matmul_transb`.
- `tensor/vecops.goose`: one concrete overload per operator per float type, plus
  `ts_keep_f64` so the C header's `sl_f64` typedef exists in an f32-only program.
  Goose resolves overloads after monomorphisation, so generic code with
  `T = f32` binds the f32 kernel and `T = i32` binds the generic fallback: the
  dispatch is a compile-time decision, with no type test and no tag.
- `tests/simd_check.c`: every kernel against an exact scalar copy of its loop,
  compared with `memcmp` on the float, over lengths 0..17, 31, 64, 65, 255, 256,
  1000, 1001 and a data set containing NaN, both zeros, both infinities and
  denormals. It is the check that "vectorised" does not mean "close enough".
- `tests/vec_test.goose`: the dispatch, run once under TinyCC (C kernels on the
  scalar path) and once as a clang build (NEON, or SSE2/AVX2).

### Changed

- **The flat kernels are no longer `simd fn`.** `simd` is gone from
  `kernels.goose`; the vectorisation is explicit and the qualifier would only
  produce redundant per-ISA copies that call the same dispatcher.
- **Nothing in the reduction path uses FMA.** `#pragma clang fp contract(off)` in
  `simd.h`: clang had fused `vaddq_f32(d, vmulq_f32(x, a))` into one FMA on
  arm64, so the vector `axpy` disagreed with its scalar reference in the last
  bit. The four-stream tree is now bit-identical on SSE2, AVX2, NEON and scalar.
  This costs the reduction paths about half their peak FLOPs and is written down
  in `docs/design.md` §15.
- `sum_into` (last axis): 22.7 -> 32.2 GB/s, 0.68x -> 0.98x of NumPy.
- `matmul_into`: 9.2 -> 14.4 GFLOP/s; `matmul_transb_into`: 18.9 -> 23.0.
- `add_into`: 112.7 -> 120.4 GB/s; broadcast bias 108.7 -> 123.8.
- The `dot` kernel is now four lanes over the same streams as the scalar loop,
  so its result is unchanged, and it is 8% faster; NumPy's column remains BLAS.

### Fixed

- `half.h`'s bulk conversions are unchanged, but the same `contract(off)` now
  covers the whole header, so a future intrinsic cannot start fusing.

## 0.4.0

f16 as a storage type, and the measurements redone.

### Added

- `tensor/half.goose`: half precision as a *storage* type. `View<u16>` holds the
  weights and the operators convert to f32 and accumulate in f32 -- Goose has no
  f16 and no bitcast, and a generic operator over a half would convert per access
  anyway. `half_decode_into`, `half_encode_into`, `half_dot`,
  `half_matmul_transb_into` (the `(out, in)` GGUF layout, no decoded copy).
- Three implementations of the conversion, all checked bit for bit against
  numpy's `float16` over all 65536 patterns: `_Float16` (`fcvt`) for clang and
  gcc, an integer fallback for TinyCC, and the Goose reference.
- `xval/ref/half.py`, and a second shared-library build with `-DTS_FORCE_SOFT` so
  the fallback is tested rather than assumed.
- `bench/`: `run.sh` (clang build, best of five), `ref.py` (the same cases in
  NumPy), `compare.py`. Ten cases now report a goose/numpy ratio.

### Changed

- **Every performance number in this repository was wrong and is now measured
  with `goose build`.** `goose run` compiles in process with TinyCC, which does
  not vectorise: contiguous `add` measured 4.3 GB/s there and 112.7 with clang.
  The old README table said 7.3-8.1 GB/s and attributed it to bounds checks.
- `softmax_into` gained a contiguous-region path: 3.8 -> 11.2 GB/s (20 bytes per
  element), now at parity with NumPy.
- `sum_into` / `max_into` / `min_into` gained a last-axis path that runs one flat
  kernel per row instead of a coordinate walk per element: 1.3 -> 22.7 GB/s for
  `sum`.
- `sum_k`, `max_k`, `min_k` use four accumulators with a fixed tree: the single
  dependency chain was the limit, not the bounds checks.
- `tensor.build` with `c_headers`, for the f16 conversion.

### Fixed

- `f32_to_half` dropped the sign of `-0.0` (it compares equal to `0.0`).
- The f16 preprocessor guard tested `__SIZEOF_FLOAT16__`, which clang does not
  define, so every build silently took the 5x-slower software path and the
  `_Float16` branch was never executed by any test.

All notable changes to this package. The API is destination-passing and
pre-1.0: a minor version may rename or reshape functions, and `docs/api.md` is
the reference for the current surface.

## 0.3.0

Checked against an implementation nobody here wrote, and the constructor that
makes that possible.

### Added

- `view_of(data, dims, steps)` and the `can_view_of(data_len, dims, steps)`
  predicate: a view whose layout the caller supplies, which is how a NumPy
  array, an Eigen `Map<Matrix, Stride>` or a C host's
  `{ptr, shape, strides}` reaches this library without a copy. `data` is trimmed
  to `span`, so a view never claims an element it cannot address and the
  contiguous fast paths still fire. Strides are in elements and non-negative; a
  stride of 0 is a broadcast axis.
- `xval/`: a C ABI over the operators (`capi.goose`), a ctypes binding, NumPy
  reference definitions, 481 property checks across six physical layouts, and
  four demos ported from NumPy, Eigen, PyTorch and ggml, each compared against
  the same computation in NumPy. `sh xval/run.sh`; see `docs/xval.md`.

### Changed

- `tests/run.sh` runs the cross-validation last, when `python3` with numpy is
  available, and skips it with a message when it is not.
- 118 unit checks (was 108), covering `view_of` and `can_view_of`.

### Documented

- Four intended differences from NumPy, now asserted by the harness: a
  reduction with an empty axis list reduces everything rather than nothing;
  `max`/`min` skip NaN instead of propagating it; a full reduction with
  `keepdims = false` writes shape `[1]` rather than rank 0; negative strides are
  rejected.

## 0.2.1

Enables a specialised layer to sit on this package without a second copy of any
loop. Extracted from building [`goose-llm`](../goose-llm), which is the first
consumer.

### Added

- `matmul_flat_k` and `matmul_transb_flat_k`: the inner loops of both products,
  over contiguous slices with explicit sizes. `matmul_into` and
  `matmul_transb_into` call them on a fully contiguous input, so a caller with a
  flat buffer reaches the kernel without constructing a view and there is still
  one implementation of each loop.

### Changed

- Every read-only kernel parameter is `const T[:]`. A layer holding a
  `const Tensor&` cannot produce a mutable slice, so it could not call these
  kernels at all; `const T[:]` accepts both a mutable and a read-only argument,
  so no existing caller is affected. The `checkfree` proofs are unchanged.
- Elementwise operators split their contiguous fast path into the flat kernel
  call rather than an inline loop, with no change in the measured rate.

### Fixed

- `buffer.goose` claimed a `Buffer` cannot be returned from a function or nested
  in another struct. Both are expressible — `spike/10` returns one across a
  package boundary and `spike/09` nests one — and the note now says so.

## 0.2.0

Production pass: the operator set is complete enough for a real computation, the
strided paths are no longer a performance trap, and the contracts are written.

### Added

- `kernels.goose`: flat-slice kernels, `checkfree` and (for elementwise)
  `simd`. Public, because they are the seam a C or BLAS backend replaces.
- `Buffer<T>` with `buffer`, `reserve`, `view`, `zeros`, `filled`, so a caller
  whose shape is run-time data does not have to spell a compile-time length.
- Views: `permute`, `narrow`, `squeeze`, `unsqueeze`, `flatten`,
  `concat_into`, `span`, `region_offset`, `is_empty`, `can_broadcast_to`.
- Elementwise: `maximum_into`, `minimum_into`, `add_scalar_into`,
  `mul_scalar_into`, `axpy_into`, `neg_into`, `abs_into`, `relu_into`,
  `clamp_into`, `sqrt_into`, `exp_into`, `log_into`, `tanh_into`, `dot`.
- Reductions: `sum/mean/max/min_into(dst, src, axes, keepdims)` with
  multi-axis and `keepdims` support; `min_all`, `argmax_all`.
- `linalg.goose`: `softmax_axis_into`, `softmax_into`, computed per region with
  no temporary buffer.
- `matmul.goose`: `bmm_into`, `can_matmul`; `matmul_into` runs four output
  columns in flight on row-major operands.
- `bench/tensor_bench.goose`, and `docs/api.md` (reference, error catalog,
  operator checklist).

### Changed

- Elementwise operators take a third path: the last axis is split into runs and
  each unit-stride run goes to the flat kernel. A broadcast bias add went from
  0.16 GB/s to 7.8 GB/s.
- `narrow` (and therefore `rows`) slices the borrow to `span`, not to
  `rows * cols`. `rows` on a transposed view used to read past its slice.
- `is_contiguous` ignores size-1 axes, so `unsqueeze` and a broadcast of a
  singleton do not force the slow path.
- `matmul_into` uses a dot formulation with a four-column unroll (1.10 GFLOP/s
  at 256³, from 0.46).
- Error messages name the operation and the numbers involved; every operator
  validates before writing to the destination.

### Fixed

- `mean` over an axis divided by 0: the reduced-size product started at 0 and
  never took effect.
- `bmm`'s flat-dot shortcut used the wrong axis condition for a `(batch, k, n)`
  right operand. The shortcut is gone; the reference loop is correct.

## 0.1.0

Initial design: borrowed `View<T>` with run-time rank ≤ 4, metadata-only
transpose/broadcast/reshape, destination-passing elementwise operators,
single-axis reductions, `matmul` and `matmul_transb`. 29 unit checks. The
`Tensor<T, [N]>` shape from the reference design is not expressible in Goose;
`spike/02` records the compiler rejection.
