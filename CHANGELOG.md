# Changelog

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
