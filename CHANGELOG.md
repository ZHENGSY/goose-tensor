# Changelog

All notable changes to this package. The API is destination-passing and
pre-1.0: a minor version may rename or reshape functions, and `docs/api.md` is
the reference for the current surface.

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
