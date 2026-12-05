# When to use this, and when to wrap C or C++

This is a decision document, not a tutorial. It exists because the honest answer
to "should I use this library" turned out to depend on one measurement, and that
measurement is not the one people expect.

All numbers below are measured on an Apple M3 Pro with `goose build` (clang
`-O2`), single thread unless a pool is named, best of five. The NumPy column is
the same shapes, same byte accounting, BLAS threads pinned to one. They are
**not** numbers for an Intel desktop, a Graviton, or a GPU; where an ISA matters
the text says so.

## The short version

| your workload | use | why |
|---|---|---|
| Elementwise, broadcast, reduction, softmax, norms | **this library** | at memory bandwidth; NumPy parity (0.98-1.17x) |
| Matmul is a small part of the time, or `m` is 1 | **this library** | GEMV gap is 4.4x; the GEMM gap is 50-70x |
| Matmul dominates (prefill, training, large batch) | **wrap BLAS** | 50-70x measured; nothing in Goose closes that |
| Need rank > 4, negative strides, gather/scatter, sort, FFT | **wrap Eigen / xtensor** | semantics you would spend weeks re-deriving |
| Need GPU or an accelerator | **neither** | CUDA / Metal, and this package is the wrong layer |
| Need deterministic, allocation-free, single-binary deployment | **this library** | 108 KB, libSystem only, no allocator |

The premise is that you are already writing Goose. If you are not, the language
question is settled and only the semantics rows matter -- the rest is a
performance argument you would not be having. The rest of this document is the
reasoning behind those six rows.

## The one number that decides it

Two very different ratios hide behind "Goose is slower than NumPy":

| family | goose | NumPy (1 BLAS thread) | ratio |
|---|---|---|---|
| add, 1M f32 | 120.4 GB/s | 118.7 GB/s | **1.01x** |
| add with broadcast bias | 123.8 GB/s | 105.8 GB/s | **1.17x** |
| sum, last axis | 32.2 GB/s | 33.0 GB/s | **0.98x** |
| softmax | 11.4 GB/s | 11.6 GB/s | **0.99x** |
| GEMM 256³ (`transb`) | 23.4 GFLOP/s | 1175 GFLOP/s | **~0.02x** |
| GEMM 512³ (`transb`) | 17.8 GFLOP/s | 1403 GFLOP/s | **~0.013x** |
| GEMV 1×4096×4096 | 12.1 GFLOP/s | 49.7 GFLOP/s | **0.24x** |

The 512³ row reaches 63.8 GFLOP/s on eight workers, which is still 0.04x:
threads do not close a hardware gap.

The NumPy matmul column swings between 1.1 and 1.6 TFLOP/s across runs on the
same machine (1113, 1175 and 1384 in three runs), because AMX ramps with the
clock and these shapes are small. Read those ratios as an order of magnitude --
50-70x -- not as a precise factor.

The elementwise rows are tighter, because they sit at a bandwidth limit rather
than a clock-dependent unit, but they are not immune either: a run taken while
another build is executing reads up to a third low (82.8 GB/s for `add` against
120.4 on an idle machine). Every figure here is the best of several runs on a
quiet machine, which is what `sh bench/run.sh` reports when nothing else is
running. `sh bench/ref.py` reproduces every NumPy figure here.

Memory-bound work is already **at parity**, and that is not an accident of
tuning: 120 GB/s is what this machine's memory system gives one core, and both
implementations are reading the same bytes. There is no multiplier left to win
there, in C or anywhere else.

The matrix products are a different story, but not one story. Note the three
matrix rows carefully:

- **GEMM (prefill, training, batch):** 50-70x behind. NumPy reaches 1.2-1.6
  TFLOP/s from a *single* thread because Accelerate dispatches `sgemm` to AMX, the
  matrix coprocessor. This is a hardware unit that no amount of scalar or NEON
  code reaches. Pinning BLAS to one thread does not change the number — that is
  how you know it is AMX and not threading.
- **GEMV (`m = 1`, a decode step):** 4.4x behind, and both are memory-bound.
  Goose moves the 67 MB weight matrix in 2.8 ms — about 24 GB/s — where NumPy
  sustains 107 GB/s. The gap is in our GEMV loop, not in the language, and it is
  the one performance gap worth fixing rather than wrapping: a loop that reached
  the 120 GB/s the elementwise kernels already reach would *match* BLAS on this
  shape, and then prefill is the only remaining reason to leave.

So the decision reduces to one question: **what fraction of the time is spent in
a GEMM with `m` substantially greater than 1?** With the ~60x speedup on that
fraction, the end-to-end gain is `1 / ((1 - f) + f/60)`:

| GEMM share | end-to-end gain |
|---|---|
| 5% | 1.05x |
| 10% | 1.11x |
| 20% | 1.25x |
| 50% | 1.97x |

- Under ~10%: an FFI boundary for a 10% gain is not worth the build and
  error-model cost.
- Over ~50%: it buys 2x. Worth it, and it belongs at the kernel seam described
  below.

`dot` at 1M is worth a warning. The README prints 0.07x against NumPy, and that
number is real but misleading: it repeats the same 4 MB buffer twenty times, so
NumPy's 630 GB/s is a cache-resident figure that no streaming caller sees. Judge
`dot` by the 46.5 GB/s absolute rate, not by that ratio.

## What a C wrapper actually buys

Three things, and only three.

### 1. A real GEMM

50-70x, measured, and it is the entire reason to consider a wrapper. `cblas_sgemm`
behind `kernels.goose` would put `matmul_into` at AMX speed on Apple silicon and
at a vendor-tuned BLAS's speed anywhere else. Nothing written in Goose reaches
those units — it is a dedicated matrix coprocessor, not a wider vector register.

### 2. Shared-memory threads

`mt.goose` exists and works, but a Goose worker is a separate program that receives a
*copy* of its block: the queues are the only channel, and the language has no
shared memory. At 256 cubed that copy is roughly half the call, which is why the
pool delivers 2.2x from four blocks instead of ~4x. A `pthread` kernel sharing
the caller's buffer would skip the copies entirely and could approach the
bandwidth limit. The pool is the right answer *within* the language's model; it
is not the right answer if you need the last 2x.

### 3. Semantics you would otherwise write yourself

This is the underrated one. The library deliberately stops at rank 4, no negative
strides, no implicit broadcast, no dtype promotion, and `abort` instead of
exceptions. Each was a defensible choice and each is a wall:

| need | cost to add here | cost to wrap |
|---|---|---|
| rank 5-8 tensors | new stride code, new checks, new tests | free (Eigen, xtensor) |
| negative strides / flipped views | rework bounds reasoning | free |
| implicit broadcasting on every op | operator-loop rewrite | free |
| f32×f16 mixed arithmetic | no f16 type in the language | free |
| recoverable errors | no exceptions in Goose | free |
| sort, gather, FFT, einsum | weeks | free |

If two or more of those are requirements, wrapping Eigen or xtensor is cheaper
than extending this package, and the result will be better tested.

## What a C wrapper does *not* buy

This section matters more than the previous one, because the intuition "C is
faster, so wrap C" is wrong for most of this library's surface.

### Elementwise and reduction speed

Already measured. A hand-written NEON `add` and the clang-vectorised Goose loop
are the same 112 GB/s. The kernel seam was built expecting a multiplier; there
is none. Bounds checks were never the cost either — 5% on `add`, and
`--no-bce` is *slower* on matmul because it also removes the checks that let the
vectoriser assume alignment.

If your hot path is `add`, `mul`, `sum`, `max`, `softmax` or a norm, wrapping C
changes your build system and your error model and buys nothing.

### f16

`include/half.h` **is** the C path: `_Float16` and one `fcvt` per element on any
clang or gcc build. A wrapper cannot improve on one instruction. And f16 is a
bandwidth trade, not a compute one — `half_matmul_transb_into` is 10.5 GFLOP/s
against 18.9 for f32, because the conversion costs more than the multiply it
feeds. Use f16 when the weights do not fit in cache. Do not expect it to make
arithmetic faster anywhere.

### Memory safety and ownership

This is the thing you would *lose*. A `View<T>` borrows a slice and the compiler
checks the lifetime; `dst` must be a distinct variable, so aliasing is a
compile error rather than a wrong answer. An FFI boundary is `void*` and a
length, and every guarantee above it becomes a comment. If you wrap, wrap at the
kernel level and keep the view layer in Goose — never wrap the tensor type
itself.

### Portability

Goose compiles to one C file and needs no runtime beyond libc, which is why the
whole package is a 108 KB binary with `libSystem` as its only dependency. It cross-compiles to anything
with a C compiler, including targets where shipping a BLAS is not an option.
Wrapping a C++ library generally means shipping that library.

## Where to put the seam

If you do wrap, put it **at the kernel**, not at the type.

```
        your program
             |
      View / stride / broadcast        <- Goose, keep it
             |
      kernels.goose  (flat, checkfree) <- the seam
             |
   include/simd.h   |   cblas_sgemm    <- C, swap or add here
```

The flat kernel signature — `dst: T[:], a: const T[:]` with explicit `m, k, n`,
`lda` implied by `n` — maps one-to-one onto `cblas_sgemm`'s arguments. A BLAS
backend is an extra branch in `matmul_flat_run` and `matmul_transb_run`, selected
by a build flag or at run time, with the existing xval harness comparing it against the Goose reference
over all six layouts. That is a contained change: `matmul.goose` and one header.

Wrapping the tensor type instead — a `Tensor` handle that calls into C++ — throws
away the borrow checking, the zero-allocation contract, the compile-time
destination-passing rule, and `goose run`. You would be writing a worse C++
library with a Goose syntax.

## A mixed design that holds up

The arrangement that uses each side for what it is good at:

- **Goose** owns shapes, strides, broadcasting, memory, and every operator that
  is memory-bound. That is most of an inference step and all of a preprocessing
  pipeline, and it is already at parity.
- **C** owns the GEMM. One entry point, one place to swap in BLAS, cuBLAS or a
  tuned kernel for the target.
- **`mt.goose`** covers the shapes BLAS is not called for — tall-skinny products,
  odd dimensions, platforms with no BLAS — and stays bit-identical to the serial
  path by construction.
- **`goose run`** stays available for everything that does not import `tensor.mt`,
  which is the entire edit-run loop for the non-matrix code.

This is not a compromise. It is the shape the measurements point at: parity where
the hardware is the limit, C where a dedicated unit exists, Goose where the
semantics and the deployment matter.

## What this library is genuinely good at

Worth stating plainly, because the ratio table reads as bad news and is not:

- **Zero allocation, no GC.** Every operator writes into caller storage. A
  steady-state inference loop makes no allocation at all — checkable, not
  asserted.
- **Deterministic floating point.** Reductions use a fixed four-stream tree and
  never FMA, so a `sum` is the same bits on SSE2, AVX2 and NEON. Verified by
  `memcmp` across three ISA paths. No BLAS offers this.
- **Deployment.** 108 KB, one dynamic dependency, cross-compiles anywhere. No
  Python, no shared BLAS, no C++ runtime.
- **Semantics you can point at.** 508 cross-checks against NumPy over six
  physical layouts, an exhaustive f16 encode/decode check (65536 patterns), and
  documented, asserted divergences rather than silent ones.
- **One stack.** It is the layer under `goose-llm` and `AIinGoose`, so there is
  no FFI boundary between the tensor math and the model code.

If the alternative is NumPy in a subprocess, this is faster to deploy and easier
to make deterministic. If the alternative is Eigen or OpenBLAS in the same
process, this is a semantics choice, not a performance one — except for GEMM,
where it loses by 50-70x and should hand off.

## A checklist

Answer these in order; the first "yes" decides.

1. Is a GEMM with `m > 64` more than half your runtime? → **wrap BLAS.**
2. Do you need rank > 4, negative strides, gather/scatter/sort/FFT, dtype
   promotion, or recoverable errors? → **wrap Eigen / xtensor.**
3. Do you need GPU or another accelerator? → **neither; go to the vendor API.**
4. Is your hot path elementwise or reduction? → **this library; a wrapper buys
   nothing.**
5. Do you need no allocation, no GC, single-binary, cross-compiled, or
   bit-reproducible sums? → **this library.**
6. None of the above, and you are already writing Goose? → **this library, and
   revisit at (1) when a profile says GEMM.**

## What would change this document

Three developments, in order of likelihood:

- **A BLAS backend behind the kernel seam.** Then row 1 of the checklist stops
  being a reason to leave, and the recommendation becomes "use this for
  everything, with BLAS for GEMM" as one package instead of two.
- **A fix for the GEMV loop.** 24 GB/s against a 107 GB/s ceiling is a 4x
  headroom inside the current design; if it closes, decode-heavy work never
  needs a wrapper at all.
- **An Intel machine to measure on.** Every number here is Apple silicon. The
  x86 path is verified bit-identical under Rosetta but has never been
  benchmarked on real Intel hardware, where the ratios will move — the SSE2
  baseline especially, and the AMX column does not exist there at all.
