# Cross-validation

`tests/tensor_test.goose` checks the library against expectations written next
to it. That catches a regression, and it cannot catch a misunderstanding: a test
that asserts `add` is what `add` was written to do agrees with a wrong `add`.
This directory checks the same operators against implementations nobody here
wrote -- NumPy's definitions, and published examples from four other libraries --
over memory that NumPy owns.

```
sh xval/run.sh          # build the ABI, run everything
sh xval/run.sh -v       # list every check
```

Needs `cc` and a `python3` with numpy. `GOOSE` and `PYTHON` may name binaries
that are not on `PATH`.

## Two layers

**Property checks** (`ref/check.py`, `ref/model.py`). Every operator, on random
inputs, in six physical layouts: contiguous, transposed, a rank-3 axis swap, a
strided column (last stride 2), a row broadcast over the leading axes, and the
same values as a plain buffer. Expected values come from `ref/model.py`, which
states each operator as the NumPy primitive that *defines* it -- `np.sum` over an
axis tuple, `np.clip`, max-shifted softmax, `np.matmul` -- and never looks at the
Goose source.

**Ported demos** (`ref/demos.py`, `demos/*.goose`). Six programs, each a port of
a published example, executed with `goose run`, with every number they print
compared against the same computation in NumPy:

| demo | source |
|---|---|
| `demos/broadcast.goose` | NumPy, *Broadcasting* (NEP 13): the (3,1)+(1,4) example and normalising by a column mean |
| `demos/eigen.goose` | Eigen, *Getting started*: `m1*m2`, `transpose()`, `colwise().sum()`, `rowwise().maxCoeff()`, `m*v` |
| `demos/attention.goose` | PyTorch, `scaled_dot_product_attention` and `nn.LayerNorm` (biased variance, eps inside the root) |
| `demos/ggml.goose` | ggml / llama.cpp: `ggml_mul_mat` layout, `ggml_soft_max`, `ggml_norm`, `ggml_rms_norm` |
| `demos/tinygrad.goose` | tinygrad README: `(a.reshape(N,1,N) * b.T.reshape(1,N,N)).sum(axis=2)` as a matmul, and the `LinearNet` forward pass |
| `demos/xtensor.goose` | xtensor README: `xt::view(arr1,1) + arr2`, `reshape({3,3})`, and the `(4,2,1) + (2,3)` alignment rule |

The inputs are written twice on purpose -- once in the Goose program, once in
`ref/demos.py`. A shared input file would turn one typo into two matching typos,
which is the failure a cross-check exists to prevent.

The ggml port follows the contract quoted in `ggml.h`:

```
// A: k columns, n rows => [ne03, ne02, n, k]
// B: k columns, m rows (i.e. we transpose it internally) => [ne03*x, ne02*y, m, k]
// result is n columns, m rows => [ne03*x, ne02*y, m, n]
```

`ne[0]` is innermost, so a tensor of `ne = {k, n}` is row-major `(n, k)` and the
product is `b @ a^T` -- `matmul_transb_into(dst, b, a)`, the weight consumed in
place.

## How the two sides meet

`xval/capi.goose` exports one entry point per operator family. Every call takes
`(data, shape, strides)` for each operand, so a NumPy array crosses as it lies in
memory: a transposed or `broadcast_to`-ed array arrives with the strides NumPy
gave it, and nothing is copied or repacked on the Python side. A stride of 0 is
how a broadcast reaches the binary operators, which require equal shapes.

The slice length sent across the ABI is the view's **span**, `max offset + 1`,
not the array's logical size. A library that reads past its declared span
therefore reads outside the slice it was given, instead of quietly staying
inside a larger buffer -- which is what makes an over-read detectable at all.

`tensor::can_view_of` gates every argument, so a host that passes a shape that
does not fit its buffer gets `-1` rather than an abort. `ref/check.py` ends with
four such rejections, because "the C ABI cannot crash the host" is a claim worth
testing.

Opcodes are integers (`uni`, `bin`, `reduce`, `all`, `matmul`); the table at the
top of `xval/capi.goose` and the one in `ref/xt.py` must stay in step.

## Tolerances

f32 elementwise: `rtol 2e-5, atol 2e-6`. f64: `1e-14`. Reductions are compared
against NumPy's pairwise summation with a bound of `1e-5` relative, because this
library accumulates sequentially: over a few dozen elements the two agree well
inside that, and the bound is not a fudge factor but the actual difference in
summation order.

## Deliberate differences from NumPy

Asserted, so a change in them is a failure:

| behaviour | NumPy | here | why |
|---|---|---|---|
| `sum_into` with an empty axis list | identity | reduces every axis | the call has a destination shaped `[1]`; "reduce nothing" is not expressible |
| `max`/`min` with a NaN element | propagates NaN | skips it | the kernels compare with `>`, which is false for NaN; a check per element would cost the hot loop |
| full reduction, `keepdims=false` | 0-d array | shape `[1]` | rank 0 is not a view here (`1 <= rank <= 4`) |
| negative strides | supported | rejected | no function here produces one, and `span` assumes positive steps |

## What this does not prove

- No f16 or quantised storage -- the library has neither yet.
- No threading: the kernels are single-threaded, so there is no race to find.
- Nothing about speed; `bench/tensor_bench.goose` measures that.
- Adversarial strides are only caught where they exceed the buffer; a layout
  that is wrong but in bounds reads real numbers, and NumPy cannot tell you what
  the right ones were.

## Adding a case

A property check is a few lines in `ref/check.py`: build the input with `rand`,
walk `layouts(...)`, call the binding, compare with `model`. A new operator needs
an opcode in `capi.goose`, a binding in `xt.py`, a definition in `model.py` --
and a unit check in `tests/tensor_test.goose`, which is the faster loop.

A new demo is a Goose program that prints `<key> <value>` lines, plus a function
in `ref/demos.py` that recomputes those keys and a row in `DEMOS`.

## f16, where the space is small enough to be exhaustive

Sampling is what you do when the input space is too large to cover. The half
space is 65536 patterns, so `ref/half.py` covers all of it: every pattern
decoded and compared with numpy's `float16`, bit for bit.

| what | how many | criterion |
|---|---|---|
| decode | all 65536 patterns | bit-exact against `np.float16 -> np.float32` |
| decode, NaN | 2046 patterns | NaN class agrees (payload is implementation-defined) |
| encode | 40k values + 103 exact ties | bit-exact against `np.float32 -> np.float16` |
| encode, boundaries | 65519, 65520, 2^-24, 2^-25, ±0.0 | named, each through its own call |

An encode is where a hand-written conversion goes wrong quietly: truncation
instead of round-to-nearest looks plausible on any single value and shifts half
the results by one ulp. Ten thousand random values catch that only if the test
compares *bits* rather than values, which is why this one does. The exact ties
are generated on purpose, at exponents from -14 to 15, three mantissa offsets
each -- a tie is the only case where round-to-even differs from round-half-up.

Three implementations are compared, not one:

* `_Float16`, which the operators use (one `fcvt`);
* the integer fallback in the same header, which TinyCC gets;
* `half_to_f32` / `f32_to_half` in Goose, the reference.

The fallback is compiled into a second shared library with `-DTS_FORCE_SOFT` and
`ref/half.py` is run twice, so the path that only a C compiler without `_Float16`
would take is still executed by CI. This is not ceremony: the first version
selected that fallback on *every* build, because the preprocessor condition
tested `__SIZEOF_FLOAT16__`, which clang does not define. The software path was
correct, so every check passed while the fast path was never run.

The matmul is checked against a float64 reference rather than a float32 one:
`act.astype(f64) @ w16.astype(f64).T` separates "the kernel accumulates in a
different order" (2e-7) from "the kernel is wrong" (order 1). A second check
confirms that a weight stored `(in, out)` instead of `(out, in)` gives a
different answer, which pins the layout -- the shapes happen to agree when `k`
and `n` are swapped, so only the numbers can.
