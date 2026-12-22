# L3 — Reductions, CUDA execution and operator contracts

**Released/validated:** Python standard-library numerical references and tests. **Provided but unverified:** standalone CUDA float32 RMSNorm example. The authoring host has no CUDA compiler/device; no CUDA build, execution, sanitizer result or bandwidth measurement is claimed. Expected student time: 5–8 hours on a supported CUDA host, pending pilot.

## A. Read and test the numerical contract

From the kit directory:

```sh
python3 reductions.py --cols 257
python3 -m unittest discover -s tests -v
```

Explain stable softmax for logits [1000,1001]. Verify RMSNorm for zero input and lengths 1,33,257 with nonuniform weights. State finite-input, positive-epsilon and shape requirements. The serial reference is a correctness oracle, not an optimized CPU baseline or a guarantee that extreme magnitudes cannot overflow.

## A1. Worked shift controls: preserve differences, then exponentiate

For real-valued logits, subtracting the same constant cancels from the numerator
and denominator of softmax. Choosing the row maximum makes each shifted logit
nonpositive and at least one zero: its exponential is 1. This avoids overflow in
exponentiation and an all-zero denominator for these examples. Dividing logits
by their maximum or another scale does **not** use the same identity; it changes
logit differences and generally changes the distribution.

| Input row | After subtracting its maximum | Expected probabilities (rounded) |
| --- | --- | --- |
| `[0, 1]` | `[-1, 0]` | `[0.268941, 0.731059]` |
| `[1000, 1001]` | `[-1, 0]` | Same |
| `[-1000, -999]` | `[-1, 0]` | Same |

Run from the kit directory with assertions enabled; only the standard library
and unchanged `reductions.softmax` are used:

```python
import math
from reductions import softmax

base = [0.0, 1.0]
expected = [1 / (1 + math.e), math.e / (1 + math.e)]
for row in (base, [1000.0, 1001.0], [-1000.0, -999.0]):
    actual = softmax(row)
    assert all(math.isclose(a, b, rel_tol=1e-12, abs_tol=1e-12)
               for a, b in zip(actual, expected))
    assert math.isclose(math.fsum(actual), 1.0, abs_tol=1e-12)
    print('stable:', row, [round(p, 6) for p in actual])

try:
    math.exp(1000.0)
except OverflowError:
    print('naive positive control: OverflowError')
else:
    raise AssertionError('expected exp(1000) to overflow on this host')

underflowed = [math.exp(x) for x in [-1000.0, -999.0]]
assert underflowed == [0.0, 0.0]
print('naive negative control: denominator', math.fsum(underflowed))

# Dividing logits changes their differences; it is not the common-shift identity.
scaled = softmax([x / 2 for x in base])
assert not math.isclose(scaled[0], expected[0], rel_tol=1e-3)
print('scaled logits:', [round(p, 6) for p in scaled])
```

The naive controls deliberately expose a failed calculation: positive logits
can overflow before normalization, while very negative logits can underflow
every exponential to zero. A denominator of zero cannot be repaired by dividing
those zeros. The max-shift must happen **before** exponentiation. Individual tiny
probabilities may still underflow after a valid shift; this is not a guarantee of
relative accuracy for every probability or every extreme floating-point input.

**Submit:** derive cancellation of the common exponential factor in exact arithmetic,
then explain why finite arithmetic needs a deliberate shift. Identify the corresponding
lines in `reductions.py`. Add a three-element row with a repeated maximum and predict
its probabilities. Keep large-logit, negative-logit and scale-change controls when
trying a different implementation; checking only that probabilities sum to one
would accept many wrong distributions.

Primary reading: [SciPy 1.18.0 softmax Notes](https://docs.scipy.org/doc/scipy-1.18.0/reference/generated/scipy.special.softmax.html#notes),
checked 2026-12-22, documents shifting to avoid overflow. This worksheet executes
the course's serial Python implementation, not SciPy, a CUDA/Triton kernel or a
performance benchmark. No installed package or device qualification is advanced.

## B. CUDA correctness exercise

On a supported NVIDIA CUDA host:

```sh
nvcc -O2 -std=c++17 cuda/rmsnorm.cu -o /tmp/course-rmsnorm
/tmp/course-rmsnorm
compute-sanitizer --tool memcheck /tmp/course-rmsnorm
compute-sanitizer --tool racecheck /tmp/course-rmsnorm
```

Exit 77 means unavailable hardware, not a passed check. The provided source uses exactly 256 threads and fixed example dimensions. Do not change the launch size without changing its shared-memory/tree assumptions. Inspect error checks, tail bounds and barrier participation. Extend the harness to several row counts and dimensions, reject unsupported layouts, and preserve the declared numerical tolerance. Record compiler/device/runtime and all real validation results.

## C. Improve the baseline

Measure a correctly synchronized warm kernel scope separately from allocation/copies. Compare a legal alternative reduction/layout, then compare with a credible framework/library path at matching semantics. Explain source-level rereads versus HBM traffic and the row-count limit on parallelism. Provide one shape where the change loses. Do not extrapolate a bandwidth result from the Python reference.

## D. Framework/training extension

Using the current official custom-operator tutorial, define schema, shape/dtype/device checks and metadata behavior. Register and test backward against an eager reference, including input and weight gradients, before calling the operator training-ready. Then check a required compile/export path independently. This extension is student work; the standalone CUDA example is not advertised as an integrated PyTorch operator.

## Submit

Include the [report](../../report_template.md), numerical checks, launch/input contract, source change, timings and profiler/sanitizer evidence where available. Without CUDA hardware, complete A and a line-by-line B analysis and label C/D unverified. A numerical or CPU pass never stands in for GPU memory/race validation.
