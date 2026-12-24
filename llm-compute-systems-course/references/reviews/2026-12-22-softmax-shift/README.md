# L3 softmax shift review — 2026-12-22

The original handout asked for an explanation of stable softmax. The revision adds
worked common-shift rows, independent expected probabilities, intentional naive
failure controls and a scale-change control. Source code, tests and slides are unchanged.

[Before](before.png) and [after](after.png) render the actual handout with the same
1152 × 1600 viewport and renderer, full page.

## Observed CPU execution

The complete handout block ran with Python 3.9.6, assertions enabled:

```text
stable: [0.0, 1.0] [0.268941, 0.731059]
stable: [1000.0, 1001.0] [0.268941, 0.731059]
stable: [-1000.0, -999.0] [0.268941, 0.731059]
naive positive control: OverflowError
naive negative control: denominator 0.0
scaled logits: [0.377541, 0.622459]
```

All three existing `test_reductions.py` tests passed. Primary reading:
[SciPy 1.18.0 softmax Notes](https://docs.scipy.org/doc/scipy-1.18.0/reference/generated/scipy.special.softmax.html#notes),
checked 2026-12-22. This is standard-library course execution, not a SciPy run,
floating-point accuracy theorem, GPU result or performance benchmark. Historical
runtime pins and deferred audit qualifications remain unchanged.
