# Direct log-softmax review — 2026-12-15

Actual L0 README before/after, matching 1152 × 1600 viewport, full-page height.

| Before | After |
| --- | --- |
| ![Original classification tasks](before.png) | ![Probability underflow versus finite log loss](after.png) |

The extracted example ran on Python 3.12.16 / NumPy 2.5.4 against the provided
functions, without dependency changes:

```text
probability / log-probability: [[1.0, 0.0]] [[0.0, -2000.0]]
composed loss / direct loss: inf 2000.0
gradient: [[1.0, -1.0]]
```

All loss/gradient/shift assertions passed; the composed log(0) is an intentional
rejected comparison. The existing L0 suite passed all 15 tests. No implementation,
training sweep, historical table or slide was changed. The fixture is finite-logit
float64 evidence, not a claim for all dtypes, nonfinite inputs or arbitrary scales.
