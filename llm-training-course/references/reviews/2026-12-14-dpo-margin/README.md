# Reference-adjusted DPO margin review — 2026-12-14

Actual L6 README before/after, matching 1152 × 1600 viewport, full-page height.

| Before | After |
| --- | --- |
| ![Original DPO lab](before.png) | ![Reference-adjusted margin and gradient weights](after.png) |

Extracted worksheet executed against the existing `losses.dpo` in the existing
Python 3.12.16 / NumPy 2.5.4 environment; no install or upgrade. Output:

```text
losses: [1.098612, 0.693147, 0.405465]
gradient magnitudes: [0.333333, 0.25, 0.166667]
```

All margin/loss/gradient assertions passed. Existing L6 suite: seven tests passed,
including finite differences and the bounded bandit regressions. Whole-answer
probabilities are original arithmetic fixtures; no language-model training, new
preference benchmark, dependency qualification or historical-table replacement is
claimed. No implementation or slide changed; translated twins remain untouched.
