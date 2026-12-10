# Response-token weighting review — 2026-12-10

Actual L3 README before/after, matching 1152 × 1600 viewport, full-page content height.
The extracted standard-library example ran on Python 3.9.6 with exact Fraction arithmetic:

```text
pooled / mean of means: 3/2 2
resplit pooled / mean of means: 3/2 18/7
```

Assertions passed for both partitions and the invariant pooled mean. The existing
model.py masked-loss contract and aggregation test were inspected, not changed.
PyTorch is absent from the default interpreter: the model-level SFT suite and historical
training sweeps were not run or claimed as passing. No dependency was installed or upgraded.

| Before | After |
| --- | --- |
| ![Original aggregation task](before.png) | ![Worked response-token weighting](after.png) |

Synthetic losses are not model outputs; distributed update scaling remains a separate
validation question. Primary reading/version/date are in the lab and bibliography.
