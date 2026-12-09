# Document-mask review — 2026-12-08

Actual L4 README rendered before/after at matching 1152 × 1600 viewport; full-page height
follows content. The extracted Python block executed on Python 3.9.6 / NumPy 2.0.2:

```text
pairs: 136 57 removed: 79
first query of document 2: 150.0 1000.0
```

All mask/position/value assertions passed. The independent 3/2/3 follow-up returned
36 causal, 15 isolated and 21 removed pairs. All six existing L4 tests passed. These
are dense Boolean masks and original uniform-score scalar values, not a trained model,
tokenizer-ID check, efficient attention kernel or measured performance claim.

| Before | After |
| --- | --- |
| ![Original packing task](before.png) | ![Worked document-isolation check](after.png) |

Primary reading/version/date and its scope are in the handout and bibliography.
