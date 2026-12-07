# Lab 13 judge-calibration review — 2026-12-07

The actual handout rendered before/after at matching 1152 × 1600 viewport; full-page
height follows content. The new standalone Python block was extracted from the handout
and executed on Python 3.9.6 with exact Fraction arithmetic:

```text
always-pass accuracy 9/10 kappa 0 TPR 1 TNR 0
one failure caught accuracy 19/20 kappa 9/14 TPR 1 TNR 1/2
```

Both assertion groups passed. The existing calibration file still has 30 valid pass/fail
labels and is unchanged. This is original synthetic arithmetic, not a model judge run.
No package installation or API calls were made. The existing student TODOs were preserved;
the full Lab 13 autograder/calibration workflow was not claimed as passing or executed.

| Before | After |
| --- | --- |
| ![Original calibration task](before.png) | ![Worked class-imbalance and kappa exercise](after.png) |

The reading version/date and formula scope are recorded in the handout and bibliography.
Deferred memory-quality qualification remains unchanged.
