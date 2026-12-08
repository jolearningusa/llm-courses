# BatchNorm mode review — 2026-12-08

Actual L3 README rendered before/after at matching 1152 × 1600 viewport; full-page height
follows content. The extracted Python example ran on Python 3.9.6 / NumPy 2.0.2:

```text
eval alone / with neighbor: 0.999995 0.999995
train with 100 / with 0 / alone: -1.0 0.999995 0.0
```

The example checks evaluation output invariance and unchanged running statistics, then
compares three independent training-mode layers. All three existing BatchNormLayer tests
passed (standardization, finite-difference backward and evaluation statistics). The full
regularization training sweeps were not rerun; no historical accuracy or timing was revised.

| Before | After |
| --- | --- |
| ![Original mode task](before.png) | ![Worked neighbor and mode comparison](after.png) |

This is a one-feature layer fixture using the lab's variance convention, not framework
qualification or reproduction of the original paper's empirical results.
