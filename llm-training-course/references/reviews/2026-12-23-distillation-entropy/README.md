# L8 distillation entropy review — 2026-12-23

The revised lesson distinguishes soft cross-entropy from KL using matched and
perturbed students at two temperatures. It explains the frozen-teacher entropy
offset, soft-only T² weighting, mixed-loss limitation and cross-temperature
comparison. Helpers, tests, slides and historical reference results are unchanged.

[Before](before.png) and [after](after.png) render the actual L8 README with the
same renderer and 1152 × 1600 viewport, full page.

## Observed NumPy execution

The complete lesson block ran with the existing Python 3.12 NumPy environment:

```text
T case CE H KL gradient_norm
1.0 match 0.897946 0.897946 0.0 0.0
1.0 perturbed 0.907151 0.897946 0.009205 0.084107
4.0 match 1.082368 1.082368 0.0 0.0
4.0 perturbed 1.082911 1.082368 0.000543 0.005027
cross-temperature raw-CE comparison reverses match quality: True
```

All 11 existing `test_kd.py` tests passed. Primary reading:
[SciPy 1.18.0 entropy Notes](https://docs.scipy.org/doc/scipy-1.18.0/reference/generated/scipy.stats.entropy.html#notes),
checked 2026-12-23. This execution uses course NumPy helpers, not SciPy, a new
classifier training run, package qualification or a model-quality evaluation.
Deferred audit qualification boundaries remain unchanged.
