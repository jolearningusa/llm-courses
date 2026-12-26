# L5 PPO clipping directions — 2026-12-26

The new worksheet checks both advantage signs at ratios below, inside and above
the clip interval, plus an always-clamp counterexample. It separates a maximized
surrogate from a minimized loss and local clipping from a hard ratio/KL constraint.
Implementation, tests, slides and historical reference results remain unchanged.

[Before](before.png) and [after](after.png) render the actual L5 README with the
same renderer and 1152 × 1600 viewport, full page.

## Observed CPU autograd execution

The complete block ran on Python 3.12 / PyTorch 2.9.1, float64, assertions enabled:

```text
advantage ratio objective d_objective/d_logp_new
1.0 0.5 0.5 0.5
1.0 1.0 1.0 1.0
1.0 1.5 1.2 0.0
-1.0 0.5 -0.8 0.0
-1.0 1.0 -1.0 -1.0
-1.0 1.5 -1.5 -1.5
always-clamp counterexample: -1.2 instead of -1.5
```

All seven existing `test_rlhf.py` tests passed, including clipped updates,
reward-model checks and the historical toy-training controls.

PyTorch emitted its existing optional-NumPy-bridge warning; no NumPy call or new
package installation was needed. Primary reading: [PPO v2 §3 Eq. 7 / Figure 1](https://arxiv.org/pdf/1707.06347v2#page=3),
2017-08-28 revision, checked 2026-12-26. The original scalar checks avoid clip
boundaries and do not establish a new RL result or general framework qualification.
Deferred audit evidence boundaries are unchanged.
