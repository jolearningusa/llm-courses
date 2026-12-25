# L4 max-pooling tie review — 2026-12-24

The new worksheet distinguishes an equal-split subgradient at a max-pooling tie
from smooth-case finite differences. It derives the tied coordinate differences
and includes a unique-maximum positive control. Implementation, tests and slides
are unchanged.

[Before](before.png) and [after](after.png) render the actual L4 README with the
same renderer and 1152 × 1600 viewport, full page.

## Observed NumPy execution

The complete worksheet ran in the existing Python 3.12 NumPy environment:

```text
tied backward: [0.25, 0.25, 0.25, 0.25]
tied coordinate differences: [0.5, 0.5, 0.5, 0.5]
unique-maximum control matches finite differences: True
```

All 10 existing CNN lab tests passed (`python -m unittest -v`), including the
existing finite-difference and training controls.

Primary reading: [PyTorch 2.9 torch.amax Notes](https://docs.pytorch.org/docs/2.9/generated/torch.amax.html),
checked 2026-12-24. These values come from the unchanged NumPy MaxPool2d layer,
not PyTorch execution or a PyTorch MaxPool2d equivalence claim. No new benchmark,
framework qualification or deferred audit result is claimed.
