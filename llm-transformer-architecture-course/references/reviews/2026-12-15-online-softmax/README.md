# Online-softmax rescaling review — 2026-12-15

Actual L5 README before/after at the same 1152 × 1600 viewport, full-page height.

| Before | After |
| --- | --- |
| ![Original attention tasks](before.png) | ![Running-maximum rescaling example](after.png) |

Extracted worksheet ran on Python 3.12.16 / NumPy 2.5.4 against the existing function:

```text
scale / denominator / numerator: 0.5 1.5 25.0
correct / omitted rescaling: 16.666667 15.0
```

Both block sizes and paired noncausal K/V permutation matched 50/3. A separate
in-memory copy of the actual function, with both old-state rescalings omitted,
returned [15,15] and was rejected against the original. Repository code stayed intact.
All ten existing attention tests passed. No dependency or historical result changed.

The primary paper is FlashAttention (2022), arXiv revision v2, not the later
FlashAttention-2 algorithm. The fixture establishes bounded CPU forward arithmetic,
not GPU timing, fused backward memory, serving-cache behavior or learned context
quality. No slides were edited; translated twins remain unchanged.
