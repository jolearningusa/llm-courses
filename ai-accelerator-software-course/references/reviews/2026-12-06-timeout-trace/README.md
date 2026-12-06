# L3 ownership review — 2026-12-06

Actual handout rendered before/after at matching 1152 × 1600 viewport; full-page height
follows content. The executable trace was extracted from the handout and run on Python 3.9.6.
It produced all six expected state/pin rows; timeout, in-flight cancellation, early free and
no-reap read were rejected. Completed output equals `abcd`; both paths reap before freeing
and satisfy the model invariants. The existing virtual-accelerator tests also passed.

| Before | After |
| --- | --- |
| ![Original ownership tasks](before.png) | ![Worked timeout and cancellation trace](after.png) |

This is deterministic CPU functional evidence. No real DMA, driver, reset, Metal or physical
qualification was performed; the separate existing Metal pilot remains unchanged.
