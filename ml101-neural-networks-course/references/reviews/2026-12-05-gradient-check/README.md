# L0 gradient-check review — 2026-12-05

The lab now includes a runnable MSE gradient check with exact intermediate values and an
intentional factor-of-two error. Screenshots render the actual lab README at the same
1152 × 1600 viewport before and after; full-page height follows content.

| Before | After |
| --- | --- |
| ![Original L0 instructions](before.png) | ![Worked gradient-check instructions](after.png) |

Execution: Python 3.9.6, NumPy 2.0.2. The extracted README example completed; analytic
`[-0.2, -1.2]`, loss approximately `1.06`, relative errors `2.27e-12`, `1.44e-11`,
`2.92e-10` at epsilon `1e-4`, `1e-5`, `1e-6`; intentional wrong gradient error `0.3333333336`.
All 15 existing L0 tests passed. The suite emitted nine NumPy matmul RuntimeWarnings;
the same nine warnings also occur on unchanged main (all 15 baseline tests pass).
The small fixture does not qualify other labs or prove arbitrary-input gradient correctness.
