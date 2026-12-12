# Dropout mask teaching review — 2026-12-12

Actual L3 README before/after, matching 1152 × 1600 viewport with full-page height.

| Before | After |
| --- | --- |
| ![Original L3 handout](before.png) | ![Forward/backward mask worksheet](after.png) |

Executed the extracted new NumPy block on Python 3.9.6 / NumPy 2.0.2. The sampled
training output was `[[4,4,0,0],[4,4,4,4]]`; corresponding input gradients were
`[[4/3,8/3,0,0],[20/3,8,28/3,32/3]]` within floating-point tolerance. Evaluation
forward/backward identity assertions passed. The exercise deliberately does not claim
that a small sampled batch must equal its expected mean.

The existing L3 unittest suite passed all 11 tests, including its regularization
experiments. The large-learning-rate experiment emitted overflow/invalid-value warnings
while testing divergence of the plain network; the suite completed successfully.
No source implementation, dependency, historical table or slide was changed. PyTorch
was read as a primary API reference, not installed or executed. This manual layer's
single saved mask is not a framework autograd-lifetime claim.
