# L8 CLIP pair alignment review — 2026-12-24

The worksheet contrasts aligned inputs, a text-only permutation and a joint
permutation, then computes explicit remapped row/column targets. It explains the
provided helpers' diagonal convention and the need to retain pair identities.
Implementation, tests, slides and historical toy-training results are unchanged.

[Before](before.png) and [after](after.png) render the actual L8 README with the
same renderer and 1152 × 1600 viewport, full page.

## Observed NumPy execution

The complete worksheet ran in the existing Python 3.12 NumPy environment:

```text
aligned / text-only shuffle / joint shuffle: [0.239545, 2.239545, 0.239545]
explicit remapped-target loss: 0.239545
```

Assertions also checked the logit matrix and diagonal-index retrieval controls.
All nine existing `test_vit_clip.py` tests passed, including numerical gradients
and the existing toy-training check.

Primary reading: [CLIP v1 §2.3 and Figure 3](https://arxiv.org/html/2103.00020v1#S2.SS3),
2021-02-26 revision, read 2026-12-24. These are original three-vector CPU controls,
not a checkpoint evaluation, paper training reproduction, multi-positive policy
or new retrieval-quality result. Deferred audit evidence boundaries are retained.
