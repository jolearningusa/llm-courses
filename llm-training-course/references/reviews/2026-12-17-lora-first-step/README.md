# LoRA first-step worksheet review — 2026-12-17

Actual L4 README rendered before/after at the same 1152 × 1600 viewport, full-page height. The new derivation and table explain why zero B permits an initial B gradient while both-zero factors do not.

Extracted Python worksheet executed with assertions enabled against the unchanged `LoRALinear` using the existing NumPy environment:

```text
first gA / gB: [[0.0, 0.0]] [[-1.0], [1.0]]
next gA: [[-0.18000000000000002, 0.0]]
both-zero gradients vanish; both-nonzero output: [[1.0, 1.0]]
```

`python -m unittest test_lora_nf4.py` from L4: nine tests passed, including finite-difference gradients, merge equivalence and rank-fit checks. The decimal representation of -0.18 is floating-point rounding; the assertion uses a tolerance.

This is a constructed one-example SGD fixture, not paper benchmark reproduction or a QLoRA/model training result. Fixed A is chosen for arithmetic; source initialization remains Gaussian A/zero B. References and access date appear in the handout and bibliography. No tested dependency pin, historical result or qualification status changed.
