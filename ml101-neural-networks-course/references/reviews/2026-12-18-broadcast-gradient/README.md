# L1 reused/broadcast gradient worksheet — 2026-12-18

Before/after images render the actual affected README at the same 1152 × 1600 viewport, full-page height. The exercise separates gradient contributions along two edges to one reused value from summation across broadcast rows.

Extracted worksheet ran with assertions enabled against the existing NumPy `Tensor`:

```text
sum loss / bias gradient: 2251.0 [78.0, 144.0]
missing edge / wrong average: [39.0, 72.0] [26.0, 48.0]
element-mean bias gradient: [13.0, 24.0]
```

Existing L1 suite, `python -m unittest` from `labs/L1_autograd_mlp/`: 17 tests passed, covering the autograd/MLP and gradient diagnostic controls. No implementation or test changed. This engine resets reachable gradients per backward call; the example does not claim cross-call accumulation semantics for other frameworks.

These are fixed CPU arithmetic checks with NumPy, not trained-model quality or general operator certification. The source/access date is in the lesson and bibliography. Existing benchmark results, dependency pins and deferred audit qualification remain unchanged.
