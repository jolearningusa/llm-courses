# RoPE offset teaching review — 2026-12-12

Actual positions lab handout before/after at the same 1152 × 1600 viewport, full-page height.

| Before | After |
| --- | --- |
| ![Original position tasks](before.png) | ![Common and unequal position shifts](after.png) |

The extracted new example ran on Python 3.9.6 / NumPy 2.0.2 using the provided
`positions.rope` implementation:

```text
original / common shift / unequal shift: -11.172157 -11.172157 -9.850517
```

Common-shift, explicit relative-angle expansion and norm assertions passed; the
unequal-shift score was rejected even though the rotated query retained its norm.
A separate execution checked a four-feature common shift and rejected the reversed
angle sign for the two-feature fixture. Existing L3 suite: 23 tests passed.

Only teaching Markdown, bibliography, README layout and review evidence changed.
No trained model, serving cache, context-length experiment or quality benchmark was
run. The previous context pilot's failures and the separate evaluation protocol remain
unchanged. No slides were edited, so translated twins need no content changes.
