# L1 source/target causality review — 2026-12-21

The original Checks paragraph did not distinguish later source tokens from later target inputs.
The revised worksheet holds each sequence fixed in turn, checks target-prefix invariance and
includes sensitivity controls. Implementation, tests and slides are unchanged.

- [Before](before.png): original rendered L1 instructions.
- [After](after.png): revised rendered L1 instructions.
- Both captures use the actual Markdown, the same renderer and a 1152 × 1600 viewport, full page.

## Executed evidence

The complete Python block in the lesson ran with NumPy from the lab directory:

```text
later-target change preserves earlier-target logits: True
source change affects first-target logits: True
```

The six existing `test_transformer.py` tests passed. The example also asserts output shape,
finite logits and an observable change at the modified target positions.

Primary source: [Attention Is All You Need v7 §§3.1 and 3.2.3](https://arxiv.org/html/1706.03762v7#S3.SS2.SSS3),
2023-08-02 revision, read 2026-12-21. This is an offline, random pre-LN NumPy teaching fixture.
It does not reproduce the paper's trained post-LN system or establish translation quality,
a complete correctness proof, or streaming-source behavior. Source sensitivity is fixture-specific;
training input/label shifting remains a separate responsibility.
