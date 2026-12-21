# L2 normalized exact deduplication review — 2026-12-20

Actual affected README before/after, same 1152 × 1600 viewport and full-page height. Corrects the byte-for-byte-only claim and makes normalization, digit count and first-representative selection explicit.

Extracted standard-library worksheet ran on Python 3.12 with assertions enabled:

```text
byte-equal unique / normalized unique: 4 3
retained original IDs: [0, 2, 3] after reorder: [1, 2, 3]
distinct numeric claims normalize to: revenue 00 million
```

The examples have equal normalized text by construction; this tests the declared input transformation and retained representative, not semantic equivalence. The literal string-equality control and digit-count control distinguish the concepts.

Existing L2 suite: `python -m unittest test_data_pipeline.py`, ten tests passed. No implementation, tests, data, dependency or historical funnel result changed. The pinned CCNet source was verified via GitHub's contents API after the immutable raw URL failed in the web reader; the course normalizer is explicitly distinguished from upstream punctuation/spacing rules.

Fixed synthetic strings only. No corpus/model quality, upstream reproduction or deferred audit qualification is claimed.
