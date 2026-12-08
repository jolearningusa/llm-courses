# L1 percentile review — 2026-12-06

Actual measurement handout rendered before/after at the same 1152 × 1600 viewport;
full-page height follows content. The Python block was extracted from the handout and
executed on Python 3.9.6 against the existing measurement helper. It printed:

```text
15 samples, one slow rank 15 median_ms 1.0 p95_ms 20.0
20 samples, one slow rank 19 median_ms 1.0 p95_ms 1.0
```

Both row assertions and preserved-raw-order checks passed. The follow-up fixture with
18 fast and two slow observations returned 0.020 seconds at p95. All four existing
measurement tests passed, including the controlled-clock warmup check.

| Before | After |
| --- | --- |
| ![Original measurement handout](before.png) | ![Worked nearest-rank interpretation](after.png) |

The durations are synthetic classroom values, not measured CPU/GPU samples. Existing
implementation and historical results remain unchanged. Primary source links, documentation
version and reading date are in the handout/bibliography; Python 3.14 reading is not a runtime upgrade.
