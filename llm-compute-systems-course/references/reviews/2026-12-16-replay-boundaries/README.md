# Replay iteration-boundary review — 2026-12-16

Actual L8 handout before/after at the same 1152 × 1600 viewport, full-page height.

| Before | After |
| --- | --- |
| ![Original replay assignment](before.png) | ![Two-request iteration and visibility trace](after.png) |

The extracted worksheet executed against the existing replay function on Python 3.12:

```text
A TTFT / completion ms: 6.0 9.0
B TTFT / completion ms: 8.0 8.0
```

All iteration, token-conservation, latency and undefined-TPOT assertions passed.
The existing scheduling suite passed all three tests. No implementation, dependency,
historical result or slide changed. Costs are constructed virtual time, not measured
CPU inference, GPU or production-serving latency. vLLM documentation supplies a
mechanism comparison; this reference does not implement its scheduling policy.
