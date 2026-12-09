# Lost-interrupt review — 2026-12-09

Actual L1 handout before/after at matching 1152 × 1600 viewport; full-page height follows
content. The extracted standard-library example ran on Python 3.9.6 and produced:

```text
timed-out done False 1 1
polled done True 1 1
reaped reaped True 0 0
output hex: 0001feff
```

Assertions checked the timeout, rejected early read, existing single completion, unchanged
clock during polling, zero-time wait after observation, pin release, copied bytes and final
invariants. All 24 existing virtual-accelerator tests passed. No device or Metal run occurred.

| Before | After |
| --- | --- |
| ![Original lost-IRQ task](before.png) | ![Worked observation and reap trace](after.png) |

This models one lost-notification path, not a universal timeout policy or real DMA guarantee.
Primary reading/date are recorded in the handout and bibliography.
