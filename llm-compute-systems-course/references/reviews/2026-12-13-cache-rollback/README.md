# Failed-admission ownership review — 2026-12-13

Actual L7 handout before/after, same 1152 × 1600 viewport, full-page height.

| Before | After |
| --- | --- |
| ![Original cache handout](before.png) | ![Partial admission and reference rollback](after.png) |

The extracted worksheet ran on Python 3.9.6 against the existing logical cache.
Before failure: resident/pinned/references/live = 1/1/1/1. After B's failed
three-block admission: 2/1/1/1. B has no request entry; resident refcounts are [0,1].
After releasing A, C admits two different full blocks with zero matches; releasing C
leaves 2/0/0/0. All assertions and all three existing cache tests passed.

No implementation, dependencies, historical result or slide was changed. The model
stores no KV tensors: retained keys after failure are not computed-engine cache
state. The vLLM design is a source comparison, not a runtime execution or allocator
qualification. No TTFT or physical memory measurement was run.
