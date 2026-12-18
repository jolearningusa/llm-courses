# L2 generation reuse worksheet review — 2026-12-16

Before/after screenshots render the actual Markdown handout at the same 1152 × 1600 viewport, full-page height. The new table and executable trace make same-cookie identity and buffer ownership assessable.

The Python 3.12 standard-library worksheet was extracted from the handout and executed against the unchanged reference model, with assertions enabled:

```text
old / new tickets: (0, 7) (1, 7)
stale rejected; new inflight pins preserved: (1, 1)
new result after reap: b'WXYZ'
```

The running ticket, command state, two pin counts and destination bytes remain unchanged after the stale event. The new command then completes and reaps successfully. Existing lab suite: `python3 -m unittest discover -s tests -v` from `labs/`, 41 tests passed. An initial discovery invocation from the parent directory found no tests; the documented invocation above is the actual suite result.

The snapshot reads simulator internals to inspect pinned output; it is not a permitted host memory operation. Reset assumes successful quiescence. No physical reset, DMA isolation, firmware image, driver or hardware qualification was executed. Primary-source comparison and access date appear in the handout and bibliography; prior target qualification status stays unchanged.
