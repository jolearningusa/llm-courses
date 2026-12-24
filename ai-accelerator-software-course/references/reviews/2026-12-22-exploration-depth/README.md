# L5 exploration-depth review — 2026-12-22

The revision turns the depth-one task into a worked depth/count/witness ledger.
It traces the FIFO visit order, depth-bound checks, distinct-state deduplication
and first-witness return. Implementation, acceptance property, tests and slides
are unchanged.

[Before](before.png) and [after](after.png) show the actual L5 handout rendered
with the same 1152 × 1600 viewport and renderer, full page.

## Observed CPU execution

The complete handout block ran with Python 3.9.6 and assertions enabled:

```text
0 1 1 None
1 2 2 None
2 4 5 ['submit', 'release']
3 5 5 ['submit', 'release']
6 5 5 ['submit', 'release']
invalid-depth controls: rejected
```

Columns are action bound, safe visited states, unsafe visited states and unsafe
witness. All 41 existing tests passed from `labs/` using
`python3 -m unittest discover -s tests -v`. An initial invocation from repository
root failed local imports; the documented lab-directory invocation resolved it.

Primary API reading: [Python 3.12 deque](https://docs.python.org/3.12/library/collections.html#collections.deque),
checked 2026-12-22. Counts and transitions derive from the unchanged course
`experiments.explore`. The abstract graph does not include real callback,
generation, DMA or weak-memory state. No external formal-tool, device or physical
qualification result is claimed; earlier/deferred evidence boundaries are retained.
