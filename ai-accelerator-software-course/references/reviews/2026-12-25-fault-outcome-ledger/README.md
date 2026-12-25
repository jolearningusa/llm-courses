# L4 fault-outcome ledger — 2026-12-25

The revised handout compares successful completion, error completion and a hang
at the host-cleanup boundary. A nonzero destination sentinel checks unchanged
output, rejection controls check pinned ownership, and a subsequent healthy copy
checks usable recovery after each legal cleanup path. Source, tests and slides
are unchanged.

[Before](before.png) and [after](after.png) render the actual L4 handout with the
same renderer and 1152 × 1600 viewport, full page.

## Observed CPU execution

The complete worksheet ran with Python 3.9.6 and assertions enabled:

```text
none done READY done pins 1 1
dma_error error READY error pins 1 1
hang timeout FAULT inflight pins 1 1
post-cleanup healthy-copy controls: 3 passed
```

All 41 existing accelerator tests passed from `labs/` with
`python3 -m unittest discover -s tests -v`. The negative controls reject early
read/free in every row and reap without a terminal completion for the hang.

Primary lifetime reading: [Linux DMA Engine API, Further APIs](https://docs.kernel.org/driver-api/dmaengine/client.html#further-apis),
rolling source checked 2026-12-25. Its asynchronous-termination synchronization
boundary is distinct from the simulator's specific error and reset rules.
`Device.reset` assumes successful quiescence; this is not a physical DMA cessation
proof, real fault injection, firmware/driver validation or additional Metal
qualification. Existing and deferred evidence boundaries remain intact.
