# L12 ring byte/time ledger — 2026-12-25

The revised handout decomposes its 9.03 ms ring estimate into step count,
per-rank directional traffic, latency and transfer time. It distinguishes payload
from traffic, algorithm from normalized bus bandwidth and small/large-message
terms. Source, tests, historical DDP results and slides are unchanged.

[Before](before.png) and [after](after.png) render the actual L12 handout using
the same renderer and 1152 × 1600 viewport, full page.

## Observed scalar execution

The complete worksheet ran with Python 3.9.6 and assertions enabled:

```text
steps / chunk bytes / sent bytes per rank: 14 32000000 448000000
latency / transfer / total ms: [0.07, 8.96, 9.03]
algorithm / normalized bus GB/s: [28.349945, 49.612403]
equal-term payload bytes: 2000000
```

Both existing `test_distributed.py` ring tests passed. No distributed worker was
launched; the actual Gloo DDP experiment was not rerun or newly qualified.

Primary reading: [NVIDIA nccl-tests performance guide, AllReduce](https://github.com/NVIDIA/nccl-tests/blob/master/doc/PERFORMANCE.md#allreduce),
rolling source checked 2026-12-25. The worksheet's time/rate values are model
arithmetic using declared classroom assumptions, not NCCL/RCCL/GPU observations,
physical fabric throughput or a new distributed-configuration qualification.
Deferred audit evidence boundaries remain unchanged.
