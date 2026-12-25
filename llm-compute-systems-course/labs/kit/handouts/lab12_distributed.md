# L12 — Distributed updates and exposed communication

**Released:** actual two-process CPU Gloo DDP correctness experiment and analytical ring model. **Unverified extension:** accelerator FSDP2/NCCL/RCCL memory and overlap. Python 3.12 / torch 2.9.1; local process communication is required. Estimated 5–8 hours, student pilot pending.

From `labs/kit/` with the pinned PyTorch environment:

```sh
python3 distributed_lab.py > ddp-cpu.json
python3 distributed_lab.py --rank-delay 0.02 > ddp-skew.json
python3 -m unittest discover -s tests -v
```

## A. Preserve training semantics

Inspect the complete reference before changing it. Each rank receives the same initialization and global data fixture, takes a disjoint 16-example shard and uses mean loss. Over three SGD steps, DDP averaged gradients must match a full 32-example reference (rtol 1e-5, atol 1e-6). The program asserts each parameter comparison. Explain why equal shard sizes make this correct. Student task: design weighted loss normalization for unequal token counts; do not apply an unweighted mean of means.

Record backend, process count, PyTorch version, data coverage and parameter error. The local CPU run validates DDP semantics, not FSDP or GPU performance. The program requires exactly two ranks and contains no dropout/BatchNorm; do not extend its equivalence claim to rank-dependent stochastic layers without controlling their behavior.

## B. Latency and skew

Compare raw maximum-rank step wall times with and without an injected 20 ms sleep on rank 1. These include CPU dispatch, autograd and update; startup and the alignment barrier are excluded. They cannot isolate collective duration. Reproduce the ring estimate for eight ranks and 256 MB/rank: 9.03 ms under assumed 5 µs/step and 50 GB/s. Compare small/large messages. Keep this estimate separate from measured Gloo timings; model parameters are classroom assumptions.

## B1. Worked ring ledger: payload is not bytes sent per rank

In `ring_seconds`, S is the size of **one rank's full tensor**, not the sum of all
rank inputs. The idealized ring has p−1 reduce-scatter steps and p−1 all-gather
steps; each sends S/p bytes per rank. Each rank therefore sends
`2*(p-1)*S/p` bytes and receives the same amount. Count one direction for the
transfer term; do not add sent and received bytes and then divide by the same
assumed full-duplex directional bandwidth.

For p=8, S=256 decimal MB, per-step latency 5 microseconds and directional
bandwidth 50 decimal GB/s:

| Quantity | Value |
| --- | --- |
| Steps / bytes sent per step per rank | 14 / 32 MB |
| Total sent per rank | 448 MB |
| Sum of sent bytes across eight ranks | 3.584 GB |
| Startup term `14*5 us` | 0.07 ms |
| Transfer term `448 MB / 50 GB/s` | 8.96 ms |
| Total model estimate | 9.03 ms |

Run from `labs/kit/` with standard-library Python and assertions enabled; no
PyTorch installation or distributed process launch is needed for this helper:

```python
import math
from distributed_lab import ring_seconds

p, size = 8, 256_000_000  # Each rank contributes a tensor of size bytes.
latency, bandwidth = 5e-6, 50e9  # Assumptions: seconds/step, bytes/second.
steps = 2 * (p - 1)
chunk = size / p
sent_per_rank = steps * chunk
latency_time = steps * latency
transfer_time = sent_per_rank / bandwidth
total = ring_seconds(p, size, latency, bandwidth)
assert math.isclose(total, latency_time + transfer_time)
assert sent_per_rank == 448_000_000
assert p * sent_per_rank == 3_584_000_000
assert math.isclose(total, 0.00903)
algorithm_bw = size / total
bus_bw = algorithm_bw * 2 * (p - 1) / p
assert math.isclose(bus_bw, sent_per_rank / total)
assert bus_bw < bandwidth  # This time also includes startup latency.
print('steps / chunk bytes / sent bytes per rank:', steps, int(chunk), int(sent_per_rank))
print('latency / transfer / total ms:',
      [round(t * 1000, 6) for t in (latency_time, transfer_time, total)])
print('algorithm / normalized bus GB/s:',
      [round(b / 1e9, 6) for b in (algorithm_bw, bus_bw)])

# For p > 1, the two time terms match when size = p * latency * bandwidth.
crossover = p * latency * bandwidth
assert math.isclose(crossover, 2_000_000)
assert math.isclose(ring_seconds(p, crossover, latency, bandwidth), 2 * latency_time)
assert ring_seconds(1, size, latency, bandwidth) == 0
print('equal-term payload bytes:', int(crossover))
```

`S/total` is algorithm bandwidth. Multiplying by `2*(p-1)/p` gives the allreduce
bus-bandwidth normalization used by NCCL tests. Here these are **derived model
rates**, not observed NCCL measurements or aggregate fabric throughput. The
normalized rate is slightly below the supplied bandwidth because the total time
also includes latency. Under these fixed assumptions, payloads below 2 MB have
a larger startup than transfer term; above 2 MB the transfer term is larger.

**Submit:** derive the equal-term payload and explain why it applies only for
p>1 (the one-rank model has no communication). Compute the wrong answer obtained
by substituting the cluster's summed input size for S. Distinguish MB/GB from
MiB/GiB and state whether your byte total is per rank, all ranks, sent, or received.
This model omits topology, contention, reduction compute, protocol/chunking choices,
software dispatch and overlap with training. Keep Part A's actual Gloo update
experiment and its timing scope separate; this worksheet does not rerun it.

Primary reading checked 2026-12-25: [NVIDIA nccl-tests performance guide, AllReduce](https://github.com/NVIDIA/nccl-tests/blob/master/doc/PERFORMANCE.md#allreduce),
rolling official documentation, algorithm/bus-bandwidth definitions. Exact latency
terms and classroom rates derive from the unchanged course helper. No NCCL/RCCL,
GPU timing or distributed-configuration qualification is claimed.

## C. GPU extension or analytical alternative

At fixed effective batch, compare DDP with FSDP2 on 2–8 supported accelerators. Follow the selected-release FSDP2 tutorial: shard blocks then root, record mixed-precision and reshard policy, initialize compatible optimizer state, and verify updates. Record persistent and peak allocated/reserved memory, group size, all-gather/reduce-scatter bytes, rank placement and maximum-rank step time. Vary group/bucket size once and inspect a trace for exposed waits and rank skew. Run NCCL on supported NVIDIA hardware or RCCL on supported AMD hardware; record software/driver/fabric versions.

Without accelerators, use L0 state accounting plus the lecture timeline: show ideal per-rank persistent storage, add gathered layers/activations/prefetch buffers, identify a possible peak, and derive an exposed-communication example. Explicitly label the result analytical. No accelerator launcher or benchmark is advertised as validated here.

Submit both CPU JSON files, correctness explanation, accounting table and [report](../../report_template.md). Instructor diagnostic: a faster step after reducing effective batch is not a matched training improvement; a Gloo pass is not an NCCL/RCCL pass.
