# L8 — Replay scheduling and budget disaggregation

**Released:** standard-library deterministic virtual-time simulation, plus analytical KV-transfer calculator. **Not run:** actual serving or split GPU cluster. Estimated 5–8 hours, student pilot pending.

From `labs/kit/` run `python3 scheduling_lab.py > scheduling-model.json` and the unit suite. Optional `--workload arrivals.json` accepts an array of `{id, arrival_s, prompt_tokens, output_tokens}` with unique IDs, finite nonnegative arrivals and positive integer token lengths. Costs in the output are constructed assumptions, not fitted hardware measurements.

## A. Chunking experiment

Predict which request will suffer an extended token gap when a long prompt arrives. Inspect the complete reference, then independently calculate the single-request timeline used in the test. Compare chunk budget 32 with an effectively unbounded budget on identical arrivals and one simulated colocated engine. At each iteration, requests already ready for decode emit one token, and pending prompts consume the prefill budget in arrival order. All outputs become visible at iteration end. Arrivals during a running iteration are noticed at the next boundary.

Check emitted-token conservation and nonnegative latencies. Report TTFT, per-request mean TPOT (undefined for one output token), completion time and iteration count. The model drains a finite workload, has no KV-capacity/cancellation/failure constraint, and reports zero failures by construction. It cannot establish production starvation freedom, throughput capacity or GPU overlap. Student task: add deadlines/rejections and account for every offered request rather than discarding slow requests.

## A1. Worked iteration boundaries: prompt completion precedes decode

Before comparing chunk budgets, trace this original two-request workload under the
provided `replay` contract. A arrives at 0 ms with one prompt token and two output
tokens. B arrives at 1 ms with one prompt token and one output token. Set the
prefill budget to one token, iteration overhead to 1 ms, prefill cost to 1 ms/token,
and decode cost to 2 ms per iteration with any decode work (zero extra per request).
These are invented virtual-time costs, not hardware timings.

| Iteration | Start → end (ms) | Decode-ready at start | Prefill work | Output visible at end |
| --- | --- | --- | --- | --- |
| 1 | 0 → 2 | none | A: one token | none |
| 2 | 2 → 6 | A | B: one token | A token 1 |
| 3 | 6 → 9 | A and B | none | A token 2, B token 1 |

B arrives during iteration 1 and is admitted at the 2 ms boundary. The model takes
its decode-ready snapshot **before** consuming that iteration's prefill budget, so
B does not emit at 6 ms just because its prompt completes then. A's first token is
also visible only at the end of iteration 2, including B's prefill cost.

Run from `labs/kit/` using the existing simulator:

```python
from math import isclose
from scheduling_lab import replay

workload = [dict(id='A', arrival_s=0., prompt_tokens=1, output_tokens=2),
            dict(id='B', arrival_s=0.001, prompt_tokens=1, output_tokens=1)]
result = replay(workload, chunk=1, prefill_s_per_token=0.001,
                decode_base_s=0.002, decode_s_per_request=0., iteration_s=0.001)
rows = {row['id']: row for row in result['requests']}
assert result['iterations'] == 3 and isclose(result['elapsed_s'], 0.009)
assert sum(row['emitted_tokens'] for row in rows.values()) == 3
assert isclose(rows['A']['ttft_s'], 0.006)
assert isclose(rows['A']['completion_s'], 0.009)
assert isclose(rows['A']['tpot_s'], 0.003)
assert isclose(rows['B']['ttft_s'], 0.008)
assert isclose(rows['B']['completion_s'], 0.008)
assert rows['B']['tpot_s'] is None
for name in ('A', 'B'):
    row = rows[name]
    print(name, 'TTFT / completion ms:',
          round(1000*row['ttft_s'], 6), round(1000*row['completion_s'], 6))
```

**Submit:** derive each iteration cost and both latency rows. B finishes at absolute
9 ms but arrived at 1 ms, so its reported completion latency is 8 ms. Its TPOT is
undefined, not zero: a single output token has no consecutive-token interval.
Explain why this finite replay's zero failure count says nothing about an overloaded
service's admission capacity. Then proceed to A's chunk-size interference experiment.

Reading comparison checked 2026-12-16: [vLLM chunked prefill](https://docs.vllm.ai/en/latest/configuration/optimization/#chunked-prefill)
describes batching decode and prefill work under token budgets. This lab's separate
prefill budget, fixed decode cost and boundary/visibility rules are teaching choices
in `scheduling_lab.py`, not an implementation of vLLM's scheduler. No engine, model,
GPU throughput or production latency is measured by the trace.

## B. Transfer versus recompute

Use `transfer_seconds` to reproduce 512 MiB at assumed effective 50 GB/s plus 1 ms = 11.737 ms. Compare 10/50/100 GB/s and prefill-recompute assumptions 5/20/100 ms. Separate transfer, conversion, registration/queue overhead and missing-prefix compute. This is an analytical budget, not a full disaggregated-cluster simulation. Explain one case where recomputation wins and one where compatible transfer could win.

## C. Equal-resource experiment protocol

For an actual deployment, compare **two colocated workers** against **one prefill + one decode worker** with the same device count, total memory, topology and offered arrivals. Pin engines/connectors/model/tokenizer/dtype, precision and parallel layouts. Define SLOs before running, for example TTFT ≤200 ms and TPOT ≤30 ms; these are example targets, not measured capability. Include warmup separately, fixed observation window and drain policy. Record offered/completed/rejected/failed/timed-out/unfinished counts, goodput under both SLOs, queue time by stage, transfer bytes/time, recomputation and numerical checks. Inspect actual connector compatibility and failure handling.

Without hardware, submit a two-resource stage-capacity/queue ledger and the B sensitivity table with “not measured” deployment cells. Do not compare the one-engine replay directly against an imagined two-device split or claim a break-even calculation proves end-to-end speedup. Submit raw simulation JSON and [report](../../report_template.md).
