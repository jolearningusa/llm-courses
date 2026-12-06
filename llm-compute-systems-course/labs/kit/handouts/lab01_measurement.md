# L1 — Measurement and host data paths

**Released path:** CPU timing and analytical pipeline/interval exercises. Python 3.9+, standard library only. A CUDA trace extension is specified below but is not supplied or GPU-validated by this kit. Expected time: 3–5 hours, pending a student pilot.

## A. Measure actual CPU work

From the kit directory, run:

```sh
python3 measurement.py --iterations 20000 --repeats 15 --warmup 3
python3 measurement.py --iterations 40000 --repeats 15 --warmup 3
python3 -m unittest discover -s tests -v
```

Save the JSON records. Explain what the wall timer includes, why the scalar loop is not a GEMM/GPU benchmark, and what the warmup excludes. Compare raw samples, median and nearest-rank p95. Do not assert a fixed scaling factor; record process/thermal interference and small-sample limits. Add a comparison that changes an implementation detail while preserving the checksum, then measure it with `benchmark`.

### Worked check: what does p95 mean with 15 samples?

The kit's `summarize` sorts the samples and takes the **one-based** rank
`ceil(0.95 * n)` for p95 (Python index `ceil(0.95 * n) - 1`). With the recommended
15 repeats, that is rank 15: the maximum sample. A single slow observation can
therefore set the reported p95. Keep the raw samples and name the estimator.

Run this from the kit directory. These arrays are **constructed teaching data in seconds**,
not timings collected from the CPU or a GPU:

```python
from math import ceil
from measurement import summarize

fixtures = {
    "15 samples, one slow": [0.001] * 14 + [0.020],
    "20 samples, one slow": [0.001] * 19 + [0.020],
}
for label, samples in fixtures.items():
    result = summarize(samples)
    rank = ceil(0.95 * len(samples))
    median_ms = 1000 * result["median_seconds"]
    p95_ms = 1000 * result["p95_nearest_rank_seconds"]
    print(label, "rank", rank, "median_ms", median_ms, "p95_ms", p95_ms)
    assert result["samples_seconds"] == samples  # raw order is retained
    assert median_ms == 1.0
    assert p95_ms == (20.0 if len(samples) == 15 else 1.0)
```

| Constructed sample set | Rank | Median | Nearest-rank p95 | Maximum |
| --- | --- | --- | --- | --- |
| 14 × 1 ms, 1 × 20 ms | 15 | 1 ms | 20 ms | 20 ms |
| 19 × 1 ms, 1 × 20 ms | 19 | 1 ms | 1 ms | 20 ms |

For 20 samples, 19/20 observations are already at or below 1 ms. The lower p95
in the second row is an arithmetic consequence of this sample set and estimator;
it is not evidence of an implementation speedup or a stable population tail.
Interpolated percentile methods can give different values. Python's
[`statistics.quantiles`](https://docs.python.org/3.14/library/statistics.html#statistics.quantiles)
documents its own methods; it is not the function this kit uses. Reading checked 2026-12-06.

**Submit:** compute the rank by hand and explain both rows. Change the second fixture to
18 fast and two slow samples; the p95 becomes 20 ms at rank 19. Explain why simply reporting
“p95 improved” without sample count, raw data and method would mislead a reader. For actual
measurements, keep the timed work/output check fixed, collect repeated runs, retain unusual
samples and investigate them before deciding whether a difference is useful. More samples
alone do not remove systematic measurement bias.

The actual `benchmark` uses [`time.perf_counter`](https://docs.python.org/3.14/library/time.html#time.perf_counter)
(official Python 3.14 docs, checked 2026-12-06), an elapsed-time counter that includes sleep;
it is not process CPU time. Warmup calls run outside the recorded samples. This explanation
and the arrays above add no measured latency, GPU utilization or device-performance claim.

## B. Reason about overlapping intervals

The output includes deliberately constructed intervals in milliseconds: copy 0–4, kernel A 2–7, kernel B 8–10. Their union covers 9 ms of a 10 ms window even though their durations sum to 11 ms. Explain the uncovered interval. Construct a nested-overlap case and one clipped by the observation window; verify the helper result by drawing a timeline.

These intervals are analytical teaching fixtures, not observed device activity. Union coverage does not prove why an interval is uncovered or identify the critical path. Describe the stream, dependency and CPU events needed for causal attribution.

## C. Host pipeline budget

Assume CPU preparation takes 6 ms, transfer 2 ms and compute 4 ms per item. Derive serial latency, ideal steady-state period, and the effect of reducing compute to 2 ms. Then make CPU preparation variable (2, 2, 14 ms repeating). Explain how prefetch depth can change jitter without eliminating the long-run preparation bottleneck, and why queue storage matters.

## D. Optional real-device extension

On a supported CUDA host, obtain your own focused timeline and follow the official CUDA/Nsight guides in the bibliography. Measure unprofiled completed-operation wall time separately from device events, compilation/warmup and profiler runs. Inspect one suspected preparation, transfer, launch or allocation gap. Change one mechanism at a time and verify output and buffer lifetimes. Record exact hardware/software and commands; never substitute the constructed intervals above for a collected profile.

Without hardware, submit A–C and explicitly identify the missing evidence for D. A CPU analytical submission is a complete version of the released path, not proof of CUDA performance.

## Submit

Use the [report template](../../report_template.md). Include raw JSON, environment, work boundaries, output checks, interval diagrams, pipeline assumptions and one falsifiable starvation hypothesis. Compare the alleged gain with timing dispersion. Passing unit tests checks accounting and warmup logic; it does not guarantee a representative benchmark.
