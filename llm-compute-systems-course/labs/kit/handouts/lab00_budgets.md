# L0 — Predict resource use before profiling

**Prerequisites:** Python 3.9+, a CPU, and the workload/architecture lectures. Expected student time: 2–4 hours, pending pilot. This is an analytical lab; no GPU speed claim can be derived from it alone.

## 1. Reproduce the reference calculations

Run `python3 budgets.py --demo` from the kit directory. Confirm that the GQA cache example is 4 GiB. Explain why the 32-KV-head case is 16 GiB. Verify that the 4096-cubed GEMM has 137.44 GFLOP and 96 MiB ideal traffic. Keep GiB/MiB separate from decimal GB/TB/s.

## 2. Sweep batch size

Use M = 1, 8, 32, 128 and 4096 with K = N = 4096. Keep the assumed 100 TFLOP/s and 1 TB/s rates fixed. Tabulate work, ideal bytes, intensity and limiting term. Find the first M in your sweep that switches the limiting term. Repeat with compute or bandwidth halved and explain the direction of the change.

The calculator is provided as a reference tool. Write your own sweep/report code or call its functions interactively. Derive the crossover intensity `C/W` with matching units, and compare it to the discrete sweep.

### Worked crossover: the continuous threshold and the sampled sweep

For this exercise only, assume two-byte elements, N = K = 4,096, peak compute
C = 100 TFLOP/s and bandwidth W = 1 TB/s. These rates are classroom inputs, not
device measurements. The helper counts one read of each input and one output write.

With M rows, the ideal arithmetic intensity simplifies to
`I(M) = 2*M*4096**2 / (2*(M*4096 + 4096**2 + M*4096))`
`= M / (1 + M/2048)` FLOP/byte. The rate ratio is
`C/W = 100*10**12 / 10**12 = 100` FLOP/byte. The compute term becomes limiting
when I reaches that ratio. Solving gives M ≥ 204800/1948 ≈ 105.133, so the first
integer M is 106. The first compute-limited entry in the requested sparse sweep
is nevertheless 128; a sampled table does not locate the exact crossover.

Run from the kit directory:

```python
from budgets import gemm

sizes = [1, 8, 32, 128, 4096]
for m in sizes:
    r = gemm(m, 4096, 4096)
    print(m, round(r["arithmetic_intensity"], 3), r["limiting_term"])
assert gemm(105, 4096, 4096)["limiting_term"] == "memory"
assert gemm(106, 4096, 4096)["limiting_term"] == "compute"

for compute, bandwidth, first_integer, first_sample in [
    (100, 1, 106, 128),
    (50, 1, 52, 128),
    (100, 0.5, 222, 4096),
]:
    def regime(m):
        return gemm(m, 4096, 4096, compute_tflops=compute,
                    bandwidth_tbps=bandwidth)["limiting_term"]
    assert regime(first_integer - 1) == "memory"
    assert regime(first_integer) == "compute"
    assert next(m for m in sizes if regime(m) == "compute") == first_sample
```

Expected sweep: intensities 1.000, 7.969, 31.508, 120.471 and 1,365.333 FLOP/byte;
limiting terms memory, memory, memory, compute, compute. Rounding is for display only.
Halving compute lowers the crossover to 52 rows, but the sampled answer stays 128.
Halving bandwidth raises it to 222 rows, and the sampled answer jumps to 4,096.
Neither change describes measured latency; the helper takes the larger of its
ideal math and memory times and excludes launch latency and nonideal traffic.

**Submit:** derive the two changed thresholds and add M = 105, 106, 221 and 222
to your table. Explain why changing the rates does not change arithmetic intensity
for a fixed shape, and why an unchanged sampled crossover can hide a changed bound.
State which bytes are counted before comparing this estimate to a real profile.

Reading: [How To Scale Your Model, Rooflines](https://jax-ml.github.io/scaling-book/roofline/),
compute/bandwidth bounds (checked 2026-12-09). The shapes, thresholds and assertions
above are original arithmetic using the existing calculator, not a hardware benchmark.

## 3. Memory capacity

For four sequences with retained lengths 4096, 8192, 16384 and 32768, calculate logical KV using 32 layers, 8 KV heads, head dimension 128 and BF16. Add an explicitly assumed weight footprint and workspace/headroom, then assess fit under two chosen usable-memory limits. State why this does not predict actual allocator-reserved memory or MLA state.

## 4. Training state

Inspect the 1-billion-parameter, 8-rank stage-0/1/2/3 example. Reconstruct each total by hand. Compare the illustrative 12-byte optimizer/master-copy term with an 8-byte term. Explain which implementation decision could change that term and why you must inspect the framework rather than assume one universal default. Add an activation and transient-gather budget separately.

## 5. Challenge the model

Choose one prediction to falsify later with a GPU trace. Specify workload, measurement scope and the omitted effect most likely to change the result: cache reuse, nonideal bandwidth, launch latency, allocation or communication. Explain why summing all bytes or taking a global maximum may misrepresent a sequence of dependent phases.

## Submit

Use the [report template](../../report_template.md): include the sweep table, memory/sharding calculations, assumptions and three testable predictions. Label every result analytical. Run `python3 -m unittest discover -s tests -v` before submitting any changes to the calculator. Passing these tests establishes reference arithmetic, not hardware efficiency.
