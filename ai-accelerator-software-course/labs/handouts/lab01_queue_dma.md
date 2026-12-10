# L1 — Queues, DMA and completion

Companion to [the topic deck](../../slides/02_queues_dma.html). Run from `ai-accelerator-software-course/labs/` using Python 3.9+ with assertions enabled. CPU functional path; no root, GPU or flashing. Suggested 2–3 hours is provisional pending a student pilot.

## Baseline command

```sh
python3 experiments.py scenarios
```

## Worked lost-interrupt trace: completion and observation differ

Task 3 uses the model's `drop_irq` fault. It suppresses the host notification, not
the copy itself. Run from the labs directory with assertions enabled:

```python
from experiments import setup
from virtual_accelerator import ContractError

d, src, dst, key = setup(fault="drop_irq")
try:
    d.wait(key, timeout=4)
except ContractError as error:
    assert str(error).startswith("timeout")
else:
    raise AssertionError("notification-based wait unexpectedly succeeded")

def snapshot(label):
    c = d.command(key)
    row = (c.state, c.observed, d.buffer(src).pins, d.buffer(dst).pins)
    print(label, *row)
    return row

assert snapshot("timed-out") == ("done", False, 1, 1)
completions = lambda: sum(e["event"] == "completion" for e in d.trace)
assert completions() == 1
try:
    d.read(dst)
except ContractError:
    pass  # completed output still requires host reap before access
else:
    raise AssertionError("early read unexpectedly succeeded")

before_poll = d.clock
assert d.poll(key) == "done"
assert d.clock == before_poll and completions() == 1
assert snapshot("polled") == ("done", True, 1, 1)
assert d.wait(key, timeout=0) == "done"
assert d.reap(key) == "done"
assert snapshot("reaped") == ("reaped", True, 0, 0)
assert d.read(dst) == bytes([0, 1, 254, 255])
print("output hex:", d.read(dst).hex())
d.free(src)
d.free(dst)
d.assert_invariants()
```

Expected rows are `timed-out done False 1 1`, `polled done True 1 1` and
`reaped reaped True 0 0`; output is `0001feff`. Polling observes the existing
completion. It neither executes the copy again nor releases the pins. Reap is the
separate ownership transition. The unchanged model clock and single completion
check distinguish observation from retrying the device work.

**Submit:** annotate `output_visible`, `completion` and `reap` in `d.trace`, and
explain why the timeout alone cannot tell you whether the device finished. In this
fault, the command is done but unobserved; a hung command needs different recovery.
Do not infer that polling every timeout is sufficient, or resubmit a command simply
because its notification was lost. These assertions establish this deterministic
model path, not interrupt latency, real DMA visibility or a production recovery policy.

Separate primary reading: [Linux DMA mapping guide, streaming mappings](https://docs.kernel.org/core-api/dma-api-howto.html#using-streaming-dma-mappings)
(checked 2026-12-09), completed-activity and synchronization responsibilities. This
exercise uses the course's coherent Python byte buffers and `poll`/`reap` contract;
it does not implement or validate Linux DMA calls or change the existing Metal pilot.

## Tasks

1. Run copy and add-one scenarios. Check exact bytes, including modulo-256 wraparound and a partial-copy tail preserved by the unit test.

2. Locate submit, start, output_visible, completion and reap in the trace. Prove output publication precedes completion in this model.

3. Compare interrupt delivery with drop_irq. Without polling the wait times out even when device work is done. Poll, reap and verify output.

4. Queue two independent commands. Check FIFO order and the timeout needed for both service intervals; do not assume the first command and whole queue have the same deadline.

## Expected evidence and deliverable

Deliver annotated traces, expected output bytes, one lost-interrupt recovery and one capacity-rejection explanation. Model ticks are event ordering, not hardware latency.

Use [ABI](../ABI.md), [AI prompt boundaries](../AI_PROMPTS.md) and the [target evidence template](../TARGET_EVIDENCE.md). Keep simulated time, source findings and real measurements separate.

## Optional real Metal runtime boundary — 2026-11-14 UTC

The [executed Apple-Silicon pilot](../../references/metal_lifetime_2026_11.md) is separate from the default Python model: three fresh-process runs,24 actual GPU completions, independent output/tail checks, host lifetime guards and logical cancellation followed by drain and known-good reuse. Shared buffer pointers are not physical DMA addresses. This is a bounded runtime functional result; physical qualification, driver/firmware/reset, sanitizers and fault injection remain not-run. See the note for tool/target identity, raw evidence and commands; do not promote it to the default physical acceptance gate.
