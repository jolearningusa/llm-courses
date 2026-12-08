# L3 — Host runtime ownership

Companion to [the topic deck](../../slides/04_runtime_lifetimes.html). Run from `ai-accelerator-software-course/labs/` using Python 3.9+ with assertions enabled. CPU functional path; no root, GPU or flashing. Suggested 2–3 hours is provisional pending a student pilot.

## Baseline command

```sh
python3 -m unittest discover -s tests -p test_virtual_accelerator.py -v
```

## Worked trace: a timeout does not release a buffer

Run this from the labs directory before changing cleanup code. `timeout=1` advances one
**model tick**, not one second. The default worker starts before that wait expires.

```python
from virtual_accelerator import ABI, ContractError, Descriptor, Device

def submitted():
    d = Device()
    d.boot()
    src, dst = d.alloc(4), d.alloc(4)
    d.write(src, b"abcd")
    key = d.submit(Descriptor(ABI, 1, 0, d.generation, src, dst, 4, 1).encode())
    return d, src, dst, key

def snapshot(label, d, src, dst, key):
    print(label, d.command(key).state, d.buffer(src).pins, d.buffer(dst).pins)

def rejected(action):
    try:
        action()
    except ContractError:
        return
    raise AssertionError("unsafe action was accepted")

d, src, dst, key = submitted()
snapshot("submitted", d, src, dst, key)
rejected(lambda: d.wait(key, timeout=1))
snapshot("timed-out", d, src, dst, key)
rejected(lambda: d.cancel(key))  # already in flight
rejected(lambda: d.free(src))
assert d.wait(key, timeout=5) == "done"
snapshot("completed", d, src, dst, key)
rejected(lambda: d.read(dst))  # negative control: omit reap
assert d.reap(key) == "done"
snapshot("reaped", d, src, dst, key)
assert d.read(dst) == b"abcd"
d.free(src)
d.free(dst)
d.assert_invariants()

# Separate device: cancel before the worker starts.
d, src, dst, key = submitted()
d.cancel(key)
snapshot("cancelled-queued", d, src, dst, key)
rejected(lambda: d.free(src))
assert d.reap(key) == "cancelled"
snapshot("cancelled-reaped", d, src, dst, key)
d.free(src)
d.free(dst)
d.assert_invariants()
```

Expected state and source/destination pin counts:

| Label | Command state | Source pins | Destination pins |
| --- | --- | --- | --- |
| submitted | queued | 1 | 1 |
| timed-out | inflight | 1 | 1 |
| completed | done | 1 | 1 |
| reaped | reaped | 0 | 0 |
| cancelled-queued | cancelled | 1 | 1 |
| cancelled-reaped | reaped | 0 | 0 |

Explain why a generic `finally: free(...)` is unsafe. A timeout changes the caller's wait
outcome, not ownership. Queued cancellation prevents modeled execution but still requires
reap to release pins. This model rejects in-flight cancellation; the successful path above
waits for completion and reaps before freeing. It does not handle every fault or prove a
real device has stopped.

Submit the table, rejection checks and copied output. The no-reap read is a deliberately
rejected operation; removing guards to accept early access invalidates the exercise.
These are course-owned model rules, not Linux DMA API calls or kernel synchronization.
Separate primary reading: [Linux DMA mapping guide, streaming mappings](https://docs.kernel.org/core-api/dma-api-howto.html#using-streaming-dma-mappings)
(checked 2026-12-06), whose unmap discussion requires finished DMA activity. The Python
trace does not qualify that real-device boundary.

## Tasks

1. Trace host write → submit/pin → complete/observe → reap → read/free. Check pins after every transition.

2. Attempt write, read and free before safe reap; confirm rejection. Even a completed command remains pinned until the modeled host observes/reaps it.

3. Compare queued cancellation with in-flight cancellation. Only the queued case is supported. A client timeout is not device cancellation.

4. Ask an assistant for a bounded cleanup patch using AI_PROMPTS.md. Keep tests fixed and show that early-release proposals are rejected.

## Expected evidence and deliverable

Deliver an ownership table, a failing early-release patch or trace, one accepted legal edit and a cancellation/timeout decision. No driver/kernel memory ordering is proven.

Use [ABI](../ABI.md), [AI prompt boundaries](../AI_PROMPTS.md) and the [target evidence template](../TARGET_EVIDENCE.md). Keep simulated time, source findings and real measurements separate.

## Optional real Metal runtime boundary — 2026-11-14 UTC

The [executed Apple-Silicon pilot](../../references/metal_lifetime_2026_11.md) is separate from the default Python model: three fresh-process runs,24 actual GPU completions, independent output/tail checks, host lifetime guards and logical cancellation followed by drain and known-good reuse. Shared buffer pointers are not physical DMA addresses. This is a bounded runtime functional result; physical qualification, driver/firmware/reset, sanitizers and fault injection remain not-run. See the note for tool/target identity, raw evidence and commands; do not promote it to the default physical acceptance gate.
