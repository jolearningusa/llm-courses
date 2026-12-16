# L2 — Firmware lifecycle and generations

Companion to [the topic deck](../../slides/03_firmware_lifecycle.html). Run from `ai-accelerator-software-course/labs/` using Python 3.9+ with assertions enabled. CPU functional path; no root, GPU or flashing. Suggested 2–3 hours is provisional pending a student pilot.

## Baseline command

```sh
python3 experiments.py scenarios
```

## Tasks

1. Boot the default supported image/ABI. Reject an unsupported image or ABI; record FAULT and the required reset before retry.

2. Inject hang and follow the modeled watchdog to FAULT. Confirm buffers remain pinned while the worker may still own them.

3. Reset, boot again and deliver an old completion ticket. Confirm it is rejected and increments the stale-completion counter.

4. Reuse a cookie in the new generation, preserving separate ticket identity. Explain why a generation tag cannot itself stop real old DMA writes.

## Worked trace: same cookie, different generation

Predict which command an old completion could corrupt if identity used only the cookie.
This fixture reuses cookie `7` and the same buffer handles after reset. The ticket is the
pair `(generation, cookie)`: `(0, 7)` and `(1, 7)` identify different commands.

| Boundary | New command | Source/destination pins | Destination bytes |
| --- | --- | --- | --- |
| After reset and host initialization | Not submitted | 0 / 0 | `....` |
| After new submit and start | Inflight | 1 / 1 | `....` |
| After delivery of old ticket | Still inflight | 1 / 1 | Still `....` |
| After new completion and reap | Reaped | 0 / 0 | `WXYZ` |

Run this standard-library worksheet from `labs/` with assertions enabled:

```python
from virtual_accelerator import ABI, Descriptor, Device

d = Device()
d.boot()
src, dst = d.alloc(4), d.alloc(4)
d.write(src, b'ABCD')

def submit():
    return d.submit(Descriptor(ABI, 1, 0, d.generation,
                               src, dst, 4, 7).encode())

old = submit()
d.tick()  # Old command is inflight; neither buffer may be reused yet.
assert d.command(old).state == 'inflight'
d.reset()  # Model assumes successful physical quiescence here.
d.boot()
d.write(src, b'WXYZ')
d.write(dst, b'....')
new = submit()
d.tick()
assert old == (0, 7) and new == (1, 7)
assert d.command(new).state == 'inflight'

# White-box simulator inspection, not a legal host read of pinned memory.
before = (d.running, d.command(new).state,
          d.buffers[src].pins, d.buffers[dst].pins,
          bytes(d.buffers[dst].data))
assert before == (new, 'inflight', 1, 1, b'....')
assert d.deliver_completion(old) is False
after = (d.running, d.command(new).state,
         d.buffers[src].pins, d.buffers[dst].pins,
         bytes(d.buffers[dst].data))
assert after == before and d.stale_completions == 1
d.assert_invariants()
assert d.wait(new) == 'done'
assert d.reap(new) == 'done'
assert (d.buffers[src].pins, d.buffers[dst].pins) == (0, 0)
assert d.read(dst) == b'WXYZ'
d.assert_invariants()
print('old / new tickets:', old, new)
print('stale rejected; new inflight pins preserved:', before[2:4])
print('new result after reap:', d.read(dst))
```

The stale-event counter increases, while the new running ticket, state, pins and output
stay unchanged. A rejection alone is insufficient evidence: prematurely unpinning the
new buffers would permit host reuse while new work still owns them. Extend the worksheet
by attempting `d.read(dst)` before reap and catching `ContractError`; it must fail while
pinned, even after completion becomes visible.

**Model boundary.** `reset()` assumes successful quiescence before clearing ownership.
The generation check rejects a late software event; it does not prevent an old physical
DMA write. As a source comparison, the [Linux DMA Engine guide, Further APIs](https://docs.kernel.org/driver-api/dmaengine/client.html#further-apis)
(rolling documentation, checked 2026-12-16) requires synchronization after asynchronous
termination before DMA-accessed memory or callback resources are freed. This motivates
separate identity and lifetime evidence; the course model is not a Linux DMAengine driver
and this worksheet does not qualify any target reset implementation.

## Expected evidence and deliverable

Deliver the state/generation timeline, compatibility failure and old-event rejection. The firmware identifier is not a compiled image or secure-boot implementation.

Use [ABI](../ABI.md), [AI prompt boundaries](../AI_PROMPTS.md) and the [target evidence template](../TARGET_EVIDENCE.md). Keep simulated time, source findings and real measurements separate.
