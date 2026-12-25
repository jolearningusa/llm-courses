# L4 — Fault injection and seeded state testing

Companion to [the topic deck](../../slides/05_verification.html). Run from `ai-accelerator-software-course/labs/` using Python 3.9+ with assertions enabled. CPU functional path; no root, GPU or flashing. Suggested 2–3 hours is provisional pending a student pilot.

## Baseline command

```sh
python3 experiments.py fuzz --seed 17 --steps 300
```

## Tasks

1. Reproduce the seed twice and compare accepted/rejected counts and action populations. This is a state exerciser, not coverage-guided fuzzing.

2. Test dma_error, drop_irq and hang separately. Check destination contents, terminal state, pins and reset/recovery requirements.

3. Run allocation and outstanding-slot limits. Keep ordinary backpressure distinct from a watchdog fault or numerical failure.

4. Add one invalid descriptor family and one valid control. Preserve a minimal reproducer and explain which invariant, not merely which exception, detects the issue.

## Worked fault ledger: command error and device fault need different cleanup

An injected `dma_error` publishes an **error completion**, leaves the device READY
and preserves destination bytes. It still holds pins until the host safely reaps
that completion. An injected `hang` publishes no completion: after watchdog expiry
the device is FAULT, the command remains inflight and a wait can time out even
with polling. Reap cannot release that command; modeled reset supplies quiescence.

Predict this table before running the fixture. State and pin columns are **before
cleanup**; the last column checks destination bytes after safe reap or reset:

| Injected behavior | Wait outcome | Device / command state | Source / destination pins | Destination after safe cleanup |
| --- | --- | --- | --- | --- |
| `none` | `done` | READY / done | 1 / 1 | Copied `abcd` |
| `dma_error` | `error` | READY / error | 1 / 1 | Original `WXYZ` |
| `hang` | timeout | FAULT / inflight | 1 / 1 | Original `WXYZ` after modeled reset |

Run from `labs/` with assertions enabled; standard-library Python only:

```python
from virtual_accelerator import ABI, ContractError, Descriptor, Device

def rejected(action):
    try:
        action()
    except ContractError:
        return
    raise AssertionError('unsafe cleanup was accepted')

for fault in ('none', 'dma_error', 'hang'):
    d = Device()  # Default latency 2 and watchdog 5, in model ticks.
    d.boot()
    src, dst = d.alloc(4), d.alloc(4)
    d.write(src, b'abcd')
    d.write(dst, b'WXYZ')  # Nonzero sentinel, distinct from the copied output.
    packet = Descriptor(ABI, 1, 0, d.generation, src, dst, 4, 1).encode()
    key = d.submit(packet, fault=fault)
    try:
        outcome = d.wait(key, timeout=7, polling=True)
    except ContractError as exc:
        assert fault == 'hang' and 'timeout' in str(exc)
        outcome = 'timeout'
    expected = {'none': ('done', 'READY', 'done'),
                'dma_error': ('error', 'READY', 'error'),
                'hang': ('timeout', 'FAULT', 'inflight')}[fault]
    assert (outcome, d.state, d.command(key).state) == expected
    assert d.buffer(src).pins == d.buffer(dst).pins == 1
    print(fault, outcome, d.state, d.command(key).state, 'pins', 1, 1)
    rejected(lambda: d.read(dst))
    rejected(lambda: d.free(src))

    if fault == 'hang':
        rejected(lambda: d.reap(key))  # No terminal completion to reap.
        d.reset()  # Assumes successful quiescence in this functional model.
        d.boot()
    else:
        assert d.reap(key) == outcome  # Error completion is still reapable.
    assert d.buffer(src).pins == d.buffer(dst).pins == 0
    assert d.read(dst) == (b'abcd' if fault == 'none' else b'WXYZ')

    # A fresh successful command proves usable recovery under this model contract.
    key2 = d.submit(Descriptor(ABI, 1, 0, d.generation, src, dst, 4, 2).encode())
    assert d.wait(key2, timeout=7, polling=True) == 'done'
    assert d.reap(key2) == 'done' and d.read(dst) == b'abcd'
    d.free(src)
    d.free(dst)
    d.assert_invariants()
print('post-cleanup healthy-copy controls: 3 passed')
```

The nonzero sentinel distinguishes “destination unchanged” from an assumption
that an error writes zeros. Both a successful completion and an error completion
need reap; neither permits early host access. Conversely, a timeout alone does
not identify a hang: the earlier [lost-interrupt worksheet](lab01_queue_dma.md)
shows a completed but unobserved command that polling can discover. Record the
command state, device state and observation path before choosing cleanup.

**Submit:** explain why automatically resetting every command error and blindly
reaping every timeout are different mistakes. Trace the healthy command after each
cleanup path. Keep the sentinel, early-access rejections, no-completion reap
rejection and successful copy as separate controls. These exact fault/recovery
rules come from the course model; real DMA errors may have different partial-write
and recovery contracts.

Primary boundary reading checked 2026-12-25: [Linux DMA Engine API, Further APIs](https://docs.kernel.org/driver-api/dmaengine/client.html#further-apis).
Its asynchronous termination guidance requires synchronization before releasing
DMA/callback resources. The Python `reset` assumes successful quiescence; it does
not implement those APIs or prove physical DMA has stopped. This CPU worksheet
adds no driver, firmware, hardware fault-injection or Metal qualification.

## Expected evidence and deliverable

Deliver seed/configuration, raw results, failure taxonomy and minimized test. Rejection counts alone do not measure useful coverage.

Use [ABI](../ABI.md), [AI prompt boundaries](../AI_PROMPTS.md) and the [target evidence template](../TARGET_EVIDENCE.md). Keep simulated time, source findings and real measurements separate.

## Optional real Metal runtime boundary — 2026-11-14 UTC

The [executed Apple-Silicon pilot](../../references/metal_lifetime_2026_11.md) is separate from the default Python model: three fresh-process runs,24 actual GPU completions, independent output/tail checks, host lifetime guards and logical cancellation followed by drain and known-good reuse. Shared buffer pointers are not physical DMA addresses. This is a bounded runtime functional result; physical qualification, driver/firmware/reset, sanitizers and fault injection remain not-run. See the note for tool/target identity, raw evidence and commands; do not promote it to the default physical acceptance gate.
