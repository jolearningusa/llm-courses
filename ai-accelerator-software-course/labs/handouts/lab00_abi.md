# L0 — ABI and rejection

Companion to [the topic deck](../../slides/01_interfaces.html). Run from `ai-accelerator-software-course/labs/` using Python 3.9+ with assertions enabled. CPU functional path; no root, GPU or flashing. Suggested 2–3 hours is provisional pending a student pilot.

## Baseline command

```sh
python3 -m unittest discover -s tests -p test_virtual_accelerator.py -v
```

## Tasks

1. Read the 24-byte descriptor in ABI.md. Encode/decode one valid packet and annotate every field, width and endianness. Explain why a buffer handle is not a DMA bus address.

2. Mutate ABI, opcode, reserved bits, generation, length and cookie independently. Predict rejection before running the corresponding tests.

3. Compare queue, command records and pin counts before/after rejection. A rejected command must consume none of those resources.

4. Read the Linux DMA guide address section and list the APIs/assumptions the functional model omits.

## Worked rejection ledger: invalid input consumes no command resources

The packet-length check and semantic checks run at different boundaries. A 23-byte
packet cannot decode. Nonzero reserved bits and length 5 fit their integer fields and
encode into 24 bytes, but fail the supported-operation and buffer-bounds checks in
`submit()`. Encoding successfully is not evidence that a descriptor is eligible.

Use one ready device with two four-byte buffers and cookie 7. Predict these transitions:

| Attempt | Queue length | Command records | Source/destination pins | Destination |
| --- | --- | --- | --- | --- |
| Before invalid attempts | 0 | 0 | 0 / 0 | `....` |
| After each rejected submission | 0 | 0 | 0 / 0 | `....` |
| Valid submission, same cookie | 1 | 1 | 1 / 1 | `....` |
| Valid completion and reap | 0 | 1 (reaped history) | 0 / 0 | `ABCD` |

Run this standard-library worksheet from `labs/` with assertions enabled:

```python
from copy import deepcopy
from dataclasses import replace
from virtual_accelerator import ABI, ContractError, Descriptor, Device

d = Device()
d.boot()
src, dst = d.alloc(4), d.alloc(4)
d.write(src, b'ABCD')
d.write(dst, b'....')
good = Descriptor(ABI, 1, 0, d.generation, src, dst, 4, 7)
packet = good.encode()
assert len(packet) == 24 and Descriptor.decode(packet) == good

# Fresh deep snapshots include buffers/bytes/pins, queue, commands, clock and trace.
# A shallow dictionary copy would alias mutable state and could hide a mutation.
for label, invalid in [
    ('short packet', packet[:-1]),
    ('reserved bits', replace(good, reserved=1).encode()),
    ('length exceeds buffers', replace(good, length=5).encode()),
]:
    before = deepcopy(vars(d))
    try:
        d.submit(invalid)
    except ContractError:
        pass
    else:
        raise AssertionError('invalid submission accepted: ' + label)
    assert vars(d) == before, label + ' changed model state'
    d.assert_invariants()
    print(label + ': rejected; snapshot unchanged')

assert not d.queue and not d.commands
assert (d.buffer(src).pins, d.buffer(dst).pins) == (0, 0)
key = d.submit(packet)  # Same cookie 7: none of the rejections consumed it.
assert key == (d.generation, 7)
assert d.queue == [key] and len(d.commands) == 1
assert (d.buffer(src).pins, d.buffer(dst).pins) == (1, 1)
assert d.wait(key) == 'done'
assert d.reap(key) == 'done'
assert d.read(dst) == b'ABCD'
d.assert_invariants()
print('same-cookie valid submission:', key, d.read(dst))
```

The exception is only half the evidence: compare independent before/after state and
then demonstrate that normal work still succeeds. The complete deep snapshot is a
white-box check of this small deterministic model, not a recommended production-driver
snapshot technique. Reaped command history remains allocated by design; do not confuse
it with an outstanding queue slot.

**Submit:** add an unknown handle and an in-range unsupported opcode as separate cases.
Explain why encode accepts them but submit rejects them. Keep other fields fixed so each
rejection has one intended cause. This no-mutation contract concerns rejected submissions;
other API failures can deliberately change state, such as unsupported boot setting FAULT.

Primary readings: [Python 3.12 struct formats](https://docs.python.org/3.12/library/struct.html#byte-order-size-and-alignment)
(explicit little-endian standard widths) and [Linux DMA guide, CPU and DMA addresses](https://docs.kernel.org/core-api/dma-api-howto.html#cpu-and-dma-addresses)
(virtual, physical and bus addresses), checked 2026-12-19. The 24-byte layout and resource
rules are the course-owned ABI. Buffer handles here are dictionary keys, not addresses;
this worksheet performs no DMA mapping, driver I/O, firmware execution or hardware validation.

## Expected evidence and deliverable

Valid packet roundtrip passes; malformed/bounds/unsupported packets fail without resource changes. Deliver a field table, two minimal rejected packets and the resource ledger.

Use [ABI](../ABI.md), [AI prompt boundaries](../AI_PROMPTS.md) and the [target evidence template](../TARGET_EVIDENCE.md). Keep simulated time, source findings and real measurements separate.
