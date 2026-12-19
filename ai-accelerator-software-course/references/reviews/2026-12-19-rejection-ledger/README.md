# L0 rejection resource ledger review — 2026-12-19

Actual affected ABI handout before/after, same 1152 × 1600 viewport, full-page height. The worksheet distinguishes packet decoding from semantic eligibility and checks exception plus independent state preservation, followed by a successful valid submission using the same cookie.

Extracted standard-library worksheet executed on Python 3.12 with assertions enabled:

```text
short packet: rejected; snapshot unchanged
reserved bits: rejected; snapshot unchanged
length exceeds buffers: rejected; snapshot unchanged
same-cookie valid submission: (0, 7) b'ABCD'
```

Each invalid submission preserves a deep copy of the complete modeled device dictionary, including mutable buffer bytes/pins, queue, command records, clock and trace. The valid control then pins, completes and reaps normally. A shallow snapshot could alias mutated objects; this white-box method is appropriate only to the small deterministic teaching model.

Existing accelerator suite: `python -m unittest discover -s tests -v` from labs, all 41 tests passed. No implementation, test or dependency changed. The resource contract applies to rejected submissions, not all API errors (boot rejection deliberately enters FAULT).

Python struct and Linux DMA address documentation are source comparisons; the ABI and resource ledger are course-owned. No physical addresses, DMA mapping, driver/firmware/hardware validation or target qualification was executed. Historical evidence and deferred audit gates remain unchanged.
