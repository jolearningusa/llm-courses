# L7 capacity accounting review — 2026-12-18

Actual affected MoE README before/after, matching 1152 × 1600 viewport and full-page height. The new table separates rejected routing assignments from affected and fully dropped tokens. Earlier ambiguous wording in the code table, checks summary and task 2 now uses routing assignments.

Extracted NumPy worksheet executed against the unchanged `MoE.forward`, with assertions enabled:

```text
accepted per expert / dropped slots: [1, 1, 1] 3
affected tokens / fully dropped: 2 1
surviving gate mass: [1.0, 0.268941, 0.0]
```

The hand-traced kept-slot mask and explicit expert-output combination check the actual layer output; the slot conservation equation and original pre-drop gate values also pass. Token counts derive from accepted slots rather than accidental numerical zeros. The fixture has no shared experts and the layer does not add a residual.

Existing suite: `python -m unittest test_moe.py` from L7, eight tests passed, including gate, capacity conservation, shared-expert and balancing controls. No implementation or test changed.

Source comparison is Switch v3's top-1 capacity discussion; this is a constructed top-2 course loop with its own ceil capacity and no post-drop renormalization. No trained-model quality, device throughput or production routing policy is measured or certified. Source/access date appears in the lesson and bibliography; historical results, tracked pins and deferred audit gates remain unchanged.
