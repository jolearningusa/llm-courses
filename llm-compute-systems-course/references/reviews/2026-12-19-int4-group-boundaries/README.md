# L6 int4 group/byte boundary review — 2026-12-19

Before/after screenshots render the actual affected handout at the same 1152 × 1600 viewport, full-page height. The new byte table shows one byte straddling two quantization groups; the decoder selects scale by element index and excludes final nibble padding.

Extracted standard-library worksheet ran on Python 3.12 with assertions enabled against the unchanged precision reference:

```text
payload hex / scales: 097709 (1.0, 0.4285714328289032)
payload / scales / total bytes: 3 8 11
effective bits/value; one-value / 1024-value bytes: 17.6 5 640
```

The independent scalar decode matches the existing decoder and the original values within the declared tolerance. Byte counts include payload/scales, while excluding metadata, Python object/allocator overhead and reconstructed working storage. Existing precision suite: four tests passed (`python -m unittest discover -s tests -p test_precision.py -v` from kit).

No implementation, test or dependency changed. CPU packed-storage/reconstruction only; no autocast, accelerated kernel, timing, task-quality or vendor-format compatibility claim. Source/access date appears in the handout and bibliography; prior results and deferred audit gates remain unchanged.
