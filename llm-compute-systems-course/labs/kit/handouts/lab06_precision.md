# L6 — Precision contracts and measured numerical behavior

**Released:** packed int4/int8 CPU reference and CPU BF16 autocast experiment, Python 3.12/PyTorch 2.9.1. **Unverified:** TorchAO/Transformer Engine accelerated kernels and LLM quality. Estimated duration 4–6 hours, student pilot pending.

From `labs/kit/` run:

```sh
python3 precision_lab.py > precision-packing.json
python3 precision_lab.py --autocast > precision-autocast.json
python3 -m unittest discover -s tests -v
```

The packing path uses only the standard library; autocast needs the pinned PyTorch environment. The supplied complete reference is an inspection baseline. Student task: first derive and implement a decoder independently, then compare with `dequantize`.

## A. Bytes and reconstruction

Derive 640 B for 1,024 int4 weights with group size 32 and FP32 scales. Compare group sizes 4/32/128 on smooth and outlier-heavy values. Include tail padding and scale bytes; exclude Python object overhead only if stated. The format uses signed two's-complement nibbles, low nibble first, qmax=7 or 127, FP32 little-endian scales and zero-tail padding. It is not interchangeable with TorchAO, GGUF or vendor layouts. Test zeros, negative values, uneven groups and rejected nonfinite/unrepresentable scales. Verify scalar error ≤scale/2 plus FP32 rounding tolerance; this is not a task-quality guarantee.

## A1. Worked decode: byte boundaries and scale groups differ

Use values `[-7, 0, 7, 3, -3]`, int4 and group size 3. The first scale is 1;
the second is 3/7 rounded to FP32. Signed quantized codes are `[-7, 0, 7, 7, -7]`,
whose two's-complement nibbles are `[9, 0, 7, 7, 9]`. Low nibble comes first:

| Payload byte | Low nibble | High nibble | Scale groups |
| --- | --- | --- | --- |
| `09` | element 0: -7 | element 1: 0 | 0 / 0 |
| `77` | element 2: 7 | element 3: 7 | **0 / 1** |
| `09` | element 4: -7 | unused zero padding | 1 / none |

Packing is continuous across groups: byte 1 contains values from two scale groups.
There is no byte-alignment padding after each group. Only the last unused high nibble
is padded, and `length` keeps that nibble out of the decoded output. Choose the scale
using the **element index** `i // group_size`, not the packed byte index.

Run from the kit directory with assertions enabled; standard library only:

```python
import math
import struct
from precision_lab import quantize, dequantize

values = [-7., 0., 7., 3., -3.]
p = quantize(values, bits=4, group_size=3)
assert p.payload == bytes.fromhex('09 77 09')
assert p.scales == struct.pack('<2f', 1., 3./7.)
scales = struct.unpack('<2f', p.scales)

# Independent scalar decode: element index chooses both nibble and scale group.
decoded = []
for i in range(len(values)):
    raw = (p.payload[i // 2] >> (4 * (i % 2))) & 0xf
    signed = raw if raw < 8 else raw - 16
    decoded.append(signed * scales[i // 3])
assert p.payload[-1] >> 4 == 0  # One unused final high nibble, not an element.
assert len(decoded) == p.length == 5
assert decoded == dequantize(p)
assert all(math.isclose(a, b, abs_tol=1e-6) for a, b in zip(decoded, values))
assert (len(p.payload), len(p.scales), p.array_bytes) == (3, 8, 11)
assert math.isclose(8 * p.array_bytes / p.length, 17.6)

single = quantize([1.], bits=4, group_size=32)
large = quantize([0.] * 1024, bits=4, group_size=32)
assert single.array_bytes == 5 > 4  # More array bytes than one FP32 value.
assert large.array_bytes == 512 + 32 * 4 == 640
print('payload hex / scales:', p.payload.hex(), scales)
print('payload / scales / total bytes:', len(p.payload), len(p.scales), p.array_bytes)
print('effective bits/value; one-value / 1024-value bytes:', 17.6,
      single.array_bytes, large.array_bytes)
```

For N values and group size G, this format stores `ceil(N/2)` payload bytes plus
`4*ceil(N/G)` scale bytes. Five values therefore use 11 array bytes, or 17.6 effective
bits/value; one value uses 5 bytes, exceeding its 4-byte FP32 baseline. For the 1,024-value,
group-32 example, the 640-byte total is 5 effective bits/value, rather than 4. This
counts payload and scale arrays only: the length/bits/group-size metadata, Python objects,
allocator overhead and any dequantized working buffer are excluded.

**Submit:** decode byte `77` using its two different scales, then predict the mistake
from padding each group to a byte boundary. Recompute byte totals for odd N and several
G values. A four-bit code width is not a four-bit all-in storage cost, nor evidence of
accelerated matmul or preserved model quality.

Primary format reading: [Python 3.12 struct documentation](https://docs.python.org/3.12/library/struct.html#byte-order-size-and-alignment)
(checked 2026-12-19), explicit little-endian standard sizes and four-byte `f` representation.
The nibble order, group rule and fixture are the course-owned `precision_lab.py` format;
they do not describe TorchAO, GGUF or a vendor ABI.

## B. One supported recipe

Part B is the training-precision exercise. It uses the same environment but is done with deck 25 (training precision, DDP and FSDP) in week 13; Parts A and C are due in week 7.

Inspect `autocast_comparison`: identical initial model, data, optimizer and five steps under FP32 or CPU BF16 autocast. Report each loss, output dtype and final gradient difference. Require finite losses/gradients and compare final loss within a predeclared 2% relative threshold for this fixture; investigate rejection rather than silently loosening it. This tiny synthetic regression validates numerical plumbing, not LLM convergence or speed. No timing claim is made. Change input magnitude or shape and explain behavior.

## C. Target-specific extension

Select one compatible TorchAO or Transformer Engine release and target. Record torch/library/device/driver versions, packing, group size, operand/accumulator/output dtypes, fallback and actual kernel. Keep calibration and held-out evaluation separate for PTQ, or match training tokens/optimizer/schedule for QAT/low-precision training. Measure conversion, packing, cold start and warm execution separately, including all costs in end-to-end accounting. Include a tiny or unsupported shape and an outlier workload. Do not install latest TorchAO into the pinned baseline without checking compatibility.

Submit raw JSON, a byte/error table, the declared numerical threshold and the [report](../../report_template.md). No vendor/GPU experiment ran on the authoring host. Instructor diagnostic: storing codes as Python integers does not demonstrate packed storage; dequantizing into FP32 before matmul demonstrates reconstruction only.
