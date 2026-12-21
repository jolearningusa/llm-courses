# Lab L1: one block, three families

Used with decks 01 to 04. CPU only, NumPy only.

`transformer.py` builds one pre-LN Transformer block and runs it three ways:

| Mode | Mask | Extra sublayer | Family | Deck |
|---|---|---|---|---|
| `encode` | none | none | encoder-only (BERT) | 03 |
| `decode` | causal | none | decoder-only (GPT) | 02 |
| `seq2seq` | causal on the target | cross-attention to the encoder output | encoder-decoder (2017 Transformer, T5) | 01, 04 |

The weights are random and tiny (d = 32, 4 heads, 2 layers): the lab is about the data flow and the masks.

## Run

```bash
python -m unittest test_transformer.py
```

## Tasks

1. Read `attention()` and `naive_attention()` in the test. Explain why the matrix version is the same
   computation, and which line implements the √d<sub>k</sub> scaling from deck 01.
2. `test_decoder_never_sees_the_future` changes the last three tokens. Remove the mask in `decode` and
   watch the test fail. Which deck's model could never be trained without that mask?
3. `test_attention_is_order_blind_without_positions` shows why positions are needed. Remove
   `sinusoidal_positions` from `_inputs` and show that `encode` then returns permuted outputs for permuted inputs.
4. Change `Block` to post-LN, `LayerNorm(x + Sublayer(x))` as in the 2017 paper. Do all tests still pass? Why?
5. Count the parameters of one decoder block and one encoder-decoder block. How much does cross-attention add?
   Relate this to T5's comparison of a 2P-parameter encoder-decoder with a P-parameter decoder (deck 04).

## Worked causality check: source access is not target leakage

In encoder-decoder mode, “later tokens” needs a sequence name. Target self-attention
is causal, while cross-attention can read the complete encoded **source**. The source
is already available in this offline sequence-to-sequence task; its positions are not
future target positions.

| Change one input while holding the other fixed | Earlier target outputs |
| --- | --- |
| Change only target positions 3–4 | Positions 0–2 must stay unchanged within tolerance |
| Change the last source token | May change even target position 0 |

Run from this lab directory with NumPy and assertions enabled:

```python
import numpy as np
from transformer import TinyTransformer

model = TinyTransformer(seed=0)
source = [3, 14, 15, 9, 26, 5, 35, 8]
target = [1, 2, 3, 4, 5]  # Explicit decoder input tokens.
a = model.seq2seq(source, target)
assert a.shape == (5, 50)

# Only later target inputs change; source and the first three targets stay fixed.
changed_target = target[:3] + [6, 7]
b = model.seq2seq(source, changed_target)
np.testing.assert_allclose(a[:3], b[:3], rtol=1e-12, atol=1e-12)
assert not np.allclose(a[3:], b[3:])  # Perturbation has an observable effect here.

# Separate intervention: change a source token, keeping every target input fixed.
changed_source = source[:-1] + [0]
c = model.seq2seq(changed_source, target)
assert not np.allclose(a[0], c[0])  # Allowed whole-source dependence, in this fixture.
assert np.all(np.isfinite(a)) and np.all(np.isfinite(b)) and np.all(np.isfinite(c))
print('later-target change preserves earlier-target logits:',
      np.allclose(a[:3], b[:3], rtol=1e-12, atol=1e-12))
print('source change affects first-target logits:', not np.allclose(a[0], c[0]))
```

Both checks matter. If outputs never change, a broken implementation that ignores its
inputs could pass the first check. The later-target output change and source intervention
are sensitivity controls for this seeded fixture. A source change is **allowed** to affect
an earlier target output; it need not produce a nonzero difference for every possible
model, token choice or degenerate weight setting.

**Submit:** identify the causal self-attention call and unmasked cross-attention call in
`Block.__call__`. Explain why applying the same target triangle to source positions would
change the declared architecture. Repeat with a different target split while fixing source,
weights and positions. This lab accepts explicit decoder input tokens and returns logits;
`seq2seq` does not shift labels for a training loss. A training pipeline must arrange the
appropriate shifted decoder inputs/targets separately.

Primary reading: [Attention Is All You Need v7, §§3.1 and 3.2.3](https://arxiv.org/html/1706.03762v7#S3.SS2.SSS3)
(2023-08-02 revision, checked 2026-12-21), masked decoder self-attention versus full
encoder-output access. The unchanged lab is a tiny random pre-LN model, not the paper's
post-LN trained system. These CPU perturbations check data dependence, not translation
quality, a complete implementation proof or a streaming-source contract.

## Checks

Attention matches a one-query-at-a-time loop. Decoder-only outputs at position i do not change when later
decoder inputs change; the encoder may depend on later source tokens. In encoder-decoder mode, target
self-attention is causal while every target position can read the complete source. The existing source-change
test checks whole-source access; the worksheet above separately checks target-prefix invariance. Unmasked
attention without positions is permutation-equivariant, and the sinusoidal encoding of p + k is a rotation
of that of p.

## Shared prerequisite bridge

The [foundations worksheet](../../../ml101-neural-networks-course/references/decoder_bridge_worksheet_2026_11.md) links MLP derivative/shape checks to this block and training L1. Its runner reuses all six tests here and temporarily supplies an all-allowed decoder mask: the existing attention-definition test still passes while the exact existing future-invariance test fails. It then restores the mask and verifies the causal check. Original source and tests are unchanged; numerical derivatives and causal data dependence need separate oracles.
