# Lab L5: attention variants and the KV cache

Used with decks 12 to 16. CPU only, NumPy only.

`attention.py` holds one attention module per idea in Part III:

| Code | Idea | Deck |
|---|---|---|
| `GroupedAttention(n_kv_heads=...)` | MHA (`n_kv_heads = n_heads`), GQA, MQA (`n_kv_heads = 1`), with a KV cache | 12, 13 |
| `kv_bytes_per_token()` | 2 × KV heads × head dim × layers × bytes | 12, 13 |
| `mean_pool_to_gqa()` | Convert an MHA module to GQA by averaging each group's key and value projections | 13 |
| `blockwise_attention()` | Exact attention one block of keys at a time, with a running max and sum | 14 |
| `window_mask(window=, sinks=)` | Causal, sliding-window and sink-plus-window masks | 15 |
| `MLA` | A latent KV cache with decoupled RoPE; decoding with the up-projections absorbed | 16 |

Weights are random: the lab checks that each variant computes what its paper says, not that it has learned anything.

## Run

```bash
python -m unittest test_attention.py
```

The tests check that cached one-token-at-a-time decoding equals full recomputation for MHA, GQA, MQA
and MLA; that the cache sizes and byte counts match the decks; that block-by-block attention equals the
direct computation; and that MLA's absorbed decoding equals its explicit form.

## Worked online softmax: earlier state needs a new scale

Before task 4, trace one query over two one-key blocks with scores `[0, log 2]`
and scalar values `[10,20]`. Direct softmax weights are `[1/3,2/3]`, so the output
is `50/3`. The lab keeps a running maximum m, a shifted denominator l, and an
**unnormalized** weighted-value numerator u (`o` in the implementation). Output is u/l.

After the first block, `(m,l,u) = (0,1,10)`. The second block raises m to log 2.
Old exponentials were measured relative to 0; new ones are relative to log 2.
Multiply both old l and old u by `exp(0-log 2) = 1/2` before adding the new block:

| State after second block | l | u | Output u/l |
| --- | --- | --- | --- |
| Correctly rescaled old state | 1/2 + 1 = 3/2 | 10/2 + 20 = 25 | 50/3 |
| Deliberately omit both rescalings | 1 + 1 = 2 | 10 + 20 = 30 | 15 |

Run from the lab directory. Two identical queries give the same row twice; d=1
makes the usual `1/sqrt(d)` scale equal 1. **Noncausal** attention deliberately
lets both queries see both keys:

```python
import numpy as np
from attention import blockwise_attention

q = np.ones((2, 1), dtype=np.float64)
k = np.array([[0.], [np.log(2.)]])
v = np.array([[10.], [20.]])
scale = np.exp(0 - np.log(2.))
l_new = 1 * scale + 1
u_new = 10 * scale + 20
expected = u_new / l_new
np.testing.assert_allclose([scale, l_new, u_new, expected], [0.5, 1.5, 25, 50/3])
for block in (1, 2):
    actual = blockwise_attention(q, k, v, block=block, causal=False)
    np.testing.assert_allclose(actual, np.full((2, 1), expected), atol=1e-12)
wrong = (10 + 20) / (1 + 1)  # deliberately mix old and new reference maxima
assert not np.isclose(wrong, expected)
# Paired key/value permutation preserves this noncausal computation.
reverse = blockwise_attention(q, k[::-1], v[::-1], block=1, causal=False)
np.testing.assert_allclose(reverse, np.full((2, 1), expected), atol=1e-12)
print('scale / denominator / numerator:', scale, l_new, u_new)
print('correct / omitted rescaling:', round(expected, 6), wrong)
```

**Submit:** derive `scale=exp(m_old-m_new)` by rewriting each old exponential
with the new maximum. Explain why scaling only the denominator or only the numerator
also changes the answer. Then process the larger score first: the maximum never
increases on the second block, so the second rescaling factor is 1. A fixture with
that order alone can miss the omission; test a rising maximum too.

The permutation check applies to this noncausal paired K/V example. Reordering keys
under a causal mask requires preserving token-position semantics; do not transfer
this assertion blindly. These are forward arithmetic checks, not GPU timing, a fused
backward-memory result, a serving-cache pass or learned context-quality evidence.

Reading checked 2026-12-15: [FlashAttention (2022), arXiv v2, §3.1, tiling/softmax decomposition](https://arxiv.org/html/2205.14135v2#S3.SS1).
The numbers are an original course fixture using the existing NumPy function. The
paper and lab may represent normalized output versus unnormalized accumulation
differently; track the invariant u/l rather than matching variable names alone.

## Tasks

1. In `GroupedAttention.step`, print the cache shapes after 12 tokens for `n_kv_heads` = 8, 2 and 1.
   Relate the ratio to the factor h / G on deck 13.
2. Use `kv_bytes_per_token` with the Lab L0 configs to fill in the table on deck 13 for a 32K-token
   window. Which model fits a batch of 8 such sequences in 24 GB of cache?
3. `test_mean_pooled_model_is_closer_than_random_kv` compares mean pooling with random key and value
   heads. Add the third option from the GQA paper (keep the first head of each group) and rank all three.
4. In `blockwise_attention`, remove the rescaling by `scale`. Which test fails, and why does the running
   maximum make the rescaling necessary?
5. Use `window_mask(n, window=4, sinks=1)` in `GroupedAttention.forward`. How many cached keys does each
   query need? Write a `step` that keeps a rolling buffer of that size (deck 15).
6. In `MLA.step`, the query is multiplied by `W_uk` before it meets the cache. Write the explicit
   version that builds per-head keys from the cached latents, and count the multiplications per step for
   both. Then move RoPE onto the content key and explain why the absorbed form stops working (deck 16, slide 5).

## Context quality is a separate experiment

Use the [L3 controlled-context extension](../L3_positions/#context-evaluation) with deck 15's new closing page. Random-weight cache/recomputation equivalence checks the declared execution relationship; it cannot establish that a trained model retrieves or reasons over old evidence. Log the actual mask, visible information, tokenizer/template lengths and per-cell task outcomes before attributing a quality change to cache correctness. The new fixture builder performs zero model runs.

The supplied cache/recomputation equivalence tests cover full causal execution. The custom rolling-window `step` in task 5 is a student extension; validate it against a reference using the **same window/sink mask** before making an implementation claim. Do not relabel a full-causal equivalence pass as validation of an unimplemented windowed decoder.

## Mathematics → kernel → serving handoff — 2026-11-15 UTC

Use the [ARC-4 evidence map](../../references/attention_execution_links_2026_11.md) with architecture14 slide9, compute12 (pinned FA4 kernel dependencies) and compute35 (engine/source/KV roles). The existing blockwise/direct fixture checks only its CPU numerical relationship. Device implementation and serving/transport completion/ownership need their own evidence under fixed shape/dtype/scale/mask and eligible target contracts. No lab or test code changed; the original mathematical checkpoints remain in slide notes.
