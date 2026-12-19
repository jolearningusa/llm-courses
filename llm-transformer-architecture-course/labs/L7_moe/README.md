# Lab L7: a top-k MoE layer and load balancing

Used with decks 19 to 22. CPU only, NumPy only.

`moe.py` builds one mixture-of-experts layer and the tools to keep it balanced:

| Code | Idea | Deck |
|---|---|---|
| `MoE(n_experts, k)` | Router, softmax over the top-k logits, SwiGLU experts | 19, 21 |
| `MoE(capacity_factor=...)` | Expert capacity; over-capacity routing assignments are skipped (see trace below) | 19, 20 |
| `MoE(n_shared=...)` | Shared experts that process every token | 22 |
| `switch_aux_loss()` | α · N · Σ f<sub>i</sub> P<sub>i</sub> | 20 |
| `aux_loss_grad_step()` | One gradient step on the router for that loss | 20 |
| `LossFreeBalancer` | Per-expert bias for choosing experts, raised for underloaded and lowered for overloaded experts | 22 |
| `max_violation()` | MaxVio = (max load − mean load) / mean load | 22 |
| `moe_params()` | Total and active parameters of a Mixtral-style model | 21 |

## Run

```bash
python -m unittest test_moe.py
python moe.py
```

`python moe.py` routes a stream of 300 skewed batches (256 tokens, 8 experts, top-2) three ways. Our run:

| Routing | MaxVio, last 20 batches |
|---|---|
| Untrained router | 1.275 |
| Router trained on the Switch loss only (loss 1.318 → 1.004) | 0.181 |
| Loss-free bias, u = 0.01 | 0.201 |

It also prints Mixtral 8x7B's size from its Table 1 shape: 46.70B total and 12.88B active parameters, the
paper's "47B" and "13B".

The tests check that top-k with k = N equals a dense mixture; that gates sum to one; that capacity is
respected and dropped routing assignments are counted; that the Switch loss is 1 under uniform routing and N when
collapsed; that the loss-free bias changes which experts are chosen but not the gate values; that both
balancing methods cut MaxVio by more than 3×; and the Mixtral and C(64, 8) numbers on the decks.

## Worked capacity trace: routing assignments versus tokens

For task 2, `info["dropped"]` counts rejected **token–expert assignments**. With top-2,
a token can lose one assignment and retain the other. Count affected tokens and tokens
with no surviving routed assignment separately.

Use three tokens, three experts, top-2 and an aggressively small teaching capacity factor
of 0.5. The lab uses `ceil(T * k / N * capacity_factor)`, so each expert accepts one
assignment. The loop visits token 0, 1, 2, then their chosen slots in order:

| Token | Chosen experts (ordered) | Accepted experts | Dropped assignments |
| --- | --- | --- | --- |
| 0 | `[0, 1]` | `[0, 1]` | 0 |
| 1 | `[0, 2]` | `[2]` | 1 |
| 2 | `[1, 2]` | `[]` | 2 |

Expert counts are `[1, 1, 1]`: three accepted plus three dropped assignments account
for all `T*k = 6` offered assignments. Two tokens are affected; one loses both slots.
The model computes gates before capacity filtering and does **not** renormalize surviving
gates afterward. Token 1 keeps approximately 0.268941 of its original gate mass.

Run from this lab directory with NumPy and assertions enabled:

```python
import numpy as np
from moe import MoE, swiglu

x = np.eye(3)
moe = MoE(3, 4, 3, k=2, rng=np.random.default_rng(0),
          capacity_factor=0.5, n_shared=0)
# Identity inputs make these the three token logits, with no top-k ties.
moe.W_router[:] = [[3., 2., 0.], [3., 0., 2.], [0., 3., 2.]]
y, info = moe.forward(x)
assert moe.capacity(3) == 1
np.testing.assert_array_equal(info['chosen'], [[0, 1], [0, 2], [1, 2]])
np.testing.assert_array_equal(info['counts'], [1, 1, 1])
assert info['dropped'] == 3
assert int(info['counts'].sum()) + info['dropped'] == len(x) * moe.k

# Hand-traced accepted slots in token/slot order; not inferred from output zeros.
kept = np.array([[True, True], [False, True], [False, False]])
accepted = kept.sum(axis=1)
assert np.count_nonzero(accepted < moe.k) == 2  # At least one assignment lost.
assert np.count_nonzero(accepted == 0) == 1     # All routed assignments lost.
p = np.exp(1.) / (1. + np.exp(1.))
np.testing.assert_allclose(info['gates'], np.tile([p, 1.-p], (3, 1)))
mass = (info['gates'] * kept).sum(axis=1)
np.testing.assert_allclose(mass, [1., 1.-p, 0.])

expected = np.zeros_like(x)
expected[0] = (p * swiglu(x[0:1], *moe.experts[0])[0] +
               (1.-p) * swiglu(x[0:1], *moe.experts[1])[0])
expected[1] = (1.-p) * swiglu(x[1:2], *moe.experts[2])[0]
np.testing.assert_allclose(y, expected, atol=1e-12)
np.testing.assert_array_equal(y[2], [0., 0., 0.])
print('accepted per expert / dropped slots:', info['counts'].tolist(), info['dropped'])
print('affected tokens / fully dropped:', 2, 1)
print('surviving gate mass:', mass.round(6).tolist())
```

**Predict and submit:** reorder the three input rows, keeping the same router, and trace
which original tokens lose assignments. Why can aggregate expert counts hide this change?
Derive the surviving mass of a partially served token before checking its output. This
fixture has no shared experts, so token 2's **MoE branch output** is zero; `MoE.forward`
does not add a Transformer residual connection. A surrounding residual or a shared expert
can still contribute. Zero output alone is not a reliable dropped-token counter.

Source comparison: [Switch Transformers v3 §2.2](https://arxiv.org/html/2101.03961v3#S2.SS2)
(2022-06-16, checked 2026-12-18) explains capacity and overflow for top-1 routing,
where one routing assignment corresponds to one token. This course's top-k loop and
rounding/gating rules are teaching choices derived from `moe.py`, not a Switch benchmark
reproduction or a rule for every MoE implementation. No model quality or device throughput
is measured by this trace.

## Tasks

1. Plot the expert loads per batch (a heatmap of `info["counts"]`) for the three routings in `main()`.
2. Set `capacity_factor` to 1.0, 1.25 and 2.0 for the untrained router and count dropped routing assignments, affected tokens and fully dropped tokens. Which
   assignments are skipped first in `forward`, and why is token-order priority a poor rule for a real model?
3. The demo uses u = 0.01, ten times the paper's 0.001, because its router logits are on a different
   scale and the run is short. Try u = 0.001 and u = 0.1. Which converges, which oscillates (deck 22)?
4. `aux_loss_grad_step` trains the router on the balance loss alone, so balance is free. In a real model
   the router also gets language-modeling gradients. Explain in two sentences why that is where the
   auxiliary loss starts to hurt quality, and why the bias method avoids it.
5. Split each of 8 experts into 4 (32 experts, `d_ff` ÷ 4, k = 8) and add 1 shared expert. Check the
   active expert parameters equal the 8-expert top-2 layer's (DeepSeekMoE, deck 22).
6. Use `moe_params` on a DeepSeek-V3 or Qwen3 MoE config. What does it miss (MLA, shared experts,
   dense first layers), and how would you extend it?
