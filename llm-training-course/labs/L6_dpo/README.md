# Lab L6: DPO, IPO and SimPO from log-probabilities

Used with decks 22 to 24. CPU only, Python 3.10+ and NumPy. Every run takes about a second.

Direct preference methods train on pairs with a loss that needs only log-probabilities: the policy's,
and for DPO and IPO the frozen reference model's. This lab writes the three losses with their gradients,
then trains a policy over six answers to one prompt on exact expected preferences. That makes it
possible to check DPO's central claim: its optimum is the KL-regularized RLHF policy, with no reward
model and no RL.

| File | What it holds | Deck |
|---|---|---|
| `losses.py` | DPO, IPO and SimPO losses and their derivatives with respect to the policy log-probabilities; DPO's implicit reward | 22, 23 |
| `bandit.py` | A softmax policy over K answers trained on the expected loss over all pairs, Bradley-Terry preferences, the closed-form RLHF optimum, and the deterministic-preference case | 22, 23 |

## Run

```bash
python -m unittest test_dpo.py   # about a second
python bandit.py                 # beta = 0.5
python bandit.py --beta 0.1
```

## Checks

- Each loss matches its formula, and its gradients match finite differences.
- At the reference policy the DPO loss is log 2 and the gradient weight is β/2.
- Repeating both answers k times leaves the SimPO loss unchanged (log-probabilities and lengths both scale
  by k); a margin of summed log-probabilities changes.
- Trained on Bradley-Terry preferences from a reward r, DPO reaches
  π\*(y) ∝ π<sub>ref</sub>(y) exp(r(y)/β), the RLHF optimum, to 10<sup>−6</sup> for β = 0.2, 0.5 and 2, and its
  implicit reward β log(π/π<sub>ref</sub>) equals r up to one constant (Rafailov et al.,
  [arXiv:2305.18290](https://arxiv.org/abs/2305.18290) Eqs. 4–5).
- **Deterministic preferences:** when one answer always wins, DPO keeps driving the loser's probability
  toward zero whatever β is, while IPO stops at π(loser) = σ(−1/(2τ)), the value Azar et al. derive
  ([arXiv:2310.12036](https://arxiv.org/abs/2310.12036) §5.3.1).

## Reference results

`python bandit.py` on our machine (NumPy 2.5):

```text
DPO against the closed-form RLHF optimum, K = 6, beta = 0.5
answer   reward   pi_ref   pi_DPO      pi*
     0    1.304   0.1611   0.6550   0.6550
     1    0.947   0.1245   0.2479   0.2479
     2   -0.704   0.2695   0.0198   0.0198
     3   -1.265   0.1578   0.0038   0.0038
     4   -0.623   0.0831   0.0072   0.0072
     5    0.041   0.2040   0.0664   0.0664
max |log pi_DPO - log pi*| = 9.77e-15

Two answers, answer 0 always preferred, uniform reference
beta or tau  steps  DPO pi(1)  IPO pi(1) IPO target
        0.1   1000   3.47e-10     0.0067     0.0067
        0.1  10000   1.44e-20     0.0067     0.0067
        1.0   1000   1.00e-03     0.3775     0.3775
        1.0  10000   1.00e-04     0.3775     0.3775
```

## Worked margin: raw answer likelihood is not the DPO margin

Before task 1, hold one prompt, its chosen/rejected labels and a frozen reference
fixed. Write `h = log(policy_w/policy_l) - log(reference_w/reference_l)` and
`z = beta*h`. DPO's per-pair loss is `-log sigmoid(z)`. The chosen answer can have
higher policy probability than the rejected answer while h is negative: it may be
**less favored relative to the reference**.

Take reference probabilities `(0.8, 0.1)` and beta=0.5. These are probabilities of
whole answers; the remaining mass belongs to other answers. All probabilities are
positive, and the chosen answer is more likely in every row:

| Policy (chosen, rejected) | Policy odds | Reference odds | z | Loss | Gradient magnitude beta·sigmoid(−z) |
| --- | ---: | ---: | --- | --- | --- |
| (0.6, 0.3) | 2 | 8 | −log 2 | log 3 | 1/3 |
| (0.8, 0.1) | 8 | 8 | 0 | log 2 | 1/4 |
| (0.8, 0.025) | 32 | 8 | log 2 | log(3/2) | 1/6 |

For the first row, `(0.6/0.8)/(0.3/0.1) = 1/4`, so multiplying its log by
beta gives −log 2. The negative margin is about the **reference-adjusted pair**,
not a claim that `policy_w < policy_l` or that the human label has changed.

Run from the lab directory; this calls the supplied NumPy `dpo` function:

```python
import numpy as np
from losses import dpo

pw = np.array([0.6, 0.8, 0.8])
pl = np.array([0.3, 0.1, 0.025])
lw, ll = np.log(pw), np.log(pl)
rw, rl = np.log(0.8), np.log(0.1)
beta = 0.5
z = beta * ((lw-rw) - (ll-rl))
loss, gw, gl = dpo(lw, ll, rw, rl, beta=beta)
np.testing.assert_allclose(z, [-np.log(2), 0, np.log(2)], atol=1e-12)
np.testing.assert_allclose(loss, np.log([3, 2, 1.5]), atol=1e-12)
np.testing.assert_allclose(-gw, [1/3, 1/4, 1/6], atol=1e-12)
np.testing.assert_allclose(gl, -gw)
assert np.all(pw > pl) and z[0] < 0
print('losses:', np.round(loss, 6).tolist())
print('gradient magnitudes:', np.round(-gw, 6).tolist())
```

**Submit:** derive `dL/dlw = -beta*sigmoid(-z)` and the opposite derivative for ll.
Explain why subtracting the reference margin changes both loss and gradient weight;
then compute what would go wrong if you used only `beta*(lw-ll)`. The reference is
frozen. These returned derivatives are with respect to log-probabilities: a real
policy still needs the chain rule through its normalized logits/shared parameters.
Do not treat the two answer probabilities as independent unconstrained parameters.

Reading checked 2026-12-14: [DPO v3, §4, Eq. 7 and the following gradient](https://arxiv.org/html/2305.18290v3#S4).
The table is original probability arithmetic executed against the lab loss, not a
trained language-model result or a new preference-quality comparison. Historical
bandit reference results and the later support/length-bias tasks remain unchanged.

## Tasks

1. Derive the DPO gradient by hand from the loss and check it against `dpo()`. Why does the weight
   σ(−z) matter? Replace it with a constant and train: what happens to the losing answers?
2. Sample a finite data set: three comparisons per pair from the Bradley-Terry probabilities. Train DPO
   and IPO on the empirical frequencies. Which drifts further from π\* in KL, and which answers drive it?
3. Give one answer zero reference probability support (a very negative reference log-prob) and no data.
   What does DPO do to it, and what would PPO with a KL penalty do (deck 24, Xu et al.)?
4. Write KTO's loss (deck 23) for unpaired examples marked desirable or undesirable, with the reference
   point z<sub>0</sub> held fixed, and train the bandit with it. How close does it get to π\*?
5. Write ORPO's odds-ratio term on top of a negative log-likelihood term. Why does it need no reference
   model, and what plays the reference's role?
6. Simulate length bias: make each answer's log-probability a per-token value times a length, let the
   preferred answers be longer on average, and compare what DPO and SimPO learn to favour.
