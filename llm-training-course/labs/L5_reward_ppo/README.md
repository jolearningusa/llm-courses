# Lab L5: a Bradley-Terry reward model and PPO with a KL penalty

Used with decks 18 to 20. CPU only, Python 3.10+ and PyTorch 2. Every run takes a few seconds.

RLHF fits a reward model to pairwise preferences, then optimizes a policy against it with PPO while a KL
penalty keeps it near the reference model. This lab does all three in a toy world small enough to know
the right answers: 400 candidate responses, each a point in two dimensions, and a hidden **gold** reward
that stands for what people want. The gold reward likes one direction but punishes extremes. The
reference policy, standing in for the SFT model, mostly produces moderate responses, so that is where the
preference data comes from.

| File | What it holds | Deck |
|---|---|---|
| `preferences.py` | The toy world, preference pairs labeled by Bradley-Terry on the gold reward, the Bradley-Terry loss, a linear reward model and its held-out pair accuracy | 18 |
| `ppo.py` | PPO's clipped objective, generalized advantage estimation, the KL-penalized reward, and PPO on a policy that tilts the reference policy | 19, 20 |
| `rlhf.py` | Fits the reward model, then runs PPO against it at several KL weights β and reports the proxy and gold rewards | 18–20 |

## Run

```bash
python -m unittest test_rlhf.py   # about 3 seconds
python rlhf.py                    # 2,000 comparisons, β from 1 to 0.1
python rlhf.py --pairs 30         # a reward model from 30 comparisons
```

## Checks

- The Bradley-Terry loss is −log σ(r<sub>w</sub> − r<sub>l</sub>), and the two orders of a pair have
  probabilities that sum to one.
- The reward model trained on 2,000 comparisons orders over 85% of held-out pairs as the gold reward
  does, and one trained on 30 comparisons does worse.
- The clipped objective equals min(ρA, clip(ρ, 1 − ε, 1 + ε)A), and its gradient is zero once the ratio
  is past the clip in the direction the advantage favours.
- Twenty epochs on one batch at a large learning rate: with clipping the policy moves less than 0.3 nats
  of KL; without it, over 30 times further.
- The KL-regularized optimum of a linear reward w·φ is the reference policy tilted by θ = w/β; PPO
  reaches it within 2% at β = 0.5.
- **Overoptimization:** as β shrinks, KL to the reference and the proxy reward rise together, while the
  gold reward peaks at an intermediate KL and then falls below its value at β = 1 (deck 20; Gao et al.,
  [arXiv:2210.10760](https://arxiv.org/abs/2210.10760)).
- GAE with λ = 0 is the one-step TD error; with λ = 1 (and γ = 1) it is the return minus the value.

## Reference results

`python rlhf.py` on our machine (PyTorch 2.15, CPU):

```text
reward model from 2000 comparisons: w = [0.915 0.41 ], held-out pair accuracy 0.908

reference policy: proxy -0.078, gold -0.561
  beta            theta           w/beta  KL(pi||ref)    proxy     gold
  1.00      [0.91 0.41]      [0.91 0.41]        0.260    0.438   -0.087
  0.50      [1.83 0.82]      [1.83 0.82]        1.002    0.936    0.149
  0.30      [3.05 1.37]      [3.05 1.37]        2.517    1.508    0.113
  0.20      [4.57 2.05]      [4.57 2.05]        5.016    2.112   -0.263
  0.10      [8.96 4.1 ]      [9.15 4.1 ]       10.148    2.869   -1.240
```

The reward model is linear and the gold reward is not: it is right near the reference policy, where the
data is, and keeps rising in the liked direction where there is none. The policy follows it there.

## Worked clipping directions: keep the minimum for both advantage signs

`clipped_objective` is a surrogate to **maximize**. For one sample it returns
`min(rho*A, clamp(rho, 0.8, 1.2)*A)` when epsilon is 0.2. It does not simply
replace rho by its clamped value. Which branch is selected depends on the sign
of the fixed advantage A:

| A | rho | Selected objective | Derivative with respect to new log-probability |
| --- | --- | --- | --- |
| +1 | 0.5 | 0.5 | 0.5 |
| +1 | 1.0 | 1.0 | 1.0 |
| +1 | 1.5 | 1.2 | 0 |
| −1 | 0.5 | −0.8 | 0 |
| −1 | 1.0 | −1.0 | −1.0 |
| −1 | 1.5 | −1.5 | −1.5 |

For A>0, increasing action probability is favored, so improvement beyond the
upper clip stops increasing this term. For A<0, decreasing probability is favored,
so improvement below the lower clip stops increasing it. A move in the harmful
direction retains the unclipped penalty, even outside the interval. The clamp
in this expression does not project the policy's actual probabilities into a box.

Run from the lab directory with PyTorch and assertions enabled:

```python
import math
import torch
from ppo import clipped_objective

# A selected action with old probability 0.2; all new probabilities are valid.
old = torch.tensor([math.log(0.2)], dtype=torch.float64)
cases = [(1., 0.5, 0.5, 0.5), (1., 1., 1., 1.), (1., 1.5, 1.2, 0.),
         (-1., 0.5, -0.8, 0.), (-1., 1., -1., -1.), (-1., 1.5, -1.5, -1.5)]
print('advantage ratio objective d_objective/d_logp_new')
for advantage, ratio, expected_value, expected_grad in cases:
    new = torch.tensor([math.log(0.2 * ratio)], dtype=torch.float64, requires_grad=True)
    adv = torch.tensor([advantage], dtype=torch.float64)  # Fixed, like old.
    objective = clipped_objective(new, old, adv, eps=0.2)
    objective.backward()
    assert math.isclose(objective.item(), expected_value, abs_tol=1e-12)
    assert math.isclose(new.grad.item(), expected_grad, abs_tol=1e-12)
    print(advantage, ratio, round(objective.item(), 6), round(new.grad.item(), 6))

# Wrong simplification: always clamp, discarding the minimum.
wrong = min(max(1.5, 0.8), 1.2) * -1
assert math.isclose(wrong, -1.2) and not math.isclose(wrong, cases[-1][2])
print('always-clamp counterexample:', wrong, 'instead of', cases[-1][2])
```

On an active unclipped branch, `d(rho*A)/d(logp_new) = rho*A`; on a selected
constant branch it is zero. The fixture uses one sample per call, so no extra
batch-mean factor appears. A batch of N terms introduces 1/N. These points avoid
the nondifferentiable clip boundaries; they do not specify a boundary subgradient.

**Submit:** explain why always clamping gives the wrong negative-advantage value
in the final control. Repeat the harmful-direction argument for positive A at
rho=0.5. Negate the objective to form a minimized loss and state how the derivative
signs change. A zero derivative for one clipped sample does not freeze the policy:
other samples, shared parameters, regularizers and optimizer state can still move
it. Keep KL measurement and update controls separate; clipping is not a hard KL
constraint or a guarantee that every ratio stays in the interval.

Primary reading checked 2026-12-26: [PPO v2, §3, Eq. 7 and Figure 1](https://arxiv.org/pdf/1707.06347v2#page=3),
2017-08-28 revision. This original CPU scalar/autograd exercise calls the unchanged
lab helper; it adds no RL training result, reward-quality comparison or framework
qualification. Historical reference runs remain intact.

## Tasks

1. Plot the gold reward against √KL for many values of β. Fit Gao et al.'s best-of-n form d(α − βd) and
   their RL form d(α − β log d). Which fits this toy better?
2. Run with `--pairs 30`. How does a worse reward model change where the gold reward peaks?
3. Give the reward model the feature |φ|² as well. Does overoptimization go away? What does that say about
   reward models that can represent the true preference?
4. Turn off the advantage baseline (use R instead of R − mean R). How much noisier is training?
5. Set ε = 0.05 and ε = 1.0 in `ppo_step`. How many iterations does PPO need to reach θ = w/β, and how
   large is each step's KL?
6. Write best-of-n sampling: draw n responses from the reference policy and keep the one the reward model
   likes best. Compare its gold reward with PPO's at the same KL, using log n − (n − 1)/n as the KL of
   best-of-n (deck 20).
7. Replace the gold labels with a biased "AI labeler" that prefers the first answer of a pair 20% of the
   time regardless of quality. How much does held-out pair accuracy drop? Then score each pair in both
   orders and average, as RLAIF does (deck 21). How much comes back?
