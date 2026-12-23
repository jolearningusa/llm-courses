# Lab L8: Distillation with a temperature, forward and reverse KL, on-policy

Used with decks 29 and 30. CPU only, Python 3.10+ and NumPy. Every run takes about a second.

Distillation trains a student on a teacher's distribution instead of on one-hot labels. The lab looks at
the two choices that separate the methods in the decks. The first is the temperature of Hinton-style
knowledge distillation and why the soft loss is multiplied by T². The second is the direction of the KL
divergence: supervised KD on teacher outputs minimizes the forward KL, while MiniLLM and on-policy GKD
minimize the reverse KL on the student's own samples. A one-Gaussian student fitted to a two-mode teacher
shows the difference.

| File | What it holds | Deck |
|---|---|---|
| `kd.py` | Softened softmax, the soft cross-entropy and its gradient (q − p)/T, and the combined loss α·T²·soft + (1 − α)·hard | 29 |
| `modes.py` | A two-Gaussian teacher on a grid, a Gaussian student, forward KL, reverse KL and the generalized JSD, their exact gradients, the on-policy (policy-gradient) estimate, and an Adam loop | 30 |

## Run

```bash
python -m unittest test_kd.py   # about a second
python kd.py
python modes.py
```

## Checks

- The soft cross-entropy gradient matches finite differences at T = 1, 3 and 10.
- At high temperature, T² times the gradient approaches (z − v)/N for zero-mean logits: distillation
  becomes logit matching (Hinton et al., [arXiv:1503.02531](https://arxiv.org/abs/1503.02531) §2.1).
- The generalized JSD of GKD, divided by β(1 − β), tends to the forward KL as β → 0 and to the reverse KL
  as β → 1 (Agarwal et al., [arXiv:2306.13649](https://arxiv.org/abs/2306.13649)).
- Both exact KL gradients match finite differences, and the on-policy estimate from student samples
  averages to the exact reverse-KL gradient.
- **Forward KL covers both modes:** from three starts the student ends near the mixture mean (−0.6) with
  σ wider than the mixture's own spread.
- **Reverse KL picks one mode:** started right of centre the student settles on the +3 mode with σ = 0.8,
  started left of centre on the −3 mode. On-policy training from samples reaches the same +3 mode.

## Reference results

`python modes.py` on our machine (NumPy 2.5):

```text
teacher: modes at -3 and +3 (weights 0.6 and 0.4), std 0.8 each; mixture mean -0.6, std 3.05
student: one Gaussian, starting at mu=1.5, sigma=0.61 unless stated
                     objective      mu   sigma  KL(p||q)  KL(q||p)
    forward KL (supervised KD)  -0.660   3.202     0.653     1.604
             reverse KL, exact   2.999   0.802    16.115     0.916
 reverse KL, on-policy samples   2.998   0.787    16.746     0.916
  reverse KL, start at mu=-1.5  -2.999   0.801    10.538     0.511
        reverse KL, start wide  -0.492   2.761     0.671     1.525
```

Two things in this table are worth reading slowly. Reverse KL chose the lighter mode (weight 0.4) because
it was nearer the start: it is not a search for the best mode, and the −3 solution has the lower reverse
KL. And started wide (σ = 1.65), reverse KL stalls in a broad local optimum between the modes, where the
gradient is zero. Mode seeking is a tendency of the objective near a mode, not a guarantee from any start.
The forward-KL σ (3.2) is a little above the mixture's 3.05 because the student is normalized on a grid
cut at ±8.

## Worked loss reading: a perfect soft-target match still has positive loss

Let `p = softmax(v/T)` be the frozen teacher distribution and `q = softmax(z/T)`
the student. `soft_ce` returns cross-entropy `CE(p,q) = -sum(p*log(q))`, not KL.
For fixed teacher and temperature, `CE(p,q) = H(p) + KL(p||q)`. The teacher entropy
is constant with respect to student logits, so CE and forward KL have the same
student gradient and minimizer. Their values differ: when `q = p`, KL and the
gradient are zero, while CE equals the teacher's generally positive entropy.

| Quantity at a matched student | Value |
| --- | --- |
| `soft_ce(v, v, T)` | `H(softmax(v/T))` |
| `soft_ce_grad(v, v, T)` | Zero vector |
| Soft-only `kd_loss(..., alpha=1)` | `T² * H(softmax(v/T))` |

Run from this lab directory with NumPy and assertions enabled:

```python
import numpy as np
from kd import softmax, soft_ce, soft_ce_grad, kd_loss

v = np.log(np.array([0.6, 0.3, 0.1]))  # Frozen teacher logits.
perturbed = v + np.array([0.2, -0.1, 0.0])
print('T case CE H KL gradient_norm')
for T in (1.0, 4.0):
    p = softmax(v, T)
    entropy = -np.sum(p * np.log(p))
    for name, z in (('match', v.copy()), ('perturbed', perturbed)):
        q = softmax(z, T)
        ce = soft_ce(z, v, T)
        kl = np.sum(p * np.log(p / q))
        grad = soft_ce_grad(z, v, T)
        np.testing.assert_allclose(ce - entropy, kl, atol=1e-12)
        np.testing.assert_allclose(kd_loss(z, v, label=0, T=T, alpha=1.0),
                                   T * T * ce, atol=1e-12)
        if name == 'match':
            assert ce > 0
            np.testing.assert_allclose(grad, 0, atol=1e-12)
            np.testing.assert_allclose(kl, 0, atol=1e-12)
        else:
            assert kl > 0 and np.linalg.norm(grad) > 0
        print(T, name, *(round(float(x), 6) for x in
                         (ce, entropy, kl, np.linalg.norm(grad))))

# A perfect match at T=4 can have higher raw CE than a mismatch at T=1.
assert soft_ce(v, v, 4.0) > soft_ce(perturbed, v, 1.0)
print('cross-temperature raw-CE comparison reverses match quality: True')
```

The last assertion compares **different objectives**, because changing T changes
the teacher targets and their entropy. Raw CE values across temperatures cannot
rank how closely the student matches its corresponding targets. Report T and
which quantity you measured; inspect the matched-temperature KL or probability
error for this diagnostic. Such a match does not establish held-out task quality.

**Submit:** expand `sum(p*log(p/q))` to derive the entropy offset. Explain why
subtracting H(p) changes the reported value but not the student gradient when the
teacher and T are fixed. Explain why the mixed objective with `alpha < 1` need
not be minimized by matching the teacher: the hard-label term still contributes.
The `T²` multiplier rescales the soft term and its gradient; it does not remove
its entropy offset. Keep the perturbed student as a nonzero-error control.

Primary reading: [SciPy 1.18.0 entropy Notes](https://docs.scipy.org/doc/scipy-1.18.0/reference/generated/scipy.stats.entropy.html#notes),
checked 2026-12-23, defines entropy, relative entropy and their cross-entropy
relation. The worksheet calls the unchanged NumPy lab helpers, not SciPy; no new
classifier training, package qualification or model-quality result is claimed.

## Tasks

1. Train a small classifier (for example on scikit-learn's digits) as a teacher, then a smaller student
   with `kd_loss` at T = 1, 4 and 20 and α from 0 to 1. Where does the T² factor matter, and what happens
   if you leave it out at T = 20?
2. Remove one class from the student's training set, as Hinton et al. did with the digit 3. How much of
   that class does the distilled student still get right from soft targets alone?
3. Fit the student with the JSD(β) objective for β = 0.1, 0.5 and 0.9 (write its gradient, or use finite
   differences). Where does the fitted Gaussian move as β grows?
4. Implement MiniLLM's teacher-mixed sampling: draw each on-policy sample from α·p + (1 − α)·q and
   reweight with the importance ratio q/(α·p + (1 − α)·q). Does it escape the wide local optimum?
5. Change the teacher weights to 0.9 and 0.1 and the student start to the light mode. What does each
   objective's answer cost in the other's divergence, and which student would you rather sample from?
