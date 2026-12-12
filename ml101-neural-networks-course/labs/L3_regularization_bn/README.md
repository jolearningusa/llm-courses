# Lab L3: regularization and batch normalization

Used with decks 10 and 11. CPU only, NumPy only.

`regularization.py` builds an MLP from layers with hand-written `forward` and `backward`: `Linear`, `ReLU`,
`Dropout` (inverted) and `BatchNorm` (training and evaluation modes, running statistics).

| Experiment | What it shows | Deck |
|---|---|---|
| `regularization_table` | A 67,000-parameter MLP on 40 noisy points: no regularization, weight decay 10<sup>−2</sup>, dropout 0.5; final and best-checkpoint (early stopping) validation loss and accuracy | 10 |
| `batchnorm_lr_sweep` | An 8-hidden-layer MLP trained at learning rates 0.03, 0.3 and 1.0, with and without batch norm | 11 |

## Run

```bash
python regularization.py     # the numbers quoted in decks 10 and 11 (about 20 s)
python -m unittest           # 11 checks, about 15 s
```

## Worked mode check: the same example with different neighbors

Task 5 concerns evaluation behavior, not another training sweep. Use this tiny one-feature
fixture before comparing accuracy. `gamma=1` and `beta=0` stay at their initial values;
`momentum=1` deliberately makes one reference batch set the lab's running statistics.
This is a layer demonstration, not a fitted classifier.

```python
import numpy as np
from regularization import BatchNorm

def reference_layer():
    bn = BatchNorm(1, momentum=1.0)
    bn.forward(np.array([[0.], [2.]]), train=True)  # running mean 1, variance 1
    return bn

bn = reference_layer()
mean_before, var_before = bn.run_mean.copy(), bn.run_var.copy()
alone = bn.forward(np.array([[2.]]), train=False)[0, 0]
with_neighbor = bn.forward(np.array([[2.], [100.]]), train=False)[0, 0]
np.testing.assert_allclose(alone, with_neighbor)
np.testing.assert_array_equal(bn.run_mean, mean_before)
np.testing.assert_array_equal(bn.run_var, var_before)

# Independent layers avoid contaminating one comparison with another's updates.
wrong_large = reference_layer().forward(np.array([[2.], [100.]]), train=True)[0, 0]
wrong_small = reference_layer().forward(np.array([[2.], [0.]]), train=True)[0, 0]
wrong_single = reference_layer().forward(np.array([[2.]]), train=True)[0, 0]
print("eval alone / with neighbor:", round(alone, 6), round(with_neighbor, 6))
print("train with 100 / with 0 / alone:",
      round(wrong_large, 6), round(wrong_small, 6), round(wrong_single, 6))
assert wrong_large < -0.99 and wrong_small > 0.99 and wrong_single == 0
```

Expected values for the first row (`x=2`):

| Call | Statistics used | Output, rounded to six decimals |
| --- | --- | --- |
| evaluation, alone | frozen mean 1, variance 1 | 0.999995 |
| evaluation, next to 100 | same frozen statistics | 0.999995 |
| training, next to 100 | batch mean 51, variance 2,401 | -1.000000 |
| training, next to 0 | batch mean 1, variance 1 | 0.999995 |
| training, alone | batch mean 2, variance 0 | 0.000000 |

**Submit:** derive each value using `(x - mean) / sqrt(variance + 1e-5)`.
Explain both errors from accidentally using training mode: dependence on neighboring
examples and mutation of running statistics. Evaluation mode avoids those batch updates;
it does not repair statistics that were already contaminated. For task 5's classifier,
keep the checkpoint and input example fixed and vary only batch companions and mode.

Reading: Ioffe and Szegedy, [Batch Normalization v3, §3.1](https://arxiv.org/html/1502.03167v3#S3.SS1)
(checked 2026-12-08), for fixed statistics at inference. The example uses this lab's
running-variance convention, not the paper's unbiased population-variance estimator or a
framework compatibility check. No historical accuracy or learning-rate result is changed.

## Worked dropout check: reuse the forward mask in backward

For task 3, distinguish an expectation over masks from one sampled forward pass.
This lab's `p` is the **drop probability**. With keep probability `q = 1-p`, inverted
dropout uses `y = x * z/q`, where `z` is 1 with probability q and 0 otherwise.
For a fixed input coordinate, `E[y] = x` and `Var(y) = x² p/q`.

For `x=3` and `p=1/4`, the only possible training outputs are:

| Output | Probability | Contribution to E[y] |
| --- | --- | --- |
| 0 | 1/4 | 0 |
| 4 | 3/4 | 3 |

The expectation is 3; an individual output is never 3. A short sampled batch need
not average to 3 either. Evaluation returns 3 directly: scaling again by q would
incorrectly produce 2.25. Expectation preservation at this layer does not establish
that a nonlinear network's evaluation prediction equals its mean training prediction.

Run this from the lab directory. It exercises the existing NumPy `Dropout` class:

```python
import numpy as np
from regularization import Dropout

p = 0.25
x = np.full((2, 4), 3.0)
g = np.arange(1., 9.).reshape(x.shape)  # upstream dL/dy
layer = Dropout(p, np.random.default_rng(0))
y = layer.forward(x, train=True)
scaled_mask = y / x                   # safe here because every x is nonzero
dx = layer.backward(g)                # backward BEFORE another forward
np.testing.assert_allclose(dx, g * scaled_mask)
assert np.all(np.isclose(scaled_mask, 0) | np.isclose(scaled_mask, 1 / (1-p)))
assert np.any(scaled_mask == 0) and np.any(scaled_mask > 0)
print("training output:", y.tolist())
print("input gradient:", dx.tolist())
np.testing.assert_array_equal(layer.forward(x, train=False), x)
np.testing.assert_array_equal(layer.backward(g), g)
print("evaluation: identity in forward and backward")
```

**Submit:** derive `dL/dx = g * z/q` with the sampled mask held fixed, and explain
why resampling a mask during backward differentiates a different computation.
Draw the expected squared activation: `E[y²] = x²/q = 12` for the scalar above,
so preserving the mean does not preserve variance or squared magnitude.
In this teaching implementation each forward overwrites the layer's saved mask;
finish its matching backward before another forward. In particular, an intervening
evaluation forward clears the training mask. This describes the lab's manual layer,
not the lifetime behavior of a framework autograd graph. Use `0 <= p < 1` for this
exercise; the lab's `1/(1-p)` expression does not implement the p=1 boundary.

Reading checked 2026-12-12: [PyTorch 2.15 Dropout API](https://docs.pytorch.org/docs/2.15/generated/torch.nn.Dropout.html)
for training scaling and evaluation identity; [Srivastava et al., JMLR 2014](https://www.jmlr.org/papers/v15/srivastava14a.html)
for dropout motivation. The paper uses a retention-probability convention; this lab
uses drop probability p and moves scaling into training. This is an original layer
exercise, not a new classifier run or a PyTorch compatibility claim.

## Tasks

1. Derive the backward pass of `BatchNorm` (the two correction terms) on paper and compare it with the code.
2. Sweep the weight decay from 10<sup>−4</sup> to 10<sup>−1</sup> and plot final validation loss against it.
   Where does it start to underfit?
3. Combine dropout 0.5 with early stopping and with weight decay. Which combination has the best
   validation loss?
4. Grow the training set from 40 to 400 points and rerun `regularization_table`. How much does each
   regularizer still help?
5. Train with batch norm and evaluate in training mode by mistake (`train=True`). How do the predictions
   change with the batch size used for evaluation?
6. Replace `BatchNorm` by a layer norm (statistics over features for each example) and rerun the learning-rate
   sweep.

## Checks

Batch norm standardizes in training, matches finite differences, and in evaluation mode gives an example the
same output alone or in a batch; inverted dropout keeps the expected activation and is the identity at
evaluation; every gradient of a network with batch norm matches finite differences; weight decay with SGD is an
L2 penalty; the unregularized network memorizes the flipped labels and its validation loss doubles after its best
point; weight decay halves the final validation loss and stops it fitting every flipped label; dropout's best
checkpoint beats the unregularized one; and batch norm trains at every learning rate in the sweep while the plain
network diverges at the largest.
