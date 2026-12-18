# Lab L0: linear and logistic models from scratch

Used with decks 01 to 04. CPU only, NumPy only.

`linear_models.py` implements, with every gradient written by hand:

| Part | Functions | Deck |
|---|---|---|
| Least squares | `fit_least_squares` (normal equations, optional ridge), `mse`, `mse_grad` | 01 |
| Gradient descent | `gradient_descent` (full batch), `sgd_linear` (mini-batch, shuffled epochs) | 01, 03 |
| Classification | `sigmoid`, `binary_cross_entropy`, `softmax`, `log_softmax`, `softmax_cross_entropy` and their gradients | 02 |
| Checking | `numerical_grad` (central differences), `relative_error` | 03 |
| Generalization | `polynomial_features`, `degree_sweep` (training and validation error by degree) | 04 |

## Run

```bash
python linear_models.py      # the numbers quoted in decks 01, 02 and 04
python -m unittest           # 15 checks, under a second
```

## Worked gradient check: check the loss you actually wrote

Run from this directory with NumPy installed. For this lab,
`mse = mean((X @ w - y)**2)`, so its gradient is `(2/n) * X.T @ (X @ w - y)`.
The factor of two belongs to this definition; a loss with an extra factor of one half
has a different gradient. Keep the scalar objective and analytic gradient consistent.

```python
import numpy as np
from linear_models import mse, mse_grad, numerical_grad, relative_error

X = np.array([[1., 2.], [3., 4.]], dtype=np.float64)
y = np.array([1., -1.], dtype=np.float64)
w = np.array([0.2, -0.3], dtype=np.float64)
analytic = mse_grad(X, y, w)
print("loss:", mse(X, y, w))               # 1.06
print("analytic:", analytic)              # [-0.2 -1.2]
for eps in (1e-4, 1e-5, 1e-6):
    numeric = numerical_grad(lambda v: mse(X, y, v), w.copy(), eps=eps)
    print(eps, relative_error(analytic, numeric))
    np.testing.assert_allclose(analytic, numeric, rtol=1e-6, atol=1e-8)

# Deliberate wrong answer: omit the factor of two.
wrong = analytic / 2
print("wrong-gradient error:", relative_error(wrong, numeric))  # about 1/3
assert relative_error(wrong, numeric) > 0.3
```

The residual is `[-1.4, 0.4]`; multiplying it by `X.T` gives `[-0.2, -1.2]`
because `2/n = 1` here. Submit those intermediate values, your epsilon/error table,
and an explanation of why the deliberately wrong answer fails. A decreasing training
loss alone cannot catch this error: halving a gradient can look like halving the learning rate.

Keep data and parameters fixed during the check, use floating-point arrays, and test away
from an optimum where the true gradient is almost zero. Central differences subtract
nearby loss values; making epsilon arbitrarily tiny can amplify rounding error. When
both derivatives are near zero, inspect absolute error as well as this lab's relative
error. Agreement on this small smooth fixture is a debugging check, not a proof for all inputs.

Reading: Goodfellow, Bengio and Courville, [Deep Learning, Chapter 4](https://www.deeplearningbook.org/contents/numerical.html),
§§4.1 and 4.3 (rounding and gradients), checked 2026-12-05. The fixture and deliberate
factor-of-two error above are original course exercises; see the [bibliography](../../references/bibliography.md).

## Worked stability check: compute the loss in log space

Task 4 prevents exponential overflow by subtracting each row's maximum. That does
not guarantee every output probability is representable. For logits `[1000,-1000]`,
the shifted logits are `[0,-2000]`. In float64, `exp(-2000)` rounds to zero, even
though the mathematical probability is positive. Taking its log afterward loses
the finite log-probability that a direct log-softmax calculation can retain.

Let the true class be the second column (index 1):

| Calculation | Float64 result for this fixture |
| --- | --- |
| Stable softmax | `[1,0]` |
| `-log(softmax(...)[1])` | infinity |
| Direct log-softmax | `[0,-2000]` |
| Cross-entropy from direct log-softmax | 2000 |
| Gradient with respect to the two logits | `[1,-1]` |

Run from the lab directory using the provided functions:

```python
import numpy as np
from linear_models import (softmax, log_softmax, softmax_cross_entropy,
                           softmax_cross_entropy_grad)

X = np.array([[1.]], dtype=np.float64)
W = np.array([[1000., -1000.]], dtype=np.float64)
y = np.array([1])
Z = X @ W
prob = softmax(Z)
logprob = log_softmax(Z)
with np.errstate(divide='ignore'):  # the deliberate log(0) comparison only
    wrong_loss = -np.log(prob[0, y[0]])
loss = softmax_cross_entropy(X, y, W)
grad = softmax_cross_entropy_grad(X, y, W)
assert prob[0, 1] == 0 and np.isinf(wrong_loss)
np.testing.assert_allclose(logprob, [[0., -2000.]])
np.testing.assert_allclose(log_softmax(Z + 10000), logprob)
assert loss == 2000 and np.isfinite(loss)
np.testing.assert_allclose(grad, [[1., -1.]])
print('probability / log-probability:', prob.tolist(), logprob.tolist())
print('composed loss / direct loss:', wrong_loss, loss)
print('gradient:', grad.tolist())
```

**Submit:** derive `log_softmax(Z)_j = (Z_j-m) - log(sum(exp(Z-m)))`, with
`m=max(Z)`, and explain why adding a constant to all logits preserves the result.
Then clip the rounded probability to `1e-12`: why does its loss become about 27.63
instead of 2000? Clipping changes the numerical objective; it does not recover the
lost log-probability. This one-row X makes the weight gradient equal the logit
gradient `P-one_hot(y)`; for general X, retain `X.T` and the batch denominator.

Reading: Goodfellow, Bengio and Courville, [Deep Learning, §4.1](https://www.deeplearningbook.org/contents/numerical.html)
(checked 2026-12-15), softmax overflow/underflow and direct log-softmax. This is an
original finite-logit float64 diagnostic, not a claim that every dtype/input is
safe or a new training result. No clipping or implementation change is needed here.

## Tasks

1. Derive `mse_grad` and `softmax_cross_entropy_grad` on paper, then confirm them with `numerical_grad`.
2. Find the largest learning rate for which `gradient_descent` on the regression data still converges.
   Compare it with 2 / λ<sub>max</sub> of (2/n) XᵀX (the test `test_too_large_learning_rate_diverges` uses 2.2 / λ<sub>max</sub>).
3. Run `sgd_linear` with batch sizes 1, 10 and 200 at the same learning rate. Plot the loss per epoch.
   Which is fastest per epoch, and which per gradient evaluation?
4. Remove the `Z - Z.max(...)` line from `softmax` and call it on logits of size 1000. What happens?
5. Extend `degree_sweep` to degrees 0 to 14 and plot training and validation MSE. Then sweep the ridge
   λ at degree 12 from 10<sup>−8</sup> to 1 and find the best value on the validation set.
6. Train logistic regression on two well-separated blobs for 10, 100 and 10,000 steps and print ‖w‖.
   Explain the growth (deck 02, slide 8), then add an L2 penalty and repeat.

## Checks

The closed form recovers the generating weights; gradient descent and SGD reach the closed form; a learning
rate above 2 / λ<sub>max</sub> diverges; every analytic gradient matches finite differences; the sigmoid and
softmax are stable for huge inputs; two-class softmax equals the sigmoid; zero weights cost exactly log k;
softmax regression separates three blobs; training error falls with degree while validation error is U-shaped;
and ridge fixes the degree-12 fit.
