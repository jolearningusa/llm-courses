# Lab L4: convolution, pooling and residual connections

Used with decks 12 to 14. CPU only, NumPy only.

`cnn.py` contains:

| Part | Names | Deck |
|---|---|---|
| Shapes and counts | `conv_out_size`, `conv_params`, `receptive_field` | 12, 13 |
| Layers (forward and backward) | `Conv2d` (im2col), `MaxPool2d`, `GlobalAvgPool`, `ReLU`, `Flatten`, `Linear`, `Sequential`, `Residual` | 12, 14 |
| Data | `shapes` (four 5 × 5 shapes at random positions in noisy 12 × 12 images), `spirals` | 12, 14 |
| Experiments | `small_cnn` against `small_mlp` on moved shapes; `depth_experiment` (plain against residual MLPs of depth 8, 32 and 64) | 12, 14 |

## Run

```bash
python cnn.py                # the numbers quoted in decks 12 to 14 (about 30 s)
python -m unittest           # 10 checks, about 20 s
```

## Worked gradient check: ties in max pooling

`MaxPool2d` splits upstream gradient equally among tied maxima in each window.
For one 2 × 2 window of ones and upstream gradient 1, every input gets 1/4.
This is the lab's chosen backward convention at a nondifferentiable point; the
forward maximum has no unique ordinary gradient there.

Changing just one input to `1+eps` raises the maximum by eps, whereas changing
it to `1-eps` leaves other inputs at 1. Its central coordinate difference is
therefore 1/2, even for small eps. A mismatch with the equal-split backward rule
at this tie is not evidence that the smooth-case implementation is wrong.

| Input window | Lab backward, upstream 1 | Central coordinate differences |
| --- | --- | --- |
| Four equal ones | Four entries of 1/4 | Four entries of 1/2 |
| `[[1,4],[2,3]]` | 1 at the unique maximum, 0 elsewhere | Same when eps stays below the gap |

Run from the lab directory with NumPy and assertions enabled:

```python
import numpy as np
from cnn import MaxPool2d

pool = MaxPool2d(2)
def central_coordinates(x, eps=1e-5):
    result = np.zeros_like(x)
    for index in np.ndindex(x.shape):
        plus, minus = x.copy(), x.copy()
        plus[index] += eps
        minus[index] -= eps
        result[index] = (pool.forward(plus).sum() -
                         pool.forward(minus).sum()) / (2 * eps)
    return result

tied = np.ones((1, 1, 2, 2), dtype=np.float64)
output = pool.forward(tied)
backward = pool.backward(np.ones_like(output))  # Before later forward calls.
central = central_coordinates(tied)
np.testing.assert_allclose(backward, 0.25)
np.testing.assert_allclose(central, 0.5, atol=1e-9)
assert not np.allclose(backward, central)
assert np.isclose(backward.sum(), 1.0)
print('tied backward:', backward.ravel().tolist())
print('tied coordinate differences:', central.round(6).ravel().tolist())

unique = np.array([[[[1., 4.], [2., 3.]]]])
output = pool.forward(unique)
backward_unique = pool.backward(np.ones_like(output))
np.testing.assert_allclose(backward_unique, [[[[0., 1.], [0., 0.]]]])
np.testing.assert_allclose(backward_unique, central_coordinates(unique), atol=1e-9)
print('unique-maximum control matches finite differences: True')
```

For the convex maximum, a subgradient at a tie can assign nonnegative weights
summing to one across the maximizing entries; equal splitting is one choice.
The four separately computed central values above sum to two, so assembling
coordinate differences at this kink does not produce a valid gradient vector.
For example, increasing **all** four inputs together increases the output at
rate one, not two. Test a smooth unique-maximum control before diagnosing a
backward bug, and keep perturbations smaller than the maximum's separation.

**Submit:** repeat with exactly two equal maxima and explain the split. Why can
the two-way tie happen to agree with central coordinate differences even though
the function remains nondifferentiable? Identify how the existing `self.mask`
normalization defines this convention. Framework max operators can choose
different tie rules; compare declared semantics rather than requiring all
operators to return the same tied backward values.

Primary reading checked 2026-12-24: [PyTorch 2.9 torch.amax Notes](https://docs.pytorch.org/docs/2.9/generated/torch.amax.html),
which distinguishes equal-sharing reductions from indexed max behavior. The
worksheet executes only the unchanged NumPy pooling layer; it does not claim
PyTorch MaxPool2d equivalence, a new training result or a framework qualification.

## Tasks

1. Work out by hand the shapes in `im2col` for a batch of 2 RGB 7 × 7 images, k = 3, stride 2, padding 1.
2. Replace max pooling with a stride-2 convolution in `small_cnn`. Compare accuracy and parameters.
3. Remove `GlobalAvgPool` and use `Flatten` plus `Linear` instead. What happens to accuracy on moved shapes, and why?
4. Give the MLP 10 times more hidden units. Does it ever generalize to moved shapes?
5. In `depth_experiment`, remove the 1/√depth scaling of the residual branch. Then try batch norm in the plain
   network (you can import `BatchNorm` from lab L3). How deep can each go?
6. Visualize the 8 filters of the CNN's first layer after training. What do they detect?

## Checks

Output sizes match AlexNet, LeNet-5 and "same" padding; receptive fields of stacked 3 × 3 layers are 5 and 7;
three 3 × 3 layers have fewer weights than one 7 × 7; the im2col convolution equals a direct loop for several
strides and paddings; convolution gradients match finite differences; max pooling routes the gradient to the
maximum; convolution is translation equivariant; the whole CNN's first-layer gradient matches finite differences;
a CNN generalizes to moved shapes while an MLP of the same size does not; and at 64 layers a residual network
trains while a plain one does not.
