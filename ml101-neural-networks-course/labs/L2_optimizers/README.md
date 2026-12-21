# Lab L2: optimizers and learning-rate schedules

Used with decks 08 and 09. CPU only, NumPy only.

`optimizers.py` implements each optimizer as a class with `step(params, grads, lr)`:

| Part | Names | Deck |
|---|---|---|
| Optimizers | `SGD`, `Momentum` (heavy ball, or `nesterov=True`), `AdaGrad`, `RMSProp`, `Adam` (with `bias_correction` and `weight_decay`, `decoupled=True` for AdamW) | 08 |
| Schedules | `constant`, `step_decay`, `cosine`, `warmup_cosine`, `inverse_sqrt` | 09 |
| Test problems | `quadratic` (curvatures 1 and κ on rotated axes), `rosenbrock`, `noisy_regression` | 08, 09 |
| Experiments | `best_lr` and `best_final` (search a log grid), `sgd_regression` (SGD under a schedule), `decay_only` (AdamW against L2 inside Adam) | 08, 09 |

## Run

```bash
python optimizers.py         # the numbers quoted in decks 08 and 09 (a few seconds)
python -m unittest           # 12 checks
```

## Worked clipping: one norm across all parameter tensors

For task 5, treat all parameter gradients as one conceptual vector. With gradients
`[3, 4]` and `[[0, 12]]`, their L2 norms are 5 and 12, but the **global** norm is
`sqrt(5**2 + 12**2) = 13`. A limit of 5 multiplies every gradient by the same factor
5/13. This preserves the combined direction while limiting the total magnitude.

| Policy | First tensor norm | Second tensor norm | Combined norm |
| --- | --- | --- | --- |
| No clipping | 5 | 12 | 13 |
| Global norm limit 5 | 25/13 | 60/13 | 5 |
| Independently clip each tensor to 5 | 5 | 5 | sqrt(50), about 7.071 |

Run from this lab directory with NumPy and assertions enabled:

```python
import numpy as np
from optimizers import SGD


def norm(grads):
    return float(np.sqrt(sum(float(np.sum(g * g)) for g in grads)))


def clip(grads, limit):
    total = norm(grads)
    if not np.isfinite(total) or not np.isfinite(limit) or limit <= 0:
        raise ValueError('finite gradients and positive finite limit required')
    factor = 1. if total == 0 else min(1., limit / total)
    return [g * factor for g in grads], total


grads = [np.array([3., 4.]), np.array([[0., 12.]])]
clipped, before = clip(grads, 5.)
assert before == 13.
assert np.isclose(norm(clipped), 5.)
for original, result in zip(grads, clipped):
    np.testing.assert_allclose(result, original * (5. / 13.))
assert norm(grads) == 13.  # This worksheet returns copies.
per_tensor = [clip([g], 5.)[0][0] for g in grads]
assert np.isclose(norm(per_tensor), np.sqrt(50.)) and norm(per_tensor) > 5.
zeros, zero_norm = clip([np.zeros((2, 2))], 5.)
assert zero_norm == 0 and not np.any(zeros[0])

params = [np.zeros_like(g) for g in grads]
SGD().step(params, clipped, lr=0.1)
assert np.isclose(norm(params), 0.5)  # From zero, displacement = lr * clipped norm.
print('raw / global / per-tensor norms:', before, round(norm(clipped), 6),
      round(norm(per_tensor), 6))
print('SGD displacement norm:', round(norm(params), 6))
```

**Submit:** explain why clipping the two tensors separately changes their relative
contributions and still violates a global limit of 5. Contrast norm clipping with
clamping every scalar gradient to an interval. The zero-gradient control avoids division
by zero; nonfinite gradients require an explicit decision, not silent acceptance.
This finite toy calculation is not an overflow-resistant or distributed implementation.

For the lab's plain SGD without momentum or decay, the update norm is learning rate
times clipped gradient norm. An adaptive optimizer's transformed update, momentum or
weight decay need not obey that same bound. Clipping also does not prove convergence
or replace a reasonable learning rate; retain task 5's actual diverging-run comparison.

Primary comparison: [PyTorch 2.9 clip_grad_norm_ documentation](https://docs.pytorch.org/docs/2.9/generated/torch.nn.utils.clip_grad_norm_.html),
checked 2026-12-21, defines a total norm over all supplied parameter gradients.
This original NumPy fixture uses the exact mathematical factor and returns copies;
it does not reproduce PyTorch's in-place numerical details or qualify a torch version.

## Tasks

1. On `quadratic(100)`, sweep the momentum β from 0 to 0.99 at each one's best learning rate. Plot steps to
   10<sup>−8</sup> against β and mark ((√κ − 1)/(√κ + 1))². Repeat for κ = 1000.
2. Set `angle=0` in `quadratic` so the valley is aligned with the axes, and race Adam against momentum again.
   Why does the alignment change the result so much for Adam and not for momentum?
3. Run RMSProp on the quadratic with a constant learning rate and with `cosine`. Why does it never reach
   10<sup>−8</sup> with the constant rate?
4. In `sgd_regression`, double the batch size several times and apply the linear scaling rule to the learning
   rate. Where does it stop working?
5. Implement gradient clipping by global norm and show what it does to a run that diverges without it.
6. Change `decay_only` to compare AdamW and L2-in-Adam when the loss gradient is not zero (for example on
   `noisy_regression`), and compare the final weight norms.

## Checks

Adam's bias-corrected first step equals the learning rate, and is 3.16 times larger without the correction;
AdamW shrinks all weights by the same factor while L2-in-Adam does not; AdaGrad's steps fall like 1/√t; gradient
descent diverges just above 2/λ<sub>max</sub>; momentum beats gradient descent at least threefold on κ = 100 and
Nesterov is no slower; Adam solves the Rosenbrock valley; every decaying schedule beats a constant learning rate
on noisy least squares; and each schedule has the expected shape.

<a id="fair-optimizer-comparison"></a>
## Fair optimizer comparison — audit FND-2

Companion to optimizer slide 10 and schedule slide 7. Existing `best_lr`/`best_final` already search a grid; this extension makes the experiment contract and search cost explicit. The optimizer implementation and existing reference results are unchanged.

### Freeze the question before the search

Choose whether the question is best validation loss under a fixed **update budget** or under a fixed **time budget**. Equal updates are not equal runtime. Declare the optimizer as the variable of interest, learning rate as a tuning variable, and data/split/initialization/minibatch seed policies as controls. Momentum, beta, epsilon, schedule and decay settings are additional conditional parameters: freeze and disclose them, or allocate a declared budget to tune them. Do not call one shared numeric learning rate a fair test of every optimizer.

For a learned predictor, freeze train/validation/test IDs first. Fit each candidate only on training data. Select one setting **per optimizer** using the predeclared validation aggregation across fixed seeds; do not choose the luckiest individual seed. Lock the choice, any final-refit procedure and evaluation seed list, then evaluate on held-out data. Report every planned test run, including failures. Never use test losses to extend the grid, choose seeds or select checkpoints. If the protocol changes after looking at test results, the old test set has become development evidence and needs to be treated accordingly.

### Count the search as well as the selected fit

Constructed allocation from the slide: six learning rates × three seeds × at most 200 updates = **3,600 allotted tuning updates per optimizer**. Three final refits at at most 200 updates add **600 allotted updates**. These are caps, not measurements. Early stops and failures may consume fewer updates; validation, final evaluation, compilation and setup have additional costs. Record actual executed updates and time alongside the cap. The example does not require this exact grid or number of seeds.

| Field | Declare before running | Record after running |
|---|---|---|
| Scientific variable | Optimizer and supported configurations | Exact implementation/revision |
| Tuning variables | LR ranges, trial counts, any other tuned parameters | Every tried setting, seed and outcome |
| Fixed controls | Split, data, initialization/batch seeds, schedule rule | Deviations, preprocessing and environment |
| Allocation | Updates or time, failure/early-stop policy | Actual updates/time; failed/nonfinite trials |
| Selection | Validation metric and across-seed aggregation; tie rule | Chosen configuration and validation evidence |
| Held-out evaluation | Locked refit and evaluation protocol | All planned outcomes, uncertainty and failures |

### Reproduce a small optimization-only ledger

From this lab directory, run the snippet below. It uses the **existing** optimizer classes on the deterministic quadratic. Each optimizer gets the same three-candidate, 200-update cap and fresh state. This is an optimization toy with a known objective, **not** a train/validation/test generalization experiment. Repeating it under unused random-seed labels would not supply independent evidence. Finite loss can still be enormous; neither finite status nor the best grid point establishes a universal optimizer ranking.

```sh
python - <<'PY'
import numpy as np
from optimizers import SGD, Adam, quadratic, run
f, grad, start = quadratic(100)
for name, factory in [('SGD', SGD), ('Adam', Adam)]:
    for lr in (0.001, 0.01, 0.1):
        try:
            with np.errstate(over='raise', invalid='raise', divide='raise'):
                final, _ = run(factory(), f, grad, start, lr, 200)
                loss = f(final)
            status = 'finite' if np.isfinite(loss) else 'nonfinite'
            print(name, lr, status, loss)
        except FloatingPointError:
            print(name, lr, 'nonfinite: retain trial in ledger')
PY
```

The expected invariant is **six printed trial records**, not a hard-coded winner. Each method has 600 allotted updates; a failed run may terminate early, and this snippet does not instrument actual update counts or elapsed time. Save the output and environment. The selected objective must be evaluated at the returned final weights (`run` history contains pre-update values). For the graded optimizer behavior, keep running `python -m unittest` as before.

### Deliver and interpret

Submit the frozen protocol, all-trial ledger, per-optimizer validation-selected configuration, seed-level outcomes, held-out report, actual cost and one adverse case. At the 2026-11-07 protocol stage, the learned-data part was a student experiment protocol without a supplied held-out result. The dated reference study below now adds one bounded executed learning example. The small snippet only executes the deterministic optimization ledger.

Prediction: A used 6 candidate settings and B used 60, but their selected final fits each used 200 updates. Is the entire search budget matched? **No.** Equal trial count alone is also insufficient if one setting trains much longer. Explain both the budget boundary and the limits of the explored ranges.

Retain the previous optimizer checkpoints: momentum's constant-gradient limit; Adam's first step with and without bias correction; its coordinate scaling; and AdamW versus L2-in-Adam. For learning-rate practice, continue to sweep on a log grid, retune after changing batch/model/normalization, and inspect instability rather than assuming the optimum always lies at one universal distance from it.

Primary reading: [Google Deep Learning Tuning Playbook](https://github.com/google-research/tuning_playbook), experimental design and scientific/nuisance/fixed hyperparameters. The study diagram, allocation and ledger protocol are course-owned teaching material informed by that methodology.

<a id="heldout-study"></a>
## Executed validation-selected learning study — 2026-11-12 UTC

[Protocol, results, environment and limits](../../references/heldout_optimizer_study_2026_11.md) extend the protocol with a fixed synthetic linear-predictor task. Existing optimizer classes and L0 losses/gradients are unchanged. Run the stages with **new output paths**; checked-in artifacts are preserved:

```sh
python heldout_study.py search --output /tmp/my-optimizer-search.json
python heldout_study.py evaluate --search /tmp/my-optimizer-search.json --output /tmp/my-optimizer-test.json
python -m unittest -v
```

Use NumPy (recorded run: Python 3.12.14 / NumPy 2.3.5). Eighteen fits, 5,400 total updates, validation mean selection, then six held-out scores with no refit. Both selected methods have similar held-out MSE and paired direction changes by seed. No general ranking is inferred. Replaying now-known test results is reproducibility checking, not a new blind test; future tuning needs a new evaluation cohort. The two-stage files are workflow guards, not hostile-user isolation.
