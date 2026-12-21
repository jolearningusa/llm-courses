# L13 pass@k/pass^k denominator review — 2026-12-20

Actual affected evaluation handout before/after, same 1152 × 1600 viewport, full-page height, visually inspected. The new six-pair example distinguishes at-least-one from all-success events, per-task averaging from pooling, and the combinatorial estimate from a plug-in power.

Extracted standard-library worksheet executed on Python 3.12 with assertions enabled against the existing provided metric helpers:

```text
A pass@1 / pass@2 / pass^2: 3/4 1 1/2
B pass@1 / pass@2 / pass^2: 1/4 1/2 0
task-mean metrics: (Fraction(1, 2), Fraction(3, 4), Fraction(1, 4))
pooled any / all (different question): 11/14 3/14
```

Exact subset enumeration independently checks the helper outputs. Four observed trials are used with k=2 here; the CLI instead reports k equal to --trials. The lesson states the distinction explicitly.

Existing kit regression suite: `python -m unittest discover -s tests -p test_kit.py`, 36 tests passed. Two unclosed-local-socket ResourceWarnings appeared; exit status was zero. No student TODO, implementation, test or dependency changed; the L13 student autograder is not claimed as passing.

These constructed booleans establish arithmetic, not future-trial independence, uncertainty, deployed reliability or τ-bench reproduction. No model/judge calls or paid services ran. Primary source and access date appear in the lesson and bibliography; deferred audit gates remain unchanged.
