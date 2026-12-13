# Program timing worksheet review — 2026-12-11

Rendered Lab 2 handout before and after, matching 1152 × 1600 viewport with full-page
height. The new section works through program JCT, call service and overlap using
the provided model's one-slot/no-re-prefill assumptions.

| Before | After |
| --- | --- |
| ![Original lab handout](before.png) | ![Worked timing worksheet](after.png) |

The extracted Python block actually ran on Python 3.9.6, importing the existing
`nanoos.sched_sim.Program` data class. All interval, JCT and Fraction assertions passed:

```text
JCT: {'B': 20, 'A': 110} mean: 65
mean call service: 40/3 busy fraction: 4/11
```

A separate arithmetic execution checked the follow-up with the tool changed to 200 ms:
A's second GPU interval 210–220; JCTs [220, 20]; mean 120; mean call service 40/3.
Student policy/simulator TODOs remain untouched. The full Lab 2 autograder and GPU/vLLM
replay were not run; no full-lab pass, policy ranking or physical utilization is claimed.
Source/version/access date are in the handout and bibliography. No slides were edited.
