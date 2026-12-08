# Training-state budget review — 2026-12-07

Actual L0 README rendered before/after at matching 1152 × 1600 viewport; full-page height
follows content. The Python block was extracted and executed on Python 3.9.6 using the
unchanged budget helper. Stage 0–3 persistent state: 1120, 281.640625, 141.9140625 and
2.1875 decimal GB. Only stage 3 passed the assumed 50 GB state allowance. The 8-DP
follow-up rejects all stages; stage 3 is 140 GB. All ten existing budget tests passed.

| Before | After |
| --- | --- |
| ![Original training budget](before.png) | ![Worked state budget and capacity limits](after.png) |

These are arithmetic results, not a training run, measured peak memory, or device fit
qualification. Primary reading/version/date are recorded in the lab and bibliography.
