# L0 KV-budget review — 2026-12-05

The actual lab README rendered before/after at a matching 1152 × 1600 viewport,
full-page height following content. The new worksheet distinguishes per-token,
per-sequence and batch dense-cache storage from total runtime memory.

| Before | After |
| --- | --- |
| ![Original config lab](before.png) | ![Worked cache budget and assumptions](after.png) |

Execution on Python 3.9.6: the extracted README Python example printed
`llama-2-7b 524288 2.0 8.0` and `llama-3-8b 131072 0.5 2.0`.
The unchanged CLI with `--context 4096` reports 512/128 KiB per token and 2.00/0.50 GiB
per sequence. Both follow-up answers were independently calculated with the helper:
4.0 GiB at batch four / length 8192 / two-byte values, then 8.0 GiB with four-byte values.
All four existing config-math tests passed. No weights, GPU engine or serving-memory
measurement was used; these figures are arithmetic under the stated assumptions.

Primary readings and their checked versions are recorded in the course bibliography.
No slides, translations, dependency pins or qualification claims changed.
