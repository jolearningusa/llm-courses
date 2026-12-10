# Roofline crossover review — 2026-12-09

Actual L0 handout before/after, matching 1152 × 1600 viewport, full-page content height.
The extracted standard-library example ran on Python 3.9.6. Intensities rounded to three
places: 1.000, 7.969, 31.508, 120.471, 1365.333; limiting terms memory/memory/memory/compute/compute.
Boundary assertions passed at 105/106, 51/52 and 221/222 rows. The first compute-limited
sweep entries were 128, 128 and 4096 for the three stated rate assumptions. All four
existing budget tests passed. These are calculator outputs, not hardware measurements.

| Before | After |
| --- | --- |
| ![Original sweep task](before.png) | ![Worked exact and sampled crossover](after.png) |

Source/reading date and traffic assumptions are in the handout and bibliography.
