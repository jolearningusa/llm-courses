# Parallel-call identity review — 2026-12-14

Actual Lab 1 handout before/after, matching 1152 × 1600 viewport, full-page height.

| Before | After |
| --- | --- |
| ![Original loop assignment](before.png) | ![Out-of-order completion and stable result mapping](after.png) |

Extracted example actually ran on Python 3.12.16, importing the provided ToolCall
class. Two event-controlled synthetic workers produced:

```text
completed: ['B', 'A']
returned: ['A', 'B']
```

Call-ID/content assertions passed. A separate execution constructed the incorrect
completion-order zip and confirmed its swapped pairing fails the expected mapping.
No file tools, model APIs, external services or side-effecting work were executed.
The watchdog is not a timing benchmark, and cooperative release is not thread cancellation.

Student loop TODOs are unchanged. Full Lab 1 autograder was not run against those
unfinished functions; hooks, failures, retry/interrupt behavior and model performance
are not qualified by this example. No slides or translations were edited. Source
scope/version/access date and the local loop/types contract are recorded in the handout.
