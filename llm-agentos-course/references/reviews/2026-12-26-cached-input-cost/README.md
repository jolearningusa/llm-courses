# Lab 0 cached-input cost worksheet — 2026-12-26

The worksheet partitions cached input from total input, derives a three-rate cost
estimate and a double-counting counterexample, then checks an actual offline demo
CSV row. Source, tests, student TODOs, slides and protocol pins are unchanged.

[Before](before.png) and [after](after.png) render the actual Lab 0 handout using
the same renderer and 1152 × 1600 viewport, full page.

## Observed Python 3.12 execution

```text
uncached / cached / output tokens: 512 1536 128
estimate / double-counted estimate: 0.002304 0.005376
offline demo cost rows checked: 1
```

The complete block passed, including the fabricated response's adapter mapping,
exact Fraction arithmetic and the baseline demo's rounded CSV cost. The demo
emitted its expected notice that `JsonlTracer.event` is an unfinished Lab 0 TODO,
so no traces were written. This did not prevent checking its metrics row and does
not qualify the student tracer. All 36 existing `grade.py kit` tests passed.

Primary reading: [OpenAI prompt caching, usage and cost guidance](https://developers.openai.com/api/docs/guides/prompt-caching),
rolling documentation checked 2026-12-26. Rates are hypothetical; the kit's
three-rate representation does not cover all provider billing categories such
as distinct cache-write charges. No paid endpoint was used, provider hit measured,
current price quoted, invoice reconstructed or new API behavior qualified.
Deferred audit evidence boundaries remain intact.
