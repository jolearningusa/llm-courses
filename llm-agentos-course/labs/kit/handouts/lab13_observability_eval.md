# Lab 13: Observability and evaluation

**Lecture:** [Observability and evaluation](../../../slides/06_observability_evaluation_deck.html), Module 6 ·
**Week:** 13 · **Autograder:** `make grade LAB=13` · **Budget:** Part A and the offline runs are free. Part B needs
2 configurations × 10 tasks × 4 trials with your model, plus the judge on every answer and on the 30 calibration
cases: about 80 short runs and 110 judge calls. Part C needs Docker for a trace backend, and a GPU for the vLLM
metrics.

Since Lab 0 every run has written a flat JSONL log, and every lab has printed its own metrics table. This lab turns
that into the setup the deck describes. Runs become OpenTelemetry span trees that any backend can show. Graders
score each run several ways, and the scores are attached to the run's trace. An LLM judge is calibrated against
human labels before you trust it. One dashboard compares two harness configurations.

## Part A: spans and graders (graded)

**Spans.** [`nanoos/otel.py`](../nanoos/otel.py) adds `OtelTracer`, a drop-in replacement for Lab 0's tracer: it
takes the same `event(kind, **fields)` calls from every loop in the kit and builds one span tree per run. Names and
attributes follow the OpenTelemetry semantic conventions for generative AI (status: Development):

```
invoke_agent nanoos                  gen_ai.operation.name, gen_ai.agent.name, gen_ai.conversation.id
├── turn 0                           one loop iteration
│   ├── chat gpt-4o-mini             CLIENT span: gen_ai.usage.*, gen_ai.response.finish_reasons
│   ├── retrieval memory             gen_ai.data_source.id, gen_ai.retrieval.query.text
│   └── execute_tool read_file       gen_ai.tool.name, gen_ai.tool.call.arguments / .result, status
└── turn 1 ...                       retries, nudges and steering become span events on their turn
```

Implement two TODOs:

1. **`Redactor.redact`.** Content (tool arguments and results, model text, retrieval queries) is captured
   *redacted* by default, so a secret a tool read never reaches the trace backend.
   - Replace known secret values first: values of environment variables named like `*_KEY` or `*_TOKEN`, longest
     first.
   - Then replace pattern matches: API keys, cloud keys, bearer tokens, JWTs, emails and private keys.
   - Truncate to `max_chars`.
   - `capture_content="off"` drops content and `"full"` keeps it, like the content switches of OpenClaw's
     `diagnostics-otel` and hermes-otel.
2. **`OtelTracer.event`.** Build the tree from the events.
   - Loops report a model or tool call *after* it finished, with its `latency_s`, so a span starts at the event
     time minus the latency.
   - A turn ends when the next step starts.
   - A parent always contains its children.
   - Export once, on `close()`, as OTLP JSON.

The OTLP encoding, a file exporter, an HTTP exporter (fail-open, since telemetry must never break the agent),
`span_tree()` for a text view and `score()` for attaching grades are provided. The provided baseline loop now also
reports each tool's output (`output` on `tool_call`, cut to 2,000 characters), so results show up in spans; add
the same field to your Lab 1 loop if you want them there too.

**Graders.** [`nanoos/graders.py`](../nanoos/graders.py) holds the deck's grader types. Implement:

| TODO | What it does |
|------|--------------|
| `normalize`, `exact_match` | The final answer equals a reference after normalization (case, thousands separators, punctuation) |
| `trajectory` | The tool-call sequence against an expected one: `exact`, `in_order` or `any_order`, as ADK's `tool_trajectory_avg_score` |
| `convergence` | The mean of shortest path / path length over a task's runs, as in DeepLearning.AI's *Evaluating AI Agents* |
| `parse_verdict`, `LLMJudge.grade` | A model grades an answer against a reference with a yes/no rubric, with majority voting over samples |
| `agreement` | A judge against human labels: accuracy, Cohen's kappa, true positive and true negative rates |

The outcome grader (the task's own checker) and the judge prompt are provided.

`make grade LAB=13` runs 15 tests:

- the span tree of a scripted run (names, parents, attributes, token sums, timing);
- a fake secret read by a tool that must not reach the exported OTLP file;
- the graders on known cases;
- the offline judge's agreement with the labeled set, which the test prints.

## Part B: calibrate a judge, then compare two configurations (report)

**Calibrate first.** [`tasks/judge_cases.json`](../tasks/judge_cases.json) holds 30 answers to the basic tier's
questions, each labeled pass or fail by the course staff with a one-line reason. Some are correct answers in other
words. Others mention the right value while hedging, contradicting it, or giving another answer.

```bash
python obs_eval.py --calibrate                              # the offline substring judge
python obs_eval.py --calibrate --judge api                  # your model as the judge
python obs_eval.py --calibrate --judge api --samples 3      # majority of three
```

The offline judge passes an answer when the reference appears in it. It agrees with the labels 60% of the time
(Cohen's kappa 0.18), and `calibration.json` lists the cases it gets wrong. Report the same numbers for your model
as the judge, with 1 and 3 samples. Then change the rubric, or use a model from another family, and report what
moved kappa. Label 10 more cases of your own from Part B's runs, and check the judge on them too.

### Worked calibration check: 90% agreement can miss every bad answer

Before using an aggregate agreement number, draw a confusion matrix. In this lab,
**positive means the human label is pass**. A false positive is a human-failed answer
that the judge passes; a false negative is a human-passed answer the judge fails.

Consider an original **synthetic** set of 20 answers: 18 human passes and two human
fails. An always-pass judge produces this table:

| Human label | Judge pass | Judge fail |
| --- | --- | --- |
| pass | TP = 18 | FN = 0 |
| fail | FP = 2 | TN = 0 |

Its accuracy is 18/20 = 90%, but its true-negative rate is 0/2 = 0%: it catches
neither bad answer. Its true-positive rate is 18/18 = 100%. The pass/fail base rates
matter when interpreting the accuracy.

For Cohen's kappa, observed agreement `p_o = 0.9`; expected agreement from the two
annotators' marginal label frequencies is `p_e = (18/20)*1 + (2/20)*0 = 0.9`.
Thus `(p_o - p_e)/(1 - p_e) = 0`. This is a calculation for the toy labels, not
an evaluation of an LLM. Run the exact arithmetic with the standard library:

```python
from fractions import Fraction as F

n = 20
for label, tp, fp, tn, fn in [
    ("always-pass", 18, 2, 0, 0),
    ("one failure caught", 18, 1, 1, 0),
]:
    assert tp + fp + tn + fn == n
    observed = F(tp + tn, n)
    expected = F(tp + fn, n) * F(tp + fp, n) + F(tn + fp, n) * F(tn + fn, n)
    kappa = (observed - expected) / (1 - expected)
    tpr, tnr = F(tp, tp + fn), F(tn, tn + fp)
    print(label, "accuracy", observed, "kappa", kappa, "TPR", tpr, "TNR", tnr)
    if label == "always-pass":
        assert (observed, kappa, tpr, tnr) == (F(9, 10), 0, 1, 0)
    else:
        assert (observed, kappa, tpr, tnr) == (F(19, 20), F(9, 14), 1, F(1, 2))
```

**Submit:** explain why catching one of the two bad answers gives TNR = 1/2, even
though accuracy rises by only five percentage points. Report TP/FP/TN/FN and class
counts alongside accuracy, kappa and each conditional rate. A calibration set with
no human fails cannot establish that the judge rejects bad answers. Inspect individual
disagreements and keep calibration examples separate from any later evaluation used
to assess a rubric you tuned on them.

This standalone arithmetic does not call the scaffold's `graders.agreement` TODO or
replace the 30 staff-labeled cases. Implement the requested TODOs before expecting
`make grade LAB=13` and `obs_eval.py --calibrate` to work. The lab docstring defines
its own `p_e == 1` fallback; that degenerate single-class case is not evidence of a
useful calibrated judge. No model calls or memory-quality benchmark are needed here.

Primary reading: [scikit-learn 1.9.1, Cohen's kappa definition](https://scikit-learn.org/stable/modules/generated/sklearn.metrics.cohen_kappa_score.html)
(checked 2026-12-07), for the marginal-frequency formula and undefined-score boundary.
The fixture uses exact fractions, not scikit-learn; reading that version does not install
or qualify a dependency.

### Worked reliability check: at least one versus all trials

Before comparing pass@1 with pass^4, distinguish their events. For one task with n
observed trials and c successes, the kit helpers estimate `pass@k = 1-C(n-c,k)/C(n,k)`
and `pass^k = C(c,k)/C(n,k)`, for `1 <= k <= n`; use zero for combinations with too
few successes/failures. The common denominator counts k-element subsets of trials
**within the same task**.

Use original synthetic outcomes A = `[pass, pass, pass, fail]` and
B = `[pass, fail, fail, fail]`. At k=2, each task has six possible pairs:

| Task | pass@1 | Pairs with any pass / 6 | Pairs with all pass / 6 |
| --- | --- | --- | --- |
| A | 3/4 | 6/6 = 1 | 3/6 = 1/2 |
| B | 1/4 | 3/6 = 1/2 | 0/6 = 0 |
| Mean across tasks | 1/2 | 3/4 | 1/4 |

Run from `labs/kit/`; standard library only, no model/judge calls:

```python
from fractions import Fraction as F
from itertools import combinations
from math import isclose
from run_suite import pass_at_k, pass_hat_k

runs = {'A': [1, 1, 1, 0], 'B': [1, 0, 0, 0]}
k = 2
rows = []
for task, outcomes in runs.items():
    subsets = list(combinations(outcomes, k))
    any_pass = F(sum(any(s) for s in subsets), len(subsets))
    all_pass = F(sum(all(s) for s in subsets), len(subsets))
    n, c = len(outcomes), sum(outcomes)
    assert isclose(pass_at_k(n, c, k), float(any_pass))
    assert isclose(pass_hat_k(n, c, k), float(all_pass))
    rows.append((F(c, n), any_pass, all_pass))
    print(task, 'pass@1 / pass@2 / pass^2:', F(c, n), any_pass, all_pass)
assert rows == [(F(3, 4), F(1), F(1, 2)), (F(1, 4), F(1, 2), F(0))]
macro = tuple(sum(row[i] for row in rows) / len(rows) for i in range(3))
assert macro == (F(1, 2), F(3, 4), F(1, 4))

# Pooling mixes different tasks within one hypothetical pair.
pooled = [outcome for outcomes in runs.values() for outcome in outcomes]
subsets = list(combinations(pooled, k))
pooled_any = F(sum(any(s) for s in subsets), len(subsets))
pooled_all = F(sum(all(s) for s in subsets), len(subsets))
assert (pooled_any, pooled_all) == (F(11, 14), F(3, 14))
assert (pooled_any, pooled_all) != macro[1:]
assert F(3, 4)**2 != rows[0][2]  # Plug-in square is a different finite-sample estimate.
print('task-mean metrics:', macro)
print('pooled any / all (different question):', pooled_any, pooled_all)
```

Pooling all eight trials would yield pass@2 = 11/14 and pass^2 = 3/14: pairs can
then contain one A run and one B run. This changes the question. Compute each task's
metric first, then average across the declared task set, as the kit does. For A,
`(3/4)**2 = 9/16` also differs from the all-pairs estimate 1/2; squaring an observed
rate is a plug-in estimate, not this combinatorial finite-sample estimator.

**Submit:** enumerate the six A pairs and recompute k=4 for both tasks. The worksheet
calls the provided helpers with n=4, k=2; `run_suite.py`'s CLI summary instead uses k
equal to `--trials`. Do not infer a new CLI option from this helper example. Report n,
k, task set, success oracle and failed trials. Probability interpretation across future
runs assumes an appropriate repeated-trial sampling contract; these fixed booleans
establish arithmetic only, not independence, uncertainty or deployed reliability.

Primary reading: [τ-bench v1, §3, Pass^k metric](https://arxiv.org/html/2406.12045v1#S3)
(2024-06-17, checked 2026-12-20) defines the at-least-one/all-success distinction and
per-task combinatorial estimators. This example does not run or reproduce τ-bench.

**Compare two configurations.** [`obs_eval.py`](../obs_eval.py) runs each configuration on a tier, traces every
run, grades it four ways (outcome, exact match and trajectory against the task's scripted solution, and the judge)
and writes `dashboard.html`:

```bash
python obs_eval.py                                          # offline: baseline loop vs. your Lab 1 loop, 15% failing calls
python obs_eval.py --model api --judge api --trials 4 \
    --config base=loop=baseline --config mine=loop=nanoos --out runs/lab13-loops
python obs_eval.py --model api --judge api --trials 4 --tier long \
    --config threshold=loop=nanoos,context=threshold --config clearing=loop=nanoos,context=clearing
```

The first configuration is the provided baseline loop, a harness you did not write. Grade it the same way as your
own, as Stanford CS329Z's evaluation homework does. Report, per configuration:

- pass@1 and pass^4, with the judge's pass rate next to the outcome check, and where the two disagree;
- exact match and trajectory rates: which tasks fail them while the outcome passes, and what that says about
  brittle graders;
- tokens per task, P50 and P95 latency from the spans, tool error rate and steps per task;
- one failed run's span tree (the dashboard shows one), with the span where it went wrong;
- which configuration you would ship, and why.

## Part C: a real backend and the engine (report)

Send the spans to a trace backend:

```bash
docker run --rm -p 16686:16686 -p 4318:4318 jaegertracing/jaeger:latest   # UI at http://localhost:16686
python obs_eval.py --model api --otlp http://localhost:4318 --out runs/lab13-jaeger
```

The exporter sends OTLP over HTTP with a JSON body. Jaeger and the OpenTelemetry Collector accept that; if your
backend only takes protobuf (check Phoenix's and Langfuse's docs), put a Collector in front of it.

Then do the deck's lab idea:

1. Serve your model with vLLM (Lab 2 or Lab 5) and point Prometheus and Grafana at its `/metrics`.
2. Run the comparison with `--vllm-metrics http://localhost:8000/metrics`; the dashboard then shows each
   configuration's prefix-cache hit rate.
3. Build one Grafana dashboard with these panels:
   - TTFT and end-to-end latency;
   - queue time;
   - KV-cache use;
   - prefix-cache hit rate.

   Annotate it with the time each configuration ran.

Finally, turn on tracing in one production harness and look at the same task there:

- OpenClaw's `diagnostics-otel` with `captureContent: false`;
- or Hermes with hermes-otel set to `content_capture: preview`.

Report:

- which span names and attributes it emits, against the GenAI conventions and yours;
- what content reaches the backend at its default setting.

Hand in one page from [`report_template.md`](../report_template.md), with the Grafana screenshot.

## Grading

| Part | Weight |
|------|-------:|
| Autograder (`make grade LAB=13`) | 50% |
| Report: judge calibration and the two-configuration comparison | 30% |
| Report: the backend, the engine dashboard and the production harness | 10% |
| Code quality of `otel.py` and `graders.py` | 10% |

## Stretch

- **The real SDK.** Write an exporter that hands the spans to `opentelemetry-sdk`, so any of its exporters
  (OTLP/protobuf, console) works, and check that Phoenix shows the same tree.
- **Pairwise judging.** Have the judge compare two configurations' answers to the same task. Swap the order and
  measure position bias.
- **Sampling.** Keep every failed run and 20% of the others, as the deck's privacy and cost slide suggests. Report
  how much smaller the trace volume gets and whether the dashboard's numbers change.
- **Inspect.** Run the basic tier as an Inspect task with a scorer that calls your graders.

## Memory comparison extension

Observability slide 19 now illustrates the [Lab 4 matched-memory protocol](lab04_long_term_memory.md#matched-memory-evaluation). Keep the trace/dashboard exercise above as the general harness comparison. For memory experiments, add question IDs, eligibility, per-type outcomes and write/read accounting to the report; two aggregate percentages from different subsets are insufficient. The slide's 80/100, 16/20 and 18/20 counts are constructed arithmetic, not kit or paper measurements. Real model-quality results require actual model runs; the scripted demo does not establish them.
