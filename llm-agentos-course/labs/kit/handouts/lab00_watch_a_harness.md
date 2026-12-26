# Lab 0: watch a harness work

**Lecture:** [master deck](../../../slides/00_master_agentos_deck.html), Module 1 · **Week:** 1 ·
**Autograder:** `make grade LAB=0` · **Budget:** API only; about 150 short model calls

Before you build any part of an AgentOS, watch two production harnesses do real work and find the nine
components of the master deck's reference architecture (slide 5) in what they log. At the same time, set up
the lab kit and write the trace logger that every later lab uses to report its numbers.

This lab follows the first assignment of Harvard CS2680, which asks students to watch and analyze Claude Code
before writing their own loop (see [`LAB_PLAN.md`](../../LAB_PLAN.md), section 2).

## Part A: set up the kit (15 minutes)

You need Python 3.10 or newer. The kit has no dependencies.

```bash
cd llm-agentos-course/labs/kit
make test-kit      # the kit's own tests: all should pass
make demo          # runs the 10 basic tasks with scripted solutions, offline
make grade LAB=0   # your Lab 0 tests: they fail until you finish Part B
```

Then point the kit at a model with tool calling. Any OpenAI-compatible endpoint works: a hosted API or a
local vLLM server (Lab 5 sets one up).

```bash
export NANOOS_BASE_URL=...   NANOOS_API_KEY=...   NANOOS_MODEL=...
python run_suite.py --model api --tasks b01 --out runs/smoke
```

## Part B: build the trace logger (graded)

Open `nanoos/trace.py` and finish the three TODOs:

1. `JsonlTracer.event`: write one JSON record per event with `seq`, `ts`, `run_id`, `kind` and the event's
   fields, and flush after every line.
2. `summarize_trace`: totals for one run (model calls, tool calls and errors, token sums, tools used, wall time).
3. `token_breakdown`: how many tokens of one prompt go to the system prompt, the tool schemas, tool results and
   the rest of the history.

`make grade LAB=0` runs 10 tests against the scripted model. The docstrings are the specification.

## Part C: measure (report)

1. **Your baseline.** Run the basic tier three times with the provided baseline loop:

   ```bash
   python run_suite.py --model api --trials 3 --out runs/lab0-baseline
   ```

   Record success, pass^3, steps per task and tokens per task from `runs/lab0-baseline/summary.json`. For the
   run that used the most tokens, call `token_breakdown` on its final messages
   (`runs/lab0-baseline/messages/<run>.json`, with `WorkspaceTools(...).schemas()` as the tools) and report
   where the tokens went.

2. **Two production harnesses.** Pick five basic tasks. Run each in Hermes Agent and in one of Codex CLI,
   OpenClaw or Claude Code, with the same model where the harness allows it:

   ```bash
   python export_task.py b07_two_hop /tmp/lab0/b07      # writes the files and prints the prompt
   # start the harness in /tmp/lab0/b07, paste the prompt, let it finish, then:
   python export_task.py b07_two_hop /tmp/lab0/b07 --check "<the harness's final answer>"
   ```

   Turn on each harness's own logging first. The observability deck
   ([slides](../../../slides/06_observability_evaluation_deck.html), the Hermes and OpenClaw slides) shows where each
   one writes traces; Codex CLI and Claude Code keep session transcripts as JSONL files in their home directories.

3. **Label one trace.** For one task in one harness, go through its log and label every event with the
   component that produced it: loop, scheduler, context manager, memory, tools and sandbox, skills, multi-agent,
   access control, or extension layer. Note which components you could not see at all.

4. **Compare.** For the same task: steps, input tokens and wall time in your baseline vs. both harnesses, and
   how many tokens each harness spends before the first user message (system prompt plus tool definitions).

5. **Slide 19.** Answer the master deck's exercise: which hooks along one turn can change the prompt prefix,
   and so the KV-cache hit rate? Use what you saw in the logs.

Hand in one page from [`report_template.md`](../report_template.md) plus the labeled trace (a table or an
annotated excerpt).

### Worked cost ledger: cached input is part of total input

The kit's `Usage.cached_input_tokens` is a subset of `input_tokens`, not an
additional input count. `run_suite.py` estimates cost as
`((input-cached)*price_in + cached*price_cached + output*price_out) / 1e6`.
The three CLI prices are USD **per million tokens** and default to zero. A zero
cost column with default rates is not evidence that a live run was free.

Use a constructed record with 2,048 input tokens, 1,536 of them cached, and 128
output tokens. At hypothetical rates 2 / 0.5 / 4 USD per million:

| Disjoint token category | Count | Hypothetical rate | Estimated USD |
| --- | --- | --- | --- |
| Uncached input | 512 | 2 | 0.001024 |
| Cached input | 1,536 | 0.5 | 0.000768 |
| Output | 128 | 4 | 0.000512 |
| Total estimate | | | 0.002304 |

Charging all 2,048 input tokens at the uncached rate **and** adding the cached
charge gives 0.005376, counting those cached tokens twice. Cache reuse changes
the cost category; it does not remove those tokens from total input usage.

Run from `labs/kit/` with Python 3.10+ and assertions enabled. The first part
passes a fabricated Chat Completions-shaped response through the supplied adapter;
the second runs one scripted baseline task in a temporary directory:

```python
import contextlib
import csv
import io
from fractions import Fraction as F
from pathlib import Path
from tempfile import TemporaryDirectory
from models.openai_compat import parse_response
from run_suite import main

# Constructed usage, not a response from a live service.
u = parse_response({'choices': [{'message': {'content': 'fixture'}}],
                    'usage': {'prompt_tokens': 2048, 'completion_tokens': 128,
                              'prompt_tokens_details': {'cached_tokens': 1536}}}).usage
assert (u.input_tokens, u.cached_input_tokens, u.output_tokens) == (2048, 1536, 128)
assert 0 <= u.cached_input_tokens <= u.input_tokens
price_in, price_cached, price_out = F(2), F(1, 2), F(4)  # Hypothetical USD / million.
uncached = u.input_tokens - u.cached_input_tokens
estimate = (uncached * price_in + u.cached_input_tokens * price_cached
            + u.output_tokens * price_out) / 1_000_000
wrong = (u.input_tokens * price_in + u.cached_input_tokens * price_cached
         + u.output_tokens * price_out) / 1_000_000
assert estimate == F(2304, 1_000_000) and wrong == F(5376, 1_000_000)
print('uncached / cached / output tokens:', uncached, u.cached_input_tokens, u.output_tokens)
print('estimate / double-counted estimate:', float(estimate), float(wrong))

# Execute the supplied baseline with a scripted task; no endpoint or student loop.
with TemporaryDirectory() as tmp:
    output = Path(tmp) / 'demo'
    with contextlib.redirect_stdout(io.StringIO()):
        status = main(['--model', 'demo', '--tasks', 'b01', '--out', str(output),
                       '--price-in', '2', '--price-cached', '0.5', '--price-out', '4'])
    assert status == 0
    with (output / 'metrics.csv').open(newline='') as handle:
        rows = list(csv.DictReader(handle))
    assert len(rows) == 1 and rows[0]['success'] == '1'
    row = rows[0]
    i, c, o = (int(row[k]) for k in ('input_tokens', 'cached_input_tokens', 'output_tokens'))
    expected = ((i - c) * 2 + c * 0.5 + o * 4) / 1_000_000
    assert float(row['cost_usd']) == round(expected, 6)
print('offline demo cost rows checked: 1')
```

**Submit:** reconcile the three categories with the total input/output fields,
then repeat with cached count zero and cached count equal to input. Explain why
you need `0 <= cached <= input` before interpreting an imported usage record;
this worksheet's assertion does not add validation to the adapter. Read the
actual model/endpoint's usage contract before mapping its fields into `Usage`.

The kit has a **three-rate estimator**, not a complete billing engine. Provider
contracts can include separate cache-write categories/lifetimes and other charges
that this representation does not capture. Record model, date, rate assumptions,
usage provenance and excluded charges alongside a cost comparison. The demo's
tokens are scripted estimates and its six-decimal CSV value is rounded; neither
is an invoice or a measured provider cache hit. Student tracer/loop TODOs remain
unchanged, and no paid model call is made by this worksheet.

Primary reading checked 2026-12-26: [OpenAI prompt caching, usage and cost guidance](https://developers.openai.com/api/docs/guides/prompt-caching),
rolling official documentation. It distinguishes cached usage and cache-write
accounting; this exercise preserves the simpler existing kit contract and makes
no claim of current provider prices or newly qualified API support.

## Grading

| Part | Weight |
|------|-------:|
| Autograder (`make grade LAB=0`) | 50% |
| Report: baseline numbers, harness comparison, labeled trace, slide-19 answer | 40% |
| Code quality of `trace.py` | 10% |

## Stretch

- Write a converter from one harness's session log to the kit's JSONL format, so `summarize_trace` works on it.
- Run the basic tier on two models and compare pass^3 and cost per solved task.
