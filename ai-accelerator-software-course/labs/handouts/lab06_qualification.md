# L6 — Qualification evidence and HIL plan

Companion to [the topic deck](../../slides/06_qualification.html). Run from `ai-accelerator-software-course/labs/` using Python 3.9+ with assertions enabled. CPU functional path; no root, GPU or flashing. Suggested 2–3 hours is provisional pending a student pilot.

## Baseline command

```sh
python3 experiments.py report --output result.json
```

## Tasks

1. Run in a fresh output path. Inspect execution, model_tick, source hashes and explicit hardware/power-thermal not_run fields.

2. Compare the functional gate with the hardware gate. A CPU model pass must not promote a real target.

3. Fill TARGET_EVIDENCE.md with known facts; leave all unavailable board/SDK/physical execution rows not-run. Design one-board reservation, logging, recovery and rollback.

4. If a designated supported target is actually available, define a separate reviewed adapter experiment before any deployment. Distinguish real measurements from the model report.

## Expected evidence and deliverable

Deliver the complete status matrix, logs and a reproducible dry-run plan. Filling a manifest or quoting a vendor peak does not validate a device.

## Executed matrix and policy controls

```sh
PYTHONHASHSEED=0 python3 qualification_matrix.py --output qualification-new.json
python3 -m unittest discover -s tests -v
```

Use a new output filename. The runner compiles three course Python files to temporary CPython bytecode, hashes the artifacts, then executes the existing functional model. This is neither a firmware build nor an ISA emulator. The [reference report](../examples/qualification_report.json) retains the full model report and a separate decision for each stage. Model ticks remain simulated time.

| Actual evidence | Execution stage | Decision |
|---|---|---|
| Three bytecode artifacts and compilation log | `built_only` | Incomplete for model execution |
| Scenarios, invariant checks and bounded exploration | `simulator_run` | Passed for the declared CPU model checks |
| Device functionality, recovery and power/thermal | `not_run` | Physical decision incomplete; no board, adapter or target image |

Record **stage** separately from each required check's **outcome**: `passed`, `failed`, `unsupported` or `not_run`. A missing board is `not_run`; `unsupported` requires an explicit capability limitation, not a guessed hardware property. These are course terms, not a lossless Twister export schema. A real adapter must preserve its native statuses and raw logs too, including build errors, timeouts and skips.

The harness declares expected source/build/target/run identity and required checks before evaluating results. Missing checks, mismatched identity or absent evidence references invalidate a record. Failed checks remain visible even when evidence is also invalid. Unsupported or unexecuted requirements block acceptance; they are not silently removed from the denominator.

The nine new tests include **fabricated policy records** for a complete positive control, absent board despite claimed device execution, build/simulator promotion attempts, failed checks with missing logs, unsupported/not-run reasons, identity mismatch and malformed/missing checks. Their passing result validates these policy cases, not any device. The actual report has no device-run row.

Exercise: remove a required check, substitute another build/run identity, then claim a device run with `available=False`. Explain each refusal. For a future target, freeze the required properties and instruments, obtain the supported build/board identity, execute bounded known-good work and recovery, and archive observed logs before asking for physical acceptance. Physical criteria are target-specific; the three worksheet properties are not a universal silicon qualification suite.

The JSON, hashes and evidence paths are reproducibility aids. The policy does not read or authenticate those referenced logs, isolate malicious code, reserve a board, run Twister, flash firmware, measure telemetry or authorize deployment. See the [source and execution note](../../references/qualification_matrix_2026_11.md).

## Worked decision: retain failures when evidence is invalid

Before modifying a report, predict the decision and its diagnostic lists. The course
policy in `qualification_matrix.decide` gives the summary status this precedence:
`invalid` (record errors), then `failed` (known failures), then `incomplete` (missing
execution/requirements), otherwise `passed`. It retains the lists independently.
An invalid record can therefore still contain a known failed check; its top-level
status is not permission to discard that failure.

Use these **fabricated policy inputs**, not device or model results. The identity
strings and evidence reference below are fixture labels; they are not hashes or logs
from an experiment. The two required checks are illustrative, not a physical test suite.

| Fixture | Summary status | Accepted? | Diagnostic to retain |
| --- | --- | --- | --- |
| Simulator row, all required checks claim passes | passed, model scope only | Yes in this policy control | No errors/failures |
| Same row, functional check failed | failed | No | functional failure |
| Failed row, remove its evidence reference | invalid | No | missing-reference error **and** functional failure |
| Build-only row, claimed passes | incomplete | No | no workload execution |
| Simulator row evaluated for physical scope | incomplete | No | physical execution absent |

Run from `labs/` using the existing policy function:

```python
from copy import deepcopy
from qualification_matrix import decide

expected = dict(source='fixture-source', build='fixture-build',
                target='fixture-model', run='fixture-run')
required = ['functional', 'recovery']  # harness-owned for this exercise
base = dict(stage='simulator_run', identity=expected.copy(),
            checks={name: dict(status='passed', evidence=['fixture-only'])
                    for name in required})
failed = deepcopy(base)
failed['checks']['functional']['status'] = 'failed'
invalid = deepcopy(failed)
invalid['checks']['functional']['evidence'] = []
built = deepcopy(base)
built['stage'] = 'built_only'  # deliberate promotion attempt despite claimed passes

cases = [('model', base, 'model'), ('failure', failed, 'model'),
         ('invalid_failure', invalid, 'model'), ('built', built, 'model'),
         ('physical', base, 'physical')]
results = {name: decide(row, expected, required, scope)
           for name, row, scope in cases}
assert [r['status'] for r in results.values()] == [
    'passed', 'failed', 'invalid', 'incomplete', 'incomplete']
assert [r['accepted'] for r in results.values()] == [True, False, False, False, False]
assert results['invalid_failure']['known_failures'] == ['functional']
assert results['invalid_failure']['errors']
assert results['built']['incomplete'] and results['physical']['incomplete']
for name, result in results.items():
    print(name, result['status'], 'failures:', result['known_failures'])
```

**Submit:** explain why adding a nonempty evidence string to the invalid row changes
its summary to `failed`, not `passed`. Then change the expected run identity on the
harness side and explain why the old row becomes invalid. A repair must preserve
failure history and supply the missing evidence/identity relationship; it cannot turn
a reported failed outcome into a pass by changing the status label alone.

The positive control validates a policy branch only: `decide` checks reference
structure but does not open or authenticate the referenced logs. Real acceptance
still needs actual observed execution and an independently controlled evidence path.
[Zephyr Twister documentation](https://docs.zephyrproject.org/latest/develop/twister/index.html)
(rolling documentation checked 2026-12-13) separately describes build-only and actual
test execution. This course's summary precedence is its own teaching policy, not
Twister's status schema. No Twister, board, firmware or telemetry run occurs here.

Use [ABI](../ABI.md), [AI prompt boundaries](../AI_PROMPTS.md) and the [target evidence template](../TARGET_EVIDENCE.md). Keep simulated time, source findings and real measurements separate.
