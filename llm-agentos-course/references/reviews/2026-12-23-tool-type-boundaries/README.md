# Lab 7 tool-type boundaries review — 2026-12-23

The new worksheet runs the provided `type_ok` without completing the student
schema/registry/sandbox TODOs. It demonstrates bool/numeric distinctions, recursive
item checks, empty arrays, the Python-int/integral-JSON-number difference and an
unsupported `minimum` keyword. No source, tests, slides or protocol pins changed.

[Before](before.png) and [after](after.png) render the actual handout with the same
renderer and 1152 × 1600 viewport, full page.

## Observed Python 3.12 execution

```text
integer value: True
boolean is not an integer: False
integral float in this helper: False
integer is a number: True
boolean is not a number: False
numeric string: False
all integer items: True
one boolean item: False
empty array: True
unsupported minimum keyword: True
provided-helper controls: 10
```

The complete worksheet passed. `grade.py kit` passed all 36 existing kit tests.
`grade.py 7` still returns nonzero and lists 19 student TODOs (score 0/19), all
in unchanged source. This is an expected incomplete exercise, not a registry or
sandbox validation pass. No real sandbox backend or model endpoint was exercised
by the worksheet.

Official comparison reading, checked 2026-12-23: JSON Schema
[numeric types](https://json-schema.org/understanding-json-schema/reference/numeric),
[boolean](https://json-schema.org/understanding-json-schema/reference/boolean), and
[array items](https://json-schema.org/understanding-json-schema/reference/array#items).
These rolling pages do not qualify an installed external validator. The course
helper implements a limited native-Python contract; historical/deferred audit
boundaries remain intact.
