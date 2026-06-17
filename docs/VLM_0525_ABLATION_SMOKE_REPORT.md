# VLM-0525 Ablation Smoke Report

Date: 2026-06-03

## Scope

This smoke run validates the modular ablation implementation before expanding
to 10-case or 50-case experiments.

Smoke sample:

- `044_00044_0044_N.jpg`

Modes:

- `full`
- `no_iso_review`
- `no_pl_precision`
- `student_answer_only`
- `student_no_salient_overlap`

## Code Checks

- Python compile check: passed.
- Unit tests: 30 / 30 passed.
- PowerShell ablation script syntax: passed.
- PowerShell ablation orchestration with `-SkipExisting`: passed.

The local Windows environment does not provide `bash`, so the `.sh` script was
not syntax-checked locally. It is retained for Linux/server execution.

## Smoke Results

| Mode | Decision | Generated TC | Retained TC | Audit-only TC | Rejected TC | TC-PL Links | Student TC | Student PL | Student Valid |
|---|---|---:|---:|---:|---:|---:|---:|---:|---|
| full | activate | 4 | 3 | 1 | 0 | 3 | 3 | 2 | true |
| no_iso_review | activate | 6 | 3 | 2 | 1 | 3 | 2 | 1 | true |
| no_pl_precision | activate | 4 | 3 | 0 | 1 | 3 | 3 | 2 | true |
| student_answer_only | activate | 4 | 3 | 0 | 1 | 3 | 0 | 2 | true |
| student_no_salient_overlap | activate | 3 | 3 | 0 | 0 | 4 | 3 | 3 | true |

All smoke modes reported structural issue count `0`.

## Important Design Check

`no_pl_precision` is now a prompt-level ablation, not only a Python validation
switch:

- Full mode requires `precision_check` in strong TC-PL links.
- `no_pl_precision` removes the explicit `precision_check` subfield from the
  prompt contract and disables only that structural requirement.
- The LLM semantic TC-PL mapping stage and fixed PL ontology are still active.

The latest smoke confirmed:

- `pl_precision_required=false`
- strong links have empty `precision_check`
- mapping remains LLM semantic mapping with no Python semantic fallback.

## Example: Full Mode Teacher TC Set

For `044_00044_0044_N.jpg`, the reviewed TC set includes image-specific
conditions:

- A loaded flatbed truck carrying stacked wooden logs in the right lane creates
  classification and identity ambiguity.
- A cluster of orange traffic cones near the left curb partially blocks the
  roadside edge and interrupts guardrail continuity.
- A continuous green construction barrier screens the left roadside and hides
  the area behind it.
- A curved elevated highway structure creates a complex far-ahead road-structure
  geometry.

The student compact target keeps three concise TCs and maps them to:

- `PL_object_classification_limitation`
- `PL_road_structure_limitation`

## Limitations Before Full 10-Case Ablation

The smoke modes were run as separate VLM calls. This validates that every mode
is executable and structurally clean, but it introduces stochastic teacher-output
variation across modes. For paper-scale ablation, record this limitation or add
a trace-reuse runner for paired downstream student-only ablations.

## Recommended Next Run

Server/Linux:

```bash
export DASHSCOPE_API_KEY="your_key_here"
bash run_v13_ablation_10case.sh
```

Local Windows:

```powershell
$env:DASHSCOPE_API_KEY="your_key_here"
powershell -ExecutionPolicy Bypass -File .\run_v13_ablation_10case.ps1
```
