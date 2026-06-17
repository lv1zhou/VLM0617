# VLM-0525 Paper-Level 20-Case Ablation Report

Date: 2026-06-04

## Goal

This run validates the paper-facing ablation design for a TVT-style SOTIF-VLM
pipeline. The experiment uses paired trace-reuse wherever possible so that
downstream ablations are derived from the same full teacher trace instead of
letting the VLM re-read the image for every mode.

## Modes

| Mode | Role |
|---|---|
| `direct_vlm_one_shot` | Baseline: direct VLM JSON output without W1, ISO review, TC-PL precision, or student compression stages. |
| `full` | Full image-first SOTIF-VLM pipeline. |
| `no_iso_review` | Reuses the full trace raw TC candidates, bypassing ISO21448 review/merge. |
| `no_pl_precision` | Reuses full retained TCs, reruns LLM TC-PL mapping without the explicit `precision_check` contract. |
| `student_answer_only` | Reuses full teacher trace, outputs answer-only student target with PL labels but no TC explanation. |
| `student_no_salient_overlap` | Reuses full teacher trace, disables salient-overlap TC retention in the student compact target. |

## Automatic Structural Table

| Mode | Samples | Activate | Abstain | Student Valid | Avg Generated TC | Avg Retained TC | Avg TC-PL Links | Avg Student TC | Avg Student PL | Dropped PL |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| direct_vlm_one_shot | 20 | 20 | 0 | 20/20 | 2.75 | 2.75 | 0.00 | 2.75 | 3.35 | 0 |
| full | 20 | 20 | 0 | 20/20 | 3.85 | 2.60 | 2.85 | 2.55 | 2.55 | 0 |
| no_iso_review | 20 | 19 | 1 | 20/20 | 6.85 | 3.60 | 3.70 | 2.45 | 2.40 | 1 |
| no_pl_precision | 20 | 16 | 4 | 20/20 | 3.85 | 2.60 | 2.50 | 2.00 | 2.05 | 0 |
| student_answer_only | 20 | 20 | 0 | 20/20 | 3.85 | 2.60 | 2.85 | 0.00 | 2.55 | 0 |
| student_no_salient_overlap | 20 | 20 | 0 | 20/20 | 3.85 | 2.60 | 2.85 | 2.30 | 2.55 | 0 |

## Findings

1. Full mode is structurally stable on this 20-case pilot:
   - `20/20` activate.
   - `20/20` student target valid.
   - `0` dropped active PL.

2. `no_iso_review` increases candidate pressure:
   - Avg generated TC rises from `3.85` to `6.85`.
   - Avg retained TC rises from `2.60` to `3.60`.
   - One case becomes student abstain due to dropped unique PL in the compact target.
   - Interpretation: ISO review/merge is useful for suppressing raw TC expansion and reducing downstream student compression burden.

3. `no_pl_precision` weakens TC-PL mapping reliability:
   - `4/20` cases abstain due to no accepted TC-PL link after removing the explicit precision-check contract.
   - Interpretation: the precision sub-contract is not just decoration; it stabilizes the LLM mapping schema and directness judgement.

4. `student_answer_only` is structurally valid but loses explanatory TC supervision:
   - Avg student TC becomes `0`.
   - This is a good main-paper student ablation because it isolates whether TC explanation is useful for training/evaluation.

5. `student_no_salient_overlap` remains valid but compresses TC count:
   - Avg student TC drops from `2.55` to `2.30`.
   - This mode is useful when paired with downstream student evaluation, but the current automatic table alone cannot prove learning degradation.

6. Direct VLM one-shot baseline is structurally valid after LLM-only repair:
   - `20/20` valid.
   - It predicts more PL labels on average (`3.35`) than full (`2.55`), suggesting potential over-broad PL labeling.
   - It has no TC-PL trace links, so it is less explainable than the full method.

## Code Changes During This Run

- Added trace-reuse replay:
  - `run_v13_ablation_replay.py`
  - `run_sotif_v13_replay_ablation_from_result(...)`
  - `v13_ablation_trace.json`

- Added direct one-shot baseline:
  - `run_v13_direct_vlm_baseline.py`

- Added automatic paper table aggregation:
  - `tools/aggregate_v13_ablation_results.py`
  - `output_v13_paper20_combined/ablation_paper_table_all.md`

- Fixed structural prompt issues without semantic hardcoding:
  - W1 eligibility repair now explicitly keeps mechanism names out of `visual_state`.
  - TC-PL mapping repair now explicitly rejects unknown PL keys, including nonexistent `PL_free_space_occupancy_limitation`.
  - Direct baseline prompt now distinguishes `observability` function from `PL_vru_observability_limitation`.

- Fixed a student compression coverage bug:
  - `student_keep=false` no longer removes a ranked TC from consideration when it carries unique active PL coverage.

## TVT Readiness

This 20-case pilot supports the experimental design but is not yet sufficient
as a final TVT table. It is ready to scale to:

1. 50-case pilot with manual audit of TC validity, grounding, duplicate rate,
   and PL precision.
2. 200-case paper run for final automatic metrics.
3. Human audit subset for claim support:
   - TC is ISO21448/SOTIF trigger condition.
   - TC is image grounded.
   - TC is not ordinary object presence.
   - PL is directly supported by TC.
   - Student compact target preserves TC skeleton and PL coverage.
