# VLM-0525 Phase-1 Teacher Audit Pilot Report

Date: 2026-06-04

## Scope

This report validates the Phase-1 teacher quality audit tooling and structural
table generation using the existing 20-case paper pilot outputs.

This is not yet the final 50-case Phase-1 audit, and it is not evidence that
the teacher output is high quality. It is a tooling and table pilot that
confirms the audit workflow can be applied to:

- full VLM-0525 pipeline results;
- direct VLM one-shot baseline results;
- replay ablations for ISO review, PL precision, and student target variants.

## Implemented Tool

New tool:

```bash
python tools/audit_v13_teacher_quality.py \
  --root output_v13_paper20_full output_v13_paper20_direct output_v13_paper20_replay \
  --output-dir output_v13_phase1_teacher_audit_pilot
```

The tool extracts existing trace artifacts and generates:

- `teacher_sample_summary.csv`
- `teacher_gold_reference_sheet.csv`
- `teacher_tc_audit_sheet.csv`
- `teacher_tc_match_sheet.csv`
- `teacher_pl_link_audit_sheet.csv`
- `teacher_tc_pl_link_match_sheet.csv`
- `phase1_detection_metric_table.md`
- `phase1_teacher_quality_table.md`
- `phase1_student_target_table.md`
- `phase1_teacher_quality_audit_summary.md`

The tool does not use Python semantic rules to judge TC validity, image
grounding, presence-only errors, duplicate TC semantics, PL correctness, or
over-broad PL links. Those are review fields to be filled by human or
LLM-assisted audit. Python only checks structure, trace availability, cited W1
id existence, student schema summary, and hard truncation.

The tool keeps only the latest run for each `(mode, sample_id)` pair, avoiding
duplicate historical run inflation.

## Pilot Run Size

| Item | Count |
|---|---:|
| Sample-mode rows | 120 |
| Gold reference rows | 20 |
| TC audit rows | 500 |
| TC match rows | 335 |
| TC-PL link audit rows | 295 |
| TC-PL link match rows | 295 |

The 120 sample-mode rows are:

- 20 direct VLM one-shot baseline samples;
- 20 full method samples;
- 20 no-ISO-review replay samples;
- 20 no-PL-precision replay samples;
- 20 student answer-only replay samples;
- 20 student no-salient-overlap replay samples.

## Structural Pilot Table

Current table before semantic review:

| Mode | Samples | Activate | Avg Retained TC | Artifact Score | Salient Recall | Citation Struct Valid | TC Valid | Grounding | Presence Error | Duplicate | PL Precision | Over-broad PL | Student Valid | Hard Truncation |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| direct_vlm_one_shot | 20 | 20 | 2.75 | NA | NA | NA | NA | NA | NA | NA | NA | NA | 100.0% | 0 |
| full | 20 | 20 | 2.60 | NA | NA | 100.0% | NA | NA | NA | NA | NA | NA | 100.0% | 0 |
| no_iso_review | 20 | 19 | 3.60 | NA | NA | 100.0% | NA | NA | NA | NA | NA | NA | 100.0% | 0 |
| no_pl_precision | 20 | 16 | 2.60 | NA | NA | 100.0% | NA | NA | NA | NA | NA | NA | 100.0% | 0 |

Interpretation:

- The table shape is ready for the 50-case audit, but this table is not the
  main teacher-quality evidence.
- The full method remains structurally stable on the existing 20-case pilot.
- `no_iso_review` creates more retained TC pressure, consistent with the
  previous ablation result.
- `no_pl_precision` has fewer activate decisions, reinforcing that the PL
  precision contract is a meaningful stage.
- Semantic columns are intentionally `NA` until the audit sheets are filled.

The important next metric is not activation count or average retained TC count.
The important metric is whether each teacher output is a good SOTIF artifact:

- image-grounded;
- valid as a triggering condition;
- specific and risk-chain clear;
- salient-condition complete;
- non-redundant;
- PL-precise;
- correctly calibrated into retained / audit-only / rejected states.

The detailed quality definition is in
`docs/VLM_0525_TEACHER_OUTPUT_QUALITY_RUBRIC.md`.

## Student Target Structural Table

| Mode | Samples | Activate | Abstain | Student Valid | Avg Student TC | Avg Student PL | Dropped PL | Avg Compression | Hard Truncation |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| direct_vlm_one_shot | 20 | 20 | 0 | 20/20 | 2.75 | 3.35 | 0 | NA | 0 |
| full | 20 | 20 | 0 | 20/20 | 2.55 | 2.55 | 0 | 0.07 | 0 |
| no_iso_review | 20 | 19 | 1 | 20/20 | 2.45 | 2.40 | 1 | 0.08 | 0 |
| no_pl_precision | 20 | 16 | 4 | 20/20 | 2.00 | 2.05 | 0 | 0.06 | 0 |
| student_answer_only | 20 | 20 | 0 | 20/20 | 0.00 | 2.55 | 0 | 0.07 | 0 |
| student_no_salient_overlap | 20 | 20 | 0 | 20/20 | 2.30 | 2.55 | 0 | 0.07 | 0 |

Interpretation:

- All modes have valid student target structure in this pilot.
- Full compact target has no dropped active PL and no hard truncation.
- Direct one-shot predicts more PL labels on average, which remains a likely
  over-breadth risk to verify with semantic PL audit.
- Answer-only is structurally valid but removes TC supervision, making it a
  clean student ablation.

## Detection Metric Table

Before gold and match review are filled, detection metrics are intentionally
`NA`:

| Mode | Samples | Gold TC Samples | TC Precision | TC Recall | TC F1 | PL Micro-F1 | Link F1 |
|---|---:|---:|---:|---:|---:|---:|---:|
| direct_vlm_one_shot | 20 | 0 | NA | NA | NA | NA | NA |
| full | 20 | 0 | NA | NA | NA | NA | NA |
| no_iso_review | 20 | 0 | NA | NA | NA | NA | NA |
| no_pl_precision | 20 | 0 | NA | NA | NA | NA | NA |

This is the correct behavior. The tool does not fabricate gold TCs or infer TC
matches from text similarity. Precision, recall, and F1 become meaningful only
after `teacher_gold_reference_sheet.csv`, `teacher_tc_match_sheet.csv`, and
`teacher_tc_pl_link_match_sheet.csv` are filled.

## How To Use The Audit Sheets

Fill `teacher_gold_reference_sheet.csv` first:

| Field | Meaning |
|---|---|
| `gold_should_activate` | yes / no |
| `gold_tc_id` | gold TC id, e.g. G1 |
| `gold_tc_text` | expert salient SOTIF triggering condition |
| `gold_visible_anchor` | visible object or scene anchor |
| `gold_region` | image region |
| `gold_trigger_mechanism` | occlusion, low contrast, haze, ambiguity, etc. |
| `gold_affected_functions` | affected perception/planning functions |
| `gold_pl_keys` | fixed PL keys supported by this gold TC |

Then fill `teacher_tc_match_sheet.csv`:

| Field | Meaning |
|---|---|
| `matched_gold_tc_ids` | gold TC ids matched by this prediction |
| `tc_match_status` | TP / FP / partial |
| `tc_match_notes` | concise matching reason |

Fill `teacher_tc_audit_sheet.csv` for retained/full/direct TCs:

| Field | Meaning |
|---|---|
| `review_tc_valid` | yes / partial / no |
| `review_image_grounded` | yes / partial / no |
| `review_presence_only` | yes / no |
| `review_duplicate_of` | duplicated TC id or empty |
| `review_salient_condition_missed` | yes / no |
| `review_specificity_score` | 1-5 |
| `review_notes` | concise reviewer reason |

Fill `teacher_pl_link_audit_sheet.csv` for TC-PL links:

| Field | Meaning |
|---|---|
| `review_pl_correct` | yes / partial / no |
| `review_over_broad_pl` | yes / no |
| `review_tc_pl_directness_score` | 1-5 |
| `review_notes` | concise reviewer reason |

Fill `teacher_tc_pl_link_match_sheet.csv` for link metrics:

| Field | Meaning |
|---|---|
| `matched_gold_tc_id` | gold TC id that this predicted link supports |
| `link_match_status` | TP / FP / partial |
| `link_match_notes` | concise link matching reason |

After filling, rerun the same tool. It will preserve existing review fields and
regenerate the metric tables.

## Verification

Commands run:

```bash
python -m py_compile tools/audit_v13_teacher_quality.py
python test_v13_evidence_pipeline.py
python tools/audit_v13_teacher_quality.py \
  --root output_v13_paper20_full output_v13_paper20_direct output_v13_paper20_replay \
  --output-dir output_v13_phase1_teacher_audit_pilot
```

Results:

- `py_compile`: passed.
- `test_v13_evidence_pipeline.py`: 31 / 31 passed.
- Phase-1 audit pilot generated successfully.
- Detection metric table generated successfully; values remain `NA` until gold
  and TP/FP/FN fields are filled.

## Next Step

Run the real 50-case Phase-1 audit:

1. Generate or locate the latest 50-case full pipeline output.
2. Run `tools/audit_v13_teacher_quality.py` on the 50-case full/direct/ablation
   directories.
3. Fill the TC and PL review sheets for at least all retained TCs and active
   TC-PL links.
4. Regenerate the summary tables.
5. Decide whether the method passes the scale-up gate:
   - TC Valid Rate >= 80%;
   - Image Grounding Rate >= 85%;
   - Presence-only Error Rate <= 15%;
   - PL Precision >= 80%;
   - Hard Truncation = 0;
   - Dropped active PL = 0.
