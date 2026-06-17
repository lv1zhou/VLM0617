# SOTIF-VLM VLM-0525

Auditable image-first SOTIF teacher pipeline for autonomous-driving VLM data.

The current release removes the old V11 entry path and rule-generated semantic
repair paths. The active flow is:

```text
driving image
-> VLM pure visual W1 evidence ledger
-> LLM W1-to-TC eligibility review
-> image-first TC generation
-> LLM ISO 21448 TC review / merge / rewrite
-> LLM-only TC-PL semantic mapping as the precision gate
-> compact stc6 Qwen-VL student target
```

## Core Files

| File | Role |
| --- | --- |
| `run_v13_direct_sample.py` | Single-image entrypoint. It calls the V13 pipeline directly; no V11 path. |
| `sotif_teacher_V13_evidence_pipeline.py` | Main teacher/student pipeline, validators, audit exports, and stc6 student target builder. |
| `sotif_teacher_V13_challenge_module.py` | Shared Qwen-VL calls and image-first TC generation/review prompts. |
| `run_v13_evidence_batch_and_audit.py` | Batch runner, audit refresh, quality reports, and student dataset packager. |
| `run_v13_server_pipeline.sh` | Server one-step image download, batch generation, and audit refresh. |
| `run_v13_10case_one_step.sh` | Convenience wrapper that runs the clean `VLM-0525` package. |
| `test_v13_evidence_pipeline.py` | Smoke/regression tests for the red-line contracts. |

## Student Format

The only active training dataset is:

```text
student_dataset/student_qwen_vl_sft_v13.jsonl
```

Each assistant answer is compact `stc6` JSON:

```json
{"v":"stc6","decision":"activate","ve":[],"tc":[],"pl":[]}
```

Field meanings:

- `ve`: phrase-level visual evidence.
- `tc`: SOTIF Trigger Condition, a visible scenario condition that may trigger perception or planning insufficiency.
- `pl`: Perception Limitation linked to one or more TC ids.
- `func`: directly affected perception/planning functions.

The system prompt explicitly defines TC and PL for small Qwen-VL students.

## Main Outputs

Per sample:

```text
v13_w1_visual_evidence.json
v13_w1_tc_eligibility_review.json
v13_reviewed_w1_trace.json
v13_image_first_tc_candidates.json
v13_iso21448_tc_review.json
v13_tc_reliability_gate.json
v13_tc_pl_mapping_policy.json
v13_tc_pl_links.json
student_visual_tc_pl_lite_target_v6.json
student_visual_tc_pl_lite_manifest_v6.json
audit_export_v13.jsonl
```

Batch level:

```text
v13_evidence_pipeline_audit_summary.json/md
student_visual_tc_pl_lite_quality_report_v6.json/md
student_dataset/student_qwen_vl_sft_v13.jsonl
student_dataset/manifest.json
```

## Run

Set the DashScope API key in the shell. Do not commit it.

```bash
export DASHSCOPE_API_KEY="your_dashscope_key"
export QWEN_VL_MODEL="qwen-vl-max"
LIMIT=10 bash run_v13_server_pipeline.sh input/export_urls_8.csv output_v13_latest_10case
```

For the packaged release:

```bash
cd VLM-0525
export DASHSCOPE_API_KEY="your_dashscope_key"
LIMIT=10 bash run_vlm_0525.sh input/export_urls_8.csv output_v13_latest_10case
```

## Red Lines

- Python does not write semantic W1, TC, PL, or student target text.
- If an LLM semantic stage fails validation, the pipeline fails closed or marks
  the sample not-for-training.
- Student TC selection requires LLM rank; teacher-order fallback is disabled.
- TC generation is recall-oriented and image-first; TC-PL mapping is the
  precision-oriented LLM semantic adjudication stage.
- Python only records mapping policy boundaries and validates schema/IDs/enums/trace.
