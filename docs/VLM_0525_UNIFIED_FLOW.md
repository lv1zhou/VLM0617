# VLM-0525 Unified Flow

This document is the short operational reference for the latest clean flow.

## Pipeline

```text
image
-> VLM pure visual W1 evidence ledger
-> LLM W1-to-TC eligibility review
-> image-first TC candidates
-> LLM ISO 21448 TC review / merge / rewrite
-> LLM-only TC-PL mapping / precision gate
-> compact stc6 student target
```

The active code path does not call V11 and does not emit legacy student target
formats. Python validates and packages; it does not synthesize semantic
content.

## Run 10 Cases

```bash
export DASHSCOPE_API_KEY="your_dashscope_key"
export QWEN_VL_MODEL="qwen-vl-max"
LIMIT=10 bash run_v13_server_pipeline.sh input/export_urls_8.csv output_v13_latest_10case
```

Packaged release:

```bash
cd VLM-0525
export DASHSCOPE_API_KEY="your_dashscope_key"
export QWEN_VL_MODEL="qwen-vl-max"
LIMIT=10 bash run_vlm_0525.sh input/export_urls_8.csv output_v13_latest_10case
```

## Student Data

Default training file:

```text
student_dataset/student_qwen_vl_sft_v13.jsonl
```

Target schema:

```json
{"v":"stc6","decision":"activate","ve":[],"tc":[],"pl":[]}
```

The system prompt defines:

- TC: SOTIF Trigger Condition, a visible scenario condition that may trigger
  perception or planning insufficiency.
- PL: Perception Limitation linked to TC ids.
- `ve`: phrase-level visual evidence.
- `func`: directly affected perception/planning function.

## Review Files

Per sample:

- `v13_w1_visual_evidence.json`
- `v13_w1_tc_eligibility_review.json`
- `v13_reviewed_w1_trace.json`
- `v13_image_first_tc_candidates.json`
- `v13_iso21448_tc_review.json`
- `v13_tc_pl_mapping_policy.json`
- `v13_tc_pl_links.json`
- `student_visual_tc_pl_lite_target_v6.json`
- `student_visual_tc_pl_lite_manifest_v6.json`

Batch:

- `v13_evidence_pipeline_audit_summary.md`
- `student_visual_tc_pl_lite_quality_report_v6.md`
- `student_dataset/manifest.json`
