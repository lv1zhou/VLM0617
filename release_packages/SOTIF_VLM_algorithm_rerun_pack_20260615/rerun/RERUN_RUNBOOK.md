# Rerun Runbook

This runbook records how to reproduce or extend the current SOTIF VLM pipeline.

## Environment

Use Python 3.10+.

```bash
cd algorithm
pip install -r requirements.txt
```

Set API credentials only in the shell:

```bash
export DASHSCOPE_API_KEY="your_key_here"
export QWEN_VL_MODEL="qwen3.7-plus"
```

PowerShell:

```powershell
$env:DASHSCOPE_API_KEY="your_key_here"
$env:QWEN_VL_MODEL="qwen3.7-plus"
```

## Preflight

```bash
cd algorithm
python -m py_compile sotif_teacher_V13_evidence_pipeline.py sotif_teacher_V13_challenge_module.py run_v13_evidence_batch_and_audit.py
python test_v13_evidence_pipeline.py
```

## Rerun Existing 20-Case Style Data

Use `--skip-existing` so completed samples are not overwritten.

```bash
python run_v13_evidence_batch_and_audit.py \
  --csv ../incoming_data/new_data.csv \
  --output-root ../runs/qwen37_rerun_YYYYMMDD \
  --limit 20 \
  --timeout 1800 \
  --skip-existing
```

## Retry Blocked Samples

Current blocked sample list:

```text
../rerun/blocked_samples_for_retry.json
```

Known current blocked sample:

```text
00005_0005_N_jpg
reason: blocked_no_llm_rank
ranking_source: student_tc_rank_unavailable_no_python_fallback
```

Preferred repair strategy:

1. Retry the sample with the same algorithm and model.
2. If still blocked, retry with another available Qwen model.
3. Do not use teacher order as student rank fallback.
4. Keep the original blocked record for audit comparison.

If the sample corresponds to CSV row 5, rerun only that row:

```bash
python run_v13_evidence_batch_and_audit.py \
  --csv ../incoming_data/new_data.csv \
  --output-root ../runs/qwen37_retry_00005_YYYYMMDD \
  --row-indices 5 \
  --timeout 1800
```

## Run 100-Case Server Pilot

```bash
python run_v13_evidence_batch_and_audit.py \
  --csv ../incoming_data/new_data.csv \
  --output-root ../runs/qwen37_100case_YYYYMMDD \
  --limit 100 \
  --timeout 1800 \
  --skip-existing
```

After running:

```bash
python run_v13_evidence_batch_and_audit.py \
  --csv ../incoming_data/new_data.csv \
  --output-root ../runs/qwen37_100case_YYYYMMDD \
  --audit-only
```

Review:

```text
../runs/qwen37_100case_YYYYMMDD/v13_evidence_pipeline_audit_summary.md
../runs/qwen37_100case_YYYYMMDD/student_visual_tc_pl_lite_quality_report_v6.md
../runs/qwen37_100case_YYYYMMDD/student_dataset/manifest.json
```

## Failure Classes

Use these categories in future notes:

- `api_error_or_quota`: API denied, timeout, free-tier exhausted, network error.
- `blocked_no_llm_rank`: teacher valid but student ranking invalid or empty.
- `blocked_semantic_generation`: semantic teacher stage failed closed.
- `blocked_incomplete_teacher_trace`: teacher abstain was not a true clean scene.
- `structural_issue`: generated files failed schema or audit validation.

## Large-Scale Gate

Move from 100-case pilot to 500-1000 cases only if:

- structural issue count is 0,
- trainable student target rate is stable,
- API retry rate is manageable,
- clean/abstain samples are present,
- manual TC audit does not show systematic hallucination or ordinary-object over-triggering.
