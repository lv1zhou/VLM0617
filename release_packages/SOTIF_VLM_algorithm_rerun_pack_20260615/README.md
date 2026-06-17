# SOTIF VLM Algorithm And Rerun Pack

This package freezes the current V13/VLM-0525 algorithm code plus the 2026-06-15
20-case run records. It is intended as a clean handoff folder for server reruns
and future data ingestion.

No API key is stored in this package. Set keys only through environment
variables before running.

## Layout

```text
algorithm/
  run_v13_evidence_batch_and_audit.py
  run_v13_direct_sample.py
  sotif_teacher_V13_evidence_pipeline.py
  sotif_teacher_V13_challenge_module.py
  test_v13_evidence_pipeline.py
  tools/
  docs/

records/
  combined_20case_qwen37_summary.json
  combined_20case_qwen37_rows.json
  CASE_RECORD_SUMMARY.md
  case_index_20case.json
  case_index_20case.csv
  case_key_artifacts/<sample>/

rerun/
  RERUN_RUNBOOK.md
  rerun_manifest_20case.json
  blocked_samples_for_retry.json

incoming_data/
  NEW_DATA_TEMPLATE.csv
  README_INCOMING_DATA.md
```

## Current 20-Case Snapshot

- Valid teacher ledgers: 20 / 20
- Teacher decisions: 20 activate, 0 abstain
- Trainable student targets: 19 / 20
- Student not-for-training: 1 / 20
- Known blocked sample: `00005_0005_N_jpg`
- Blocked reason: `blocked_no_llm_rank`
- Student TC distribution over all 20 samples: `{0: 1, 1: 11, 2: 6, 3: 2}`
- Student TC distribution over trainable samples: `{1: 11, 2: 6, 3: 2}`

## Active Pipeline

```text
driving image
-> VLM pure visual W1 evidence ledger
-> LLM W1-to-TC eligibility review
-> image-first TC generation
-> LLM ISO 21448 TC review / merge / rewrite
-> LLM-only TC-PL semantic mapping
-> LLM-ranked compact stc6 Qwen-VL student target
```

Important red lines:

- Python does not write semantic W1, TC, PL, or student target text.
- Student TC selection requires LLM rank.
- Teacher-order fallback for student compact target is disabled.
- If student ranking is unavailable, the sample is marked `not_for_training`.

## Basic Server Use

```bash
cd algorithm
python -m py_compile sotif_teacher_V13_evidence_pipeline.py sotif_teacher_V13_challenge_module.py run_v13_evidence_batch_and_audit.py
python test_v13_evidence_pipeline.py
```

Set the API key outside the package:

```bash
export DASHSCOPE_API_KEY="your_key_here"
export QWEN_VL_MODEL="qwen3.7-plus"
```

Run new data from CSV:

```bash
python run_v13_evidence_batch_and_audit.py \
  --csv ../incoming_data/new_data.csv \
  --output-root ../runs/qwen37_100case_YYYYMMDD \
  --limit 100 \
  --timeout 1800 \
  --skip-existing
```

Run local image folder:

```bash
python run_v13_evidence_batch_and_audit.py \
  --image-dir ../incoming_data/images \
  --output-root ../runs/qwen37_images_YYYYMMDD \
  --timeout 1800 \
  --skip-existing
```

Refresh audit only:

```bash
python run_v13_evidence_batch_and_audit.py \
  --csv ../incoming_data/new_data.csv \
  --output-root ../runs/qwen37_100case_YYYYMMDD \
  --audit-only
```

## Recommended Next Experiment

Start with a 100-case server run before a full large-scale run:

- 60 ordinary road/city scenes
- 20 complex VRU, occlusion, construction, or traffic-control scenes
- 20 likely clean or low-risk scenes

Acceptance checks:

- valid ledger rate >= 95%
- trainable student target rate >= 90-95%
- structural issue count = 0
- dropped unique PL near 0
- clean/abstain examples exist and pass manual spot-check
- random manual audit of at least 20 teacher TC outputs
