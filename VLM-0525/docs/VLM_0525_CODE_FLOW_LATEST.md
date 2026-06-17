# VLM-0525 Code Flow

## Entrypoints

`run_v13_direct_sample.py`

- Runs one image.
- Reads `IMAGE_URL` or `IMAGE_FILE`.
- Calls `run_sotif_v13_evidence_pipeline(...)`.
- Writes one timestamped run directory.

`run_v13_server_pipeline.sh`

- Downloads CSV image URLs to local files.
- Runs `run_v13_evidence_batch_and_audit.py`.
- Runs an audit-only refresh.

`VLM-0525/run_vlm_0525.sh`

- Clean release wrapper around the server flow and post-run report generation.

## Core Pipeline File

`sotif_teacher_V13_evidence_pipeline.py`

Main function:

```python
run_sotif_v13_evidence_pipeline(...)
```

Data flow:

1. `build_evidence_ledger_with_vlm(...)`
   - VLM emits pure visual W1 evidence.
   - LLM reviews W1 eligibility for TC use.
   - Output splits into:
     - `w1_visual_evidence_items`
     - `w1_tc_eligibility_review`
     - `reviewed_w1_trace_items`

2. `generate_tcs_with_existing_module(...)`
   - Calls image-first TC generation in `sotif_teacher_V13_challenge_module.py`.
   - Normalizes structure only.
   - Does not infer missing semantic fields.

3. `verify_tcs_against_evidence(...)`
   - Checks cited W1 ids and structural support.

4. `apply_support_conflict_ignorance_gate(...)`
   - Separates retained, audit-only, and rejected TCs.

5. `map_tcs_to_pls_with_llm_only(...)`
   - Uses LLM semantic mapping to fixed PL keys.
   - Acts as the precision gate: only strong direct semantic links activate PLs.
   - No deterministic PL mapping path.

6. `build_student_visual_tc_pl_lite_target_v6(...)`
   - Builds compact `stc6`.
   - Requires LLM student TC rank.
   - If rank is missing, target is `abstain` and manifest is
     `not_for_training=true`.

7. `build_audit_record_v13(...)`
   - Exports teacher trace for audit.

## Batch Driver

`run_v13_evidence_batch_and_audit.py`

Responsibilities:

- static compile and smoke tests;
- CSV/image-folder row loading;
- per-case subprocess execution;
- required file audit;
- student dataset packaging;
- batch-level reports.

Important behavior:

- records with `student_visual_tc_pl_lite_manifest_v6.not_for_training=true`
  are skipped during SFT dataset packaging;
- only `student_qwen_vl_sft_v13.jsonl` is emitted as the active student dataset;
- old v5/minimal/fast student files are removed if found.

## Challenge Module

`sotif_teacher_V13_challenge_module.py`

Responsibilities:

- Qwen-VL request helpers;
- image-first W1/TC prompts;
- ISO 21448 TC review prompts;
- LLM student TC ranking.

It should remain the only place where semantic generation/review prompts live.

## Tests

`test_v13_evidence_pipeline.py`

Current smoke coverage:

- pure visual W1 schema accepts visual-only evidence;
- visual W1 rejects semantic extra keys;
- W1 eligibility review validates trace ids;
- no API path fails closed without legacy conversion;
- TC normalization does not infer semantic fields;
- TC-PL mapping without API fails closed;
- no-API pipeline writes new split outputs;
- deprecated PL policy filename and v5 student fields are absent;
- no LLM student rank marks sample not-for-training.

Run:

```bash
python -m py_compile sotif_teacher_V13_challenge_module.py sotif_teacher_V13_evidence_pipeline.py run_v13_direct_sample.py run_v13_evidence_batch_and_audit.py test_v13_evidence_pipeline.py
python test_v13_evidence_pipeline.py
```
