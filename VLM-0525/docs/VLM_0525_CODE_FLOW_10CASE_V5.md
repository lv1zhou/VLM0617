# VLM-0525 Code Flow Snapshot - 10 Case v5

Date: 2026-06-01

## Entry Points

Main batch command:

```bash
export DASHSCOPE_API_KEY="YOUR_KEY"
export QWEN_VL_MODEL="qwen-vl-max"
export VLM0525_UNIFIED_ONLY=1
python run_v13_evidence_batch_and_audit.py \
  --csv input/export_urls_8.csv \
  --output-root output_v13_latest_clean_10case_v5 \
  --limit 10 \
  --timeout 2400
```

Single sample runner:

```bash
python run_v13_direct_sample.py
```

Core pipeline:

```python
run_sotif_v13_evidence_pipeline(...)
```

## Pipeline Stages

### 1. Direct W1 Visual Ledger

File: `sotif_teacher_V13_evidence_pipeline.py`

Functions:

- `build_evidence_ledger_with_vlm(...)`
- `validate_direct_w1_evidence_ledger(...)`
- `_direct_w1_obj_to_ledger(...)`

Prompt:

- `DIRECT_W1_EVIDENCE_LEDGER_PROMPT`

Role:

- The VLM directly reads the image and outputs W1 visual evidence.
- W1 is only visual evidence: region, visible anchor, visible state, cues, object terms, evidence phrase.
- Python does not infer degradation mechanism, functional class, operational question, or PL.

### 2. W1-to-TC Eligibility Review

Functions:

- `review_w1_for_tc_eligibility_with_llm(...)`
- `validate_w1_tc_eligibility_review(...)`
- `_partial_valid_w1_tc_eligibility_review(...)`

Prompt:

- `W1_TC_ELIGIBILITY_REVIEW_PROMPT`

Role:

- LLM reviews each W1 item for TC eligibility.
- Python validates exact schema/enums and ID consistency.
- If full review fails after retries, Python accepts only structurally valid LLM-produced records.
- Invalid records are dropped from TC eligibility; they are not repaired or semantically completed.

This is the v5 fix that improved 10-case yield from 3/10 activate to 7/10 activate while keeping structural failures at 0.

### 3. Image-First TC Generation And ISO 21448 Review

Functions:

- `generate_tcs_with_existing_module(...)`
- `normalize_tc_record(...)`
- `verify_tcs_against_evidence(...)`
- `apply_support_conflict_ignorance_gate(...)`

Related challenge-module functions:

- `generate_image_first_tcs_with_llm_v13(...)`
- `rank_student_tcs_with_llm_v13(...)`

Role:

- TC is generated from image-first VLM reasoning constrained by reviewed W1 evidence.
- TC must describe a visible SOTIF trigger condition, not just object presence.
- TC can cite multiple W1 evidence IDs.
- Python gates only support/conflict/trace completeness; it does not write replacement TC text.

### 4. LLM-Only TC-PL Mapping

Functions:

- `map_tcs_to_pls_with_llm_only(...)`
- `validate_llm_tc_pl_mapping(...)`
- `generate_pl_hypotheses_from_links(...)`

Prompt:

- `LLM_TC_PL_MAPPING_PROMPT`

Role:

- LLM maps retained TCs to fixed PL ontology keys.
- One TC may map to multiple PLs.
- Each link must contain one PL key only.
- Python validates the link structure and evidence basis.

### 5. Student Compact Target

Functions:

- `build_student_visual_tc_pl_lite_target_v6(...)`
- `validate_student_visual_tc_pl_lite_target_v6(...)`
- `build_student_visual_tc_pl_lite_sft_record_v6(...)`
- `build_student_visual_tc_pl_lite_manifest_v6(...)`

Output:

- `student_visual_tc_pl_lite_target_v6.json`
- `student_visual_tc_pl_lite_sft_v6.jsonl`
- Root-level merged `student_visual_tc_pl_lite_sft_v6.jsonl`

Student format:

```json
{
  "v": "stc6",
  "decision": "activate",
  "ve": [{"id": "E1", "area": "front_center", "obj": "...", "cue": "..."}],
  "tc": [{"id": "T1", "ve": ["E1"], "text": "...", "func": ["classification"]}],
  "pl": [{"key": "PL_object_classification_limitation", "tc": ["T1"]}]
}
```

The system role explains `visual_evidence`, `TC`, and `PL`, so the abbreviations are not left ambiguous for the student model.

## v5 Verification

Commands run:

```bash
python -m py_compile sotif_teacher_V13_evidence_pipeline.py run_v13_evidence_batch_and_audit.py test_v13_evidence_pipeline.py
python test_v13_evidence_pipeline.py
```

Results:

- 11/11 smoke tests passed.
- 10-case batch generated 10 result files.
- Structural audit failure count: 0.
- Student SFT valid rate: 1.0.

## Red-Line Compliance

The current code path avoids:

- Python TC text fallback.
- Python W1 semantic conversion.
- Python keyword-based TC-PL mapping.
- Hard truncation of TC text.
- Keeping incomplete teacher positives for student SFT.

The only allowed Python operations are:

- schema validation;
- exact enum validation;
- ID trace checking;
- evidence/TC/PL packaging;
- fail-closed filtering of invalid model outputs.
