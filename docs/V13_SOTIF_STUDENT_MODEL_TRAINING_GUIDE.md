# V13 SOTIF Student Model Training Guide

Authoritative methodology guide:

```text
docs/V13_SOTIF_EXPERIMENT_METHODOLOGY_UPGRADE_GUIDE.md
```

Execution runbook:

```text
docs/V13_QWEN_VL_STUDENT_TRAINING_AND_TESTING_FINAL.md
```

This document defines the student-model side of the V13 evidence pipeline. It is a practical engineering guide for training or evaluating a small 2B model from V13 outputs.

The student model is an auxiliary validation component, not the main paper contribution. Its purpose is to show that the V13 teacher export is learnable, boundary-aware, and auditable.

## 1. Student Narrative

The student model must support the paper narrative:

```text
Open W1 -> constrained TC -> fixed PL -> gated mapping -> evidence verification -> student learns boundaries.
```

For the student, this means:

```text
Given compact W1 evidence and teacher-produced traceability records,
learn when to activate fixed PLs,
when to abstain,
and when to treat weak, unsupported, duplicated, or context-only signals as boundaries rather than positives.
```

The student is not expected to reproduce the full teacher pipeline. A 2B model should not be asked to perform open-ended visual reasoning, full TC generation, or complex multi-stage adjudication from raw images. It should learn a compact textual/structured decision policy distilled from the teacher.

## 1.1 Final On-Board VLM Student Task

The deployment-oriented student task is now:

```text
image -> compact TC-PL trace with supporting evidence
```

The student VLM should learn the teacher's W1-TC-PL reasoning as a compact
trace, not as a full audit ledger and not as a PL-only black-box answer. The
single training file for this task is:

```text
student_vlm_tc_pl_compact_sft_v13.jsonl
```

Each sample uses one Qwen-VL style QA:

```json
{
  "schema_version": "student_vlm_tc_pl_compact_sft_v13",
  "sample_id": "...",
  "messages": [
    {
      "role": "user",
      "content": [
        {"type": "image", "image": "image_path_or_url"},
        {"type": "text", "text": "Given the driving image, output a compact SOTIF TC-PL trace JSON. Use only visually grounded evidence. Do not predict collision or control actions. Do not invent PL keys. Return JSON only."}
      ]
    },
    {
      "role": "assistant",
      "content": "{...student_vlm_tc_pl_compact_v13 JSON...}"
    }
  ],
  "metadata": {
    "label_source": "assistant_expert_gold",
    "verification_status": "assistant_expert_gold_prefilled"
  }
}
```

The assistant content is one compact target:

```json
{
  "schema_version": "student_vlm_tc_pl_compact_v13",
  "decision": "activate|abstain|boundary",
  "evidence": [],
  "tc": [],
  "pl": [],
  "boundary": {"has_boundary": true, "reason": "..."},
  "abstain_reason": "none|clean_scene|no_tc_generated|no_retained_tc|no_accepted_tc_pl_link|weak_evidence",
  "short_reason": "..."
}
```

`evidence` is the compact W1 layer. It is not a full W1 ledger. It preserves
the minimum sufficient visual evidence needed to support the TC-PL trace.

Deployment output budgets:

```text
evidence: 0-8
tc: 0-5
pl: 0-4
boundary: one summary
short_reason: one sentence
```

These budgets are output-size controls only. They must not create labels, fill
missing PLs, or force a minimum number of W1/TC units.

The teacher-to-student distiller ranks existing teacher trace units by:

```text
accepted TC-PL support
retained TC tier
W1 admissibility
link relevance
driving relevance
ontology annotation explicitness
region/entity/mechanism diversity
boundary value
```

The distiller may drop redundant or low-value evidence, but it must not invent
new W1, TC, PL, or links.

## 2. Design Principles

### 2.1 Keep The Task Small

The target model is small, so the training task must be simple:

- Fixed PL activation or abstention.
- Short evidence-grounded rationale.
- Boundary awareness for audit-only and rejected cases.

Do not train the student to generate long audit ledgers, reconstruct all W1 evidence, or imitate every internal teacher object.

### 2.2 Do Not Fabricate Units

Student data must only represent decision units that exist in the teacher run.

Rules:

- If no TC was generated, do not create fake TC records.
- If no TC-PL candidate link exists, do not create fake link records.
- Clean or no-TC samples are valid sample-level abstention examples.
- Fixed PL negatives may be represented at the sample level, but their reason must be `clean_scene`, `no_retained_tc`, `no_admissible_link`, or `weak_evidence`, not a fabricated TC-link path.

### 2.3 Fixed PL Is Ontology, Not Hard Code

The PL set is fixed because the paper claims an ontology boundary:

```text
Open W1 evidence is mapped into a fixed set of perception limitations.
```

This is not the same as hard-coding scene types. The student should learn fixed PL decisions from evidence traces, not from brittle keywords such as a particular weather word, road name, or construction-object label.

### 2.4 Prefer Structured Supervision Over Long Reasoning

For a 2B model, compact structured fields are more useful than long chain-of-thought style outputs.

The student output should usually be:

```json
{
  "decision": "activate|abstain|boundary",
  "active_pls": [],
  "supporting_tc_ids": [],
  "supporting_w1_evidence": [],
  "reason": "short evidence-grounded explanation"
}
```

## 3. Required Student Outputs

The V13 teacher should produce three student-oriented files.

### 3.1 `student_train_structured_v13.jsonl`

One record per sample.

This is the primary training/evaluation file. It already exists and should remain the canonical student record.

Required fields:

```json
{
  "image_url": "",
  "scene_status": "clean|non_clean|uncertain",
  "active_tcs": [],
  "active_pls": [],
  "tc_pl_links": [],
  "export_tuples": [],
  "audit_only_tcs": [],
  "rejected_tcs": [],
  "rejected_tc_pl_links": [],
  "abstain": true,
  "abstain_reason": "clean_scene|no_tc_generated|no_admissible_pl|no_active_pl|none",
  "evidence_graph": {},
  "evidence_reliability": {},
  "schema_version": "student_structured_v13",
  "schema_variant": "evidence_enhanced"
}
```

Training role:

- sample-level PL activation target
- sample-level abstention target
- compact traceability source

### 3.2 `student_train_reasoning_light_v13.jsonl`

One or more records per sample.

This file should stay short. It is for lightweight rationale learning and sanity checking, not full audit reconstruction.

Required record shape:

```json
{
  "sample_id": "",
  "unit_type": "active_pl|abstention|boundary_summary",
  "unit_id": "",
  "target": "activate|abstain|boundary",
  "rationale": "",
  "schema_version": "student_reasoning_light_v13",
  "schema_variant": "evidence_enhanced"
}
```

Generation rules:

- For each active PL, write one `active_pl` rationale.
- For each abstain sample, write one `abstention` rationale.
- If audit-only or rejected items exist, write one compact `boundary_summary` rationale for the sample.
- Do not write one rationale only for the first active PL when multiple PLs are active.
- Do not invent TC rationales for samples with zero generated TCs.

Current pilot gap:

The CSV5 10-case pilot produced one reasoning-light record per sample. Multi-PL samples such as `001_0202_N.jpg` therefore explained only one active PL even though multiple PLs were active. This is insufficient for student validation and should be fixed.

### 3.3 `student_train_boundary_v13.jsonl`

One record per real boundary unit.

This is optional for minimal experiments but recommended for the paper's "student learns boundaries" claim.

Allowed unit types:

```text
audit_only_tc
rejected_tc
rejected_tc_pl_link
abstention_negative
```

Record shape:

```json
{
  "sample_id": "",
  "unit_type": "audit_only_tc|rejected_tc|rejected_tc_pl_link|abstention_negative",
  "unit_id": "",
  "input_summary": "",
  "target": "boundary|reject|not_activate|abstain",
  "failure_reasons": [],
  "supporting_w1_evidence": [],
  "reason": "",
  "schema_version": "student_boundary_v13"
}
```

Rules:

- `audit_only_tc` records are written only for real audit-only TCs.
- `rejected_tc` records are written only for real rejected TCs.
- `rejected_tc_pl_link` records are written only for real rejected links.
- `abstention_negative` records are written once for clean/no-TC/no-active-PL samples.
- No fake TC or fake link may be created to fill this file.

## 4. Minimal Training Tasks

The student should be trained or evaluated on two simple tasks.

### Task A: Sample-Level Decision

Input:

- compact W1 evidence summary
- retained active TCs
- audit-only/rejected summary

Output:

```json
{
  "decision": "activate|abstain",
  "active_pls": [],
  "reason": ""
}
```

Use:

- `student_train_structured_v13.jsonl`
- `student_train_reasoning_light_v13.jsonl`

This is the main 2B task.

### Task B: Boundary Recognition

Input:

- one audit-only TC, rejected TC, rejected link, or abstention-negative summary

Output:

```json
{
  "decision": "boundary|reject|not_activate|abstain",
  "reason": ""
}
```

Use:

- `student_train_boundary_v13.jsonl`

This task supports the paper claim that the student learns boundaries rather than only positive labels.

## 5. What Not To Train

Do not train the 2B student to:

- generate open-world W1 evidence from images
- create new TC candidates from scratch
- infer unsupported PLs without teacher traceability
- output full audit ledgers
- imitate long hidden reasoning
- overfit scene keywords such as construction, haze, highway, toll, or far distance

Those are teacher-side or audit-side responsibilities.

## 6. Label Semantics

### 6.1 Positive Activation

Use `activate` only when:

- at least one active TC exists
- the active TC cites valid W1 evidence
- the TC-PL link is accepted
- the PL is present in `active_pls`
- the export tuple is complete

### 6.2 Abstention

Use `abstain` when:

- no TC-eligible evidence exists
- no TC was retained
- no admissible PL survived
- all surviving evidence is audit-only or rejected

Abstention is a valid training target, not missing data.

### 6.3 Boundary

Use `boundary` when:

- a TC exists but is audit-only
- a TC or link is rejected
- evidence is plausible but not strong enough for activation
- a clean or complex scene should not activate any PL

Boundary records should teach conservative behavior.

## 7. Current CSV5 Pilot Findings For Student Data

From `output_v13_evidence_csv5_pilot10`:

- 10 structured student records exist.
- All 10 use `schema_variant="evidence_enhanced"`.
- 5 samples activate PLs.
- 5 samples abstain.
- 20 active TCs exist.
- 23 audit-only TCs exist.
- 2 rejected TCs exist.
- 101 rejected TC-PL links exist.
- 12 export tuples are complete.

Main gap:

```text
student_train_reasoning_light_v13.jsonl is too sparse.
It writes one rationale per sample instead of one per active PL plus abstention/boundary summaries.
```

This weakens the student validation story because a 2B model would not see enough explicit supervision for multi-PL samples or boundary decisions.

## 8. Engineering Upgrade Plan

### Phase 1: Keep The Existing Structured Record

Do not replace `student_train_structured_v13.jsonl`.

Only verify:

- no missing required fields
- `export_tuples` are complete for active PLs
- abstention samples preserve `abstain_reason`
- audit-only/rejected/rejected-link fields are preserved

### Phase 2: Expand Reasoning-Light Records

Modify the exporter so that:

- each active PL gets one rationale record
- each abstention gets one rationale record
- each sample with audit-only/rejected content gets one boundary summary

Expected effect for CSV5 pilot:

- `001_0202_N.jpg` should have at least 4 active-PL rationales, not 1.
- active multi-PL samples should expose every PL decision to the student.
- abstention samples remain compact.

### Phase 3: Add Boundary File

Create `student_train_boundary_v13.jsonl`.

Minimal content:

- one record per audit-only TC
- one record per rejected TC
- one record per rejected TC-PL link, optionally capped if needed for class balance
- one abstention-negative record per abstain sample

For a small 2B model, rejected links may be downsampled during training because they can outnumber positives.

### Phase 4: Add Student Export Audit

The batch audit should check:

- structured file has one record per sample
- reasoning-light has at least one record per active PL
- abstention samples have an abstention rationale
- boundary file has no fake TC or fake link units
- every boundary unit can be traced to an existing audit-only TC, rejected TC, rejected link, or abstention sample

### Phase 5: Add Tiny Training Manifest

Write:

```text
student_train_manifest_v13.json
```

Fields:

```json
{
  "num_samples": 0,
  "num_structured_records": 0,
  "num_reasoning_records": 0,
  "num_boundary_records": 0,
  "num_active_pl_units": 0,
  "num_abstention_units": 0,
  "num_boundary_units": 0,
  "recommended_use": "2B SFT/evaluation auxiliary validation"
}
```

This manifest makes the student experiment auditable without adding unnecessary complexity.

## 9. Evaluation For The 2B Student

Use simple metrics:

- exact match for active PL set
- abstention accuracy
- false activation rate on clean scenes
- missed activation rate on non-clean scenes
- boundary accuracy on audit-only/rejected examples
- rationale citation validity, if rationale includes TC/W1 ids

Do not overclaim. The student experiment is a proof that the teacher export is learnable and boundary-aware.

## 10. Acceptance Criteria

Before using student results in the paper:

- `student_train_structured_v13.jsonl` parses and has complete required fields.
- `student_train_reasoning_light_v13.jsonl` covers every active PL and abstention.
- `student_train_boundary_v13.jsonl` contains only real boundary units.
- no fake TC/link records are created for no-TC samples.
- clean samples provide abstention-negative supervision.
- multi-PL samples provide multi-rationale supervision.
- student evaluation reports false activations and missed activations separately.

Passing these criteria supports the limited paper claim:

```text
The V13 export can be distilled into a small student model that learns fixed-PL activation and abstention boundaries from auditable teacher traces.
```

It does not by itself prove that the student replaces the teacher or performs raw-image SOTIF reasoning.

## 11. Final Qwen-VL Student Format

The deployable student target is a single VLM task:

```text
image -> compact TC-PL trace with evidence
```

Do not split the final deployment target into separate W1 QA, TC QA, and PL QA
unless doing auxiliary ablation. The main SFT JSONL is:

```text
student_qwen_vl_sft_v13.jsonl
```

Each record is a two-turn Qwen-VL style sample:

```json
{
  "schema_version": "student_qwen_vl_sft_v13",
  "id": "sample_id",
  "images": ["local_or_oss_image_path"],
  "messages": [
    {
      "role": "user",
      "content": "<image>\nAnalyze this driving scene and output a compact SOTIF TC-PL trace JSON."
    },
    {
      "role": "assistant",
      "content": "{\"schema_version\":\"student_vlm_tc_pl_compact_v13\",...}"
    }
  ],
  "metadata": {
    "label_source": "assistant_expert_gold",
    "task": "image_to_compact_tc_pl_trace",
    "paper_narrative": "W1-TC-PL evidence graph distillation"
  }
}
```

The assistant content must parse as JSON and contain:

- `decision`
- `evidence`
- `tc`
- `pl`
- `boundary`
- `abstain_reason`
- `short_reason`
- `budget_info`

The compact target is not the full W1 ledger. It is the deployment-oriented
trace that preserves enough evidence for active PL, boundary, and abstention
decisions.

## 12. Alibaba Cloud Training Workflow

Recommended workflow:

1. Put images and JSONL on OSS.
2. Use PAI-DSW as a GPU notebook/dev environment to debug 5-20 samples.
3. Use PAI-DLC for the real LoRA/QLoRA training job.
4. Save checkpoints or LoRA adapters to OSS or NAS.
5. Download outputs locally with OSS console or `ossutil`.
6. Test deployment on Jetson AGX Orin after adapter merge or quantized loading.

PAI-DSW is not Bailian/Model Studio. Bailian is better for API calls and model
service workflows. PAI-DSW/DLC are better for custom VLM SFT.

Recommended scale:

```text
20-100: pipeline sanity only
500-1000: first learnability pilot
3000-5000: paper-scale student experiment
10000+: stronger generalization claim
```

Recommended models:

- Qwen2-VL-2B-Instruct for smallest feasible VLM pilot
- Qwen2.5-VL-3B-Instruct for stronger accuracy on AGX Orin 64GB

Use LoRA first. Use QLoRA or post-training quantization only after the SFT
format and evaluation are stable.
