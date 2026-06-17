# Unified Refactor Audit

Date: 2026-05-28

## Scope

The VLM-0525 flow now exposes one student-data mode:

```text
student_visual_tc_pl_v1
image -> visual_evidence -> TC -> PL
```

The packaged Qwen-VL training file is:

```text
student_dataset/student_qwen_vl_sft_v13.jsonl
```

## Removed From Active Flow

- Alternative student target builders and validators.
- Alternative student evaluator scripts.
- Alternative training-mode branches in the root training entry.
- Historical release bundles generated during earlier iterations.

## Current Validation

Commands run:

```bash
python VLM-0525/test_v13_evidence_pipeline.py
python test_v13_evidence_pipeline.py
python -m py_compile VLM-0525/run_v13_evidence_batch_and_audit.py run_v13_evidence_batch_and_audit.py VLM-0525/sotif_teacher_V13_evidence_pipeline.py sotif_teacher_V13_evidence_pipeline.py
bash -n run_v13_qwen_student_final.sh run_v13_10case_one_step.sh run_post_200case_workflow.sh VLM-0525/run_vlm_0525.sh VLM-0525/run_post_200case_workflow.sh VLM-0525/run_v13_server_pipeline.sh
```

All checks passed.

The latest 10-case audit-only packaging produced:

```text
Records: 10
Image records: 10
Issue distribution: {}
Decision distribution: activate=6, abstain=4
Packaged training files: student_qwen_vl_sft_v13.jsonl only
```

The only remaining references to older dataset filenames are delete-only cleanup
guards in the packager, used to remove stale files from previous output folders.
