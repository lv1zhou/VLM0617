# SOTIF-VLM

Auditable SOTIF evidence pipeline for autonomous-driving VLM outputs.

The project converts open-world visual evidence into constrained SOTIF
triggering conditions, maps them to a fixed perception-limitation ontology, and
exports compact Qwen-VL student training data.

## VLM-TC-0524 Release Bundle

This snapshot is prepared for a public GitHub release under the `VLM-TC-0524`
name. It contains:

- the teacher-side evidence and TC/PL pipeline
- the compact student export layer
- the Fast-TC student dataset packer
- regression tests and audit utilities
- a one-step shell runner for the 10-case review flow

### Core Files

| File | Role |
| --- | --- |
| `sotif_teacher_V11.py` | Top-level runtime entry. It runs the teacher image pass and then hands off to the V13 evidence pipeline. |
| `sotif_teacher_V13_evidence_pipeline.py` | Core logic for evidence-led TC generation, TC-PL mapping, compact export, and student dataset construction. |
| `run_v13_evidence_batch_and_audit.py` | Batch driver, audit writer, student dataset packager, and Fast-TC validator. |
| `test_v13_evidence_pipeline.py` | Regression suite for the teacher/student export contracts. |
| `tools/evaluate_student_fast_tc_outputs.py` | Validator for the compact Fast-TC JSONL output. |
| `run_v13_10case_one_step.sh` | One-step shell script that runs the full 10-case review pipeline end to end. |
| `run_v13_qwen_student_final.sh` | Downstream ms-swift training and inference entry for the student model. |

### Helper Tools

- `tools/check_teacher_tc_specificity.py`: audits teacher TC text for template-like repetition.
- `tools/direct_qwen2vl_fast_infer.py`: runs direct fast inference with the Qwen2-VL family.
- `tools/evaluate_student_fast_outputs.py`: validates the compact student outputs.
- `tools/evaluate_student_fast_tc_outputs.py`: validates the Fast-TC JSONL format.
- `tools/merge_qwen2vl_lora.py`: merges LoRA weights for release/inference packaging.

### Execution Flow

1. `sotif_teacher_V11.py` reads the image, builds W1 evidence, and calls the V13
   evidence pipeline.
2. `sotif_teacher_V13_evidence_pipeline.py` creates TCs, maps them to PLs, and
   exports both teacher and student artifacts.
3. `run_v13_evidence_batch_and_audit.py` batches the sample runs, writes audit
   summaries, and packages student datasets.
4. `tools/evaluate_student_fast_tc_outputs.py` checks the Fast-TC training set
   for schema validity and truncated text.
5. `run_v13_qwen_student_final.sh` consumes the packaged student dataset for
   ms-swift training and inference.

### One-Step Run

```bash
export DASHSCOPE_API_KEY="your_dashscope_key"
bash run_v13_10case_one_step.sh
```

The shell runner will:

1. run syntax checks and regression tests
2. execute the 10-case teacher pipeline
3. refresh the merged student export layer
4. rebuild audit-only packages
5. validate the Fast-TC student JSONL files

## Current Training Runbook

Use this document as the authoritative student-model training and testing entry:

```text
docs/V13_QWEN_VL_STUDENT_TRAINING_AND_TESTING_FINAL.md
```

It covers the local V13 student dataset, 4-GPU Qwen-VL LoRA training, QLoRA
fallback, fixed 5-image inference smoke testing, and paper-safe evaluation
boundaries.

For a one-command server execution, use:

```text
run_v13_qwen_student_final.sh
```

## Core Narrative

```text
Open W1 evidence
-> constrained TC abstraction
-> fixed PL ontology
-> gated TC-PL activation
-> assistant_expert_gold audit
-> compact student VLM distillation
```

## Main Outputs

Per sample:

```text
v13_evidence_pipeline_result.json
v13_evidence_ledger.json
v13_tc_candidate_pool.json/jsonl
v13_tc_verification_report.json
v13_tc_reliability_gate.json
v13_pl_admissibility.json
v13_tc_pl_links.json
audit_export_v13.jsonl
student_vlm_tc_pl_compact_target_v13.json
student_vlm_tc_pl_compact_sft_v13.jsonl
student_train_manifest_v13.json
```

Batch level:

```text
v13_evidence_pipeline_audit_summary.json/md
v13_journal_consistency_report.json/md
student_qwen_vl_sft_minimal_v15.jsonl
student_qwen_vl_sft_v13.jsonl
student_qwen_vl_quality_report_v13.json/md
student_dataset/
```

## Setup

Python 3.10+ is recommended.

```bash
pip install -r requirements.txt
```

Set your DashScope key in the environment. Do not hard-code it in source code.

```bash
export DASHSCOPE_API_KEY="your_dashscope_key"
```

On PowerShell:

```powershell
$env:DASHSCOPE_API_KEY="your_dashscope_key"
```

## One-Command Server Run

Use this when your CSV contains time-sensitive URLs. The script first downloads
all images to the server, then runs the pipeline from local image paths.

```bash
bash run_v13_server_pipeline.sh input/export_urls_8.csv output_v13_server_run
```

Optional environment variables:

```bash
LIMIT=20
TIMEOUT=3600
DOWNLOAD_DIR=output_v13_server_run/downloaded_images
```

Example:

```bash
LIMIT=20 DOWNLOAD_DIR=output_v13_csv7/downloaded_images bash run_v13_server_pipeline.sh input/export_urls_8.csv output_v13_csv7
```

If you omit the CSV path, the script defaults to the bundled repository copy:

```bash
bash run_v13_server_pipeline.sh
```

That uses `input/export_urls_8.csv`, which is checked into the repo as the
snapshot for this run.

## Step-by-Step Run

### 1. Download CSV URLs

```bash
python tools/download_csv_images.py \
  --csv input/export_urls_8.csv \
  --output-dir output_v13_server_run/downloaded_images \
  --output-csv output_v13_server_run/downloaded_images/local_images_manifest.csv \
  --fail-on-error
```

This creates:

```text
output_v13_server_run/downloaded_images/download_manifest.json
output_v13_server_run/downloaded_images/local_images_manifest.csv
```

### 2. Run Teacher Pipeline From Local Images

```bash
python run_v13_evidence_batch_and_audit.py \
  --csv output_v13_server_run/downloaded_images/local_images_manifest.csv \
  --image-root output_v13_server_run/downloaded_images \
  --output-root output_v13_server_run \
  --limit 20 \
  --timeout 3600 \
  --skip-existing \
  --require-local-student-images
```

This stage means:

1. The CSV URLs are downloaded first, before they expire.
2. The teacher pipeline reads local image paths instead of temporary URLs.
3. Each sample keeps its full V13 output directory.
4. The audit step re-parses the outputs and writes summary reports.
5. The student dataset package is emitted from the audited teacher trace.

### 3. Refresh Audit Only

```bash
python run_v13_evidence_batch_and_audit.py \
  --csv output_v13_server_run/downloaded_images/local_images_manifest.csv \
  --image-root output_v13_server_run/downloaded_images \
  --output-root output_v13_server_run \
  --limit 20 \
  --audit-only \
  --require-local-student-images
```

## Local Image Folder Mode

If images are already in a folder:

```bash
python run_v13_evidence_batch_and_audit.py \
  --image-dir /path/to/images \
  --output-root output_v13_server_run \
  --limit 20 \
  --timeout 3600 \
  --skip-existing \
  --require-local-student-images
```

## Student Dataset

The batch audit writes:

```text
student_dataset/
  images/
  student_qwen_vl_sft_minimal_v15.jsonl
  student_qwen_vl_sft_v13.jsonl
  manifest.json
  split.json
  checksum.json
  quality_report.md
```

The student task is:

```text
image -> compact TRACE-SOTIF-Lite PEU-TC-PL trace
```

This is training-data readiness, not trained student performance.

## New Server Execution Sequence

When you move this repo to a fresh server, use this exact order:

1. Clone the repository.
2. Set `DASHSCOPE_API_KEY`.
3. Install Python 3.10+ dependencies with `pip install -r requirements.txt`.
4. Run `bash run_v13_server_pipeline.sh` to use bundled `input/export_urls_8.csv`.
5. Inspect `output_v13_server_run/downloaded_images/download_manifest.json` for URL download success.
6. Inspect sample run directories under `output_v13_server_run/`.
7. Open `output_v13_server_run/student_dataset/manifest.json`.
8. Open `output_v13_server_run/student_dataset/quality_report.md`.
9. Use `output_v13_server_run/v13_evidence_pipeline_audit_summary.md` and
   `output_v13_server_run/v13_journal_consistency_report.md` for paper-facing review.

Why this order matters:

- The CSV URLs are time-sensitive, so they must be mirrored locally first.
- The teacher pipeline should only see local image paths during the real run.
- Audit and student packaging should happen after the teacher outputs exist.
- The server run is easier to reproduce because the CSV snapshot lives in the repo.

## Red Lines

- No keyword fallback for W1, TC, PL, or abstention.
- No fixed target counts for TCs or PLs.
- No fabricated TC/PL/link records.
- Do not treat student export as trained student model performance.
- For production training, avoid URL-only image references.

## Validation

```bash
python -m py_compile \
  sotif_teacher_V11.py \
  sotif_teacher_V13_evidence_pipeline.py \
  sotif_teacher_V13_challenge_module.py \
  sotif_teacher_V13_tc_pl_mapping.py \
  sotif_teacher_V13_student_export.py \
  test_v13_evidence_pipeline.py \
  run_v13_evidence_batch_and_audit.py

python test_v13_evidence_pipeline.py
```

Expected smoke-test output:

```text
[SUCCESS] V13 evidence pipeline smoke tests passed.
```
