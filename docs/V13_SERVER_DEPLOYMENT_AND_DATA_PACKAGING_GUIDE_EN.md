# V13 Server Deployment and Data Packaging Guide

## Goal

Run the V13 teacher pipeline on local image folders or CSV manifests, then export
teacher JSON, audit JSON, and Qwen-VL-ready student SFT data.

## Supported Inputs

### Local Image Folder

```powershell
python run_v13_evidence_batch_and_audit.py `
  --image-dir "output_v13_server_run\downloaded_images" `
  --output-root output_v13_server_run `
  --limit 20 `
  --timeout 3600
```

The script recursively reads image files with suffixes:

```text
.jpg .jpeg .png .bmp .webp
```

### CSV Manifest

The CSV may contain any of these columns:

```text
url
image_url
image_file
image_path
path
file
local_path
object
```

If a local path column is present, it is preferred over URL.

```powershell
python run_v13_evidence_batch_and_audit.py `
  --csv "input\export_urls_8.csv" `
  --image-root "output_v13_server_run\downloaded_images" `
  --output-root output_v13_server_run `
  --limit 20 `
  --timeout 3600
```

## Required Environment

```powershell
$env:DASHSCOPE_API_KEY="your_key"
$env:ENABLE_V13_OUTPUT="1"
$env:ENABLE_V13_EVIDENCE_PIPELINE="1"
```

`sotif_teacher_V11.py` also supports direct single-image execution:

```powershell
$env:IMAGE_FILE="output_v13_server_run\downloaded_images\sample.jpg"
$env:OUTPUT_DIR="output_single"
python sotif_teacher_V11.py
```

## Important Output Files

Per sample run directory:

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

Batch-level output:

```text
v13_evidence_pipeline_audit_summary.json/md
v13_journal_consistency_report.json/md
student_qwen_vl_sft_minimal_v15.jsonl
student_qwen_vl_sft_v13.jsonl
student_qwen_vl_quality_report_v13.json/md
student_dataset/
```

## Student Dataset Package

The batch audit exports:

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

For production training, all image entries should be local relative paths or
stable OSS paths. URL-only records are allowed for pilot review but are flagged
in `manifest.json`.

To make URL-only images a blocking packaging issue, use:

```powershell
python run_v13_evidence_batch_and_audit.py `
  --image-dir "output_v13_server_run\downloaded_images" `
  --output-root output_v13_server_run `
  --audit-only `
  --require-local-student-images
```

## Resume Failed Runs

Use:

```powershell
python run_v13_evidence_batch_and_audit.py `
  --image-dir "output_v13_server_run\downloaded_images" `
  --output-root output_v13_server_run `
  --limit 20 `
  --timeout 3600 `
  --skip-existing
```

Completed samples with all required V13 files are skipped.

## Deployment Red Lines

- Do not use keyword fallback to activate W1, TC, PL, or abstention.
- Do not force fixed numbers of TCs or PLs.
- Do not fabricate TC/PL/link records.
- Do not treat student export as trained student performance.
- Do not report URL-only datasets as fully reproducible training data.
