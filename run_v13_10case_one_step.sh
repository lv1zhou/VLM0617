#!/usr/bin/env bash
set -euo pipefail

# One-step V13 pipeline runner for the 10-case review set.
# Run from the project root with DASHSCOPE_API_KEY already exported.

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$ROOT_DIR"

if [[ -f ".venv/bin/activate" ]]; then
  # shellcheck disable=SC1091
  source ".venv/bin/activate"
fi

: "${DASHSCOPE_API_KEY:?Please export DASHSCOPE_API_KEY before running this script.}"

CASE_ROOT_PREFIX="${CASE_ROOT_PREFIX:-output_v13_server_run_10case_review}"
export CASE_ROOT_PREFIX
CASE_IDS=(001 002 003 004 005 006 007 008 009 010)

echo "[1/5] Static checks and smoke test"
python -m py_compile \
  sotif_teacher_V11.py \
  sotif_teacher_V13_evidence_pipeline.py \
  run_v13_evidence_batch_and_audit.py \
  test_v13_evidence_pipeline.py
python test_v13_evidence_pipeline.py

echo "[2/5] Run teacher/student pipeline for the 10 cases"
for case_id in "${CASE_IDS[@]}"; do
  case_num=$((10#$case_id))
  output_root="${CASE_ROOT_PREFIX}_${case_id}"
  echo "== Case ${case_id} -> ${output_root} =="
  python run_v13_evidence_batch_and_audit.py \
    --output-root "${output_root}" \
    --row-indices "${case_num}"
done

echo "[3/5] Refresh merged student exports from the latest run results"
python - <<'PY'
import json
import os
from pathlib import Path

from sotif_teacher_V13_evidence_pipeline import (
    _merge_student_structured_for_exports,
    build_student_sampling_manifest_v13,
    build_student_training_manifest_v13,
    build_student_vlm_tc_pl_compact_sft_record_v13,
    build_student_vlm_tc_pl_compact_target_v13,
    export_student_boundary_compact_v13,
    export_student_boundary_v13_enhanced,
    export_student_decision_compact_v13,
    export_student_reasoning_light_v13_enhanced,
    export_student_tc_composition_compact_v13,
    validate_student_vlm_compact_target_v13,
)

case_root_prefix = os.environ.get("CASE_ROOT_PREFIX", "output_v13_server_run_10case_review")
case_roots = [Path(f"{case_root_prefix}_{i:03d}") for i in range(1, 11)]

def write_json(path: Path, obj) -> None:
    path.write_text(json.dumps(obj, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")

def write_jsonl(path: Path, rows) -> None:
    path.write_text("".join(json.dumps(row, ensure_ascii=False) + "\n" for row in rows), encoding="utf-8")

for root in case_roots:
    sample_dirs = [p for p in root.iterdir() if p.is_dir() and p.name[:3].isdigit()]
    if not sample_dirs:
        continue
    sample_dir = sample_dirs[0]
    runs = sorted([p for p in sample_dir.iterdir() if p.is_dir() and p.name.endswith("_strict_run")])
    if not runs:
        continue
    run = runs[-1]
    result_path = run / "v13_evidence_pipeline_result.json"
    if not result_path.exists():
        continue

    result = json.loads(result_path.read_text(encoding="utf-8"))
    raw_student = result.get("student_structured_raw") or result.get("student_structured") or {}
    evidence_ledger = result.get("evidence_ledger") or {}
    sample_id = result.get("sample_id") or sample_dir.name
    image_url = result.get("image_url", "")
    image_file = result.get("image_file", "")

    student_export = _merge_student_structured_for_exports(raw_student)
    reasoning = export_student_reasoning_light_v13_enhanced(
        student_export,
        image_url=image_url,
        image_file=image_file,
        sample_id=sample_id,
    )
    boundary = export_student_boundary_v13_enhanced(
        student_export,
        sample_id=sample_id,
        image_url=image_url,
        image_file=image_file,
    )
    decision = export_student_decision_compact_v13(
        student_export,
        sample_id=sample_id,
        image_url=image_url,
        image_file=image_file,
    )
    boundary_compact = export_student_boundary_compact_v13(boundary)
    tc_composition = export_student_tc_composition_compact_v13(
        student_export,
        sample_id=sample_id,
        image_url=image_url,
        image_file=image_file,
    )
    target = build_student_vlm_tc_pl_compact_target_v13(
        student_export,
        evidence_ledger,
        sample_id=sample_id,
    )
    sft = build_student_vlm_tc_pl_compact_sft_record_v13(
        target,
        sample_id=sample_id,
        image_url=image_url,
        image_file=image_file,
        source_run_dir=str(run),
        label_source="assistant_expert_gold",
    )
    quality = validate_student_vlm_compact_target_v13(target)
    manifest = build_student_training_manifest_v13(
        student_export,
        reasoning,
        boundary,
        boundary_compact,
        tc_composition,
    )
    sampling = build_student_sampling_manifest_v13(student_export, boundary)

    result["student_structured_raw"] = raw_student
    result["student_structured"] = student_export
    result["student_reasoning_light"] = reasoning
    result["student_boundary"] = boundary
    result["student_decision_compact"] = decision
    result["student_boundary_compact"] = boundary_compact
    result["student_tc_composition_compact"] = tc_composition
    result["student_vlm_tc_pl_compact_target"] = target
    result["student_vlm_tc_pl_compact_sft"] = sft
    result["student_vlm_tc_pl_compact_quality"] = quality
    result["student_train_manifest"] = manifest
    result["student_sampling_manifest"] = sampling

    write_json(result_path, result)
    write_json(run / "student_vlm_tc_pl_compact_target_v13.json", target)
    write_json(run / "student_vlm_tc_pl_compact_manifest_v13.json", {
        "schema_version": "student_vlm_tc_pl_compact_manifest_v13",
        "sample_id": sample_id,
        "quality": quality,
        "task": "image_to_compact_tc_pl_trace",
        "label_source": "assistant_expert_gold",
        "budget_policy": "output_length_budget_only_not_label_rule",
    })
    write_jsonl(run / "student_train_structured_v13.jsonl", [student_export])
    write_jsonl(run / "student_train_reasoning_light_v13.jsonl", reasoning)
    write_jsonl(run / "student_train_boundary_v13.jsonl", boundary)
    write_jsonl(run / "student_train_decision_compact_v13.jsonl", [decision])
    write_jsonl(run / "student_train_boundary_compact_v13.jsonl", boundary_compact)
    write_jsonl(run / "student_train_tc_composition_compact_v13.jsonl", tc_composition)
    write_jsonl(run / "student_vlm_tc_pl_compact_sft_v13.jsonl", [sft])
    write_json(run / "student_train_manifest_v13.json", manifest)
    write_json(run / "student_train_sampling_manifest_v13.json", sampling)

    print(f"[refreshed] {root.name} -> {sample_id} | tc={len(target.get('tc', []))} pl={len(target.get('pl', []))}")
PY

echo "[4/5] Rebuild root-level audit packs without new VLM calls"
for case_id in "${CASE_IDS[@]}"; do
  case_num=$((10#$case_id))
  output_root="${CASE_ROOT_PREFIX}_${case_id}"
  python run_v13_evidence_batch_and_audit.py \
    --output-root "${output_root}" \
    --row-indices "${case_num}" \
    --audit-only
done

echo "[5/5] Validate Fast-TC student datasets"
for case_id in "${CASE_IDS[@]}"; do
  output_root="${CASE_ROOT_PREFIX}_${case_id}"
  python tools/evaluate_student_fast_tc_outputs.py \
    "${output_root}/student_dataset/student_qwen_vl_sft_fast_tc_v1.jsonl"
done

echo "[done] V13 10-case pipeline completed."
