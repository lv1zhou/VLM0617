#!/usr/bin/env bash
set -euo pipefail

# Run paper-facing V13 SOTIF-VLM ablations on a small 10-case subset.
# This script does not change the default full pipeline. Each ablation is passed
# through --ablation and recorded in v13_ablation_config.json.

: "${DASHSCOPE_API_KEY:?Please export DASHSCOPE_API_KEY before running this script.}"

CSV_PATH="${CSV_PATH:-output_v13_latest_clean_50case_input.csv}"
ROW_INDICES="${ROW_INDICES:-1-10}"
OUTPUT_ROOT="${OUTPUT_ROOT:-output_v13_ablation_10case}"
TIMEOUT_SECONDS="${TIMEOUT_SECONDS:-7200}"
SKIP_EXISTING="${SKIP_EXISTING:-0}"

export QWEN_VL_MODEL="${QWEN_VL_MODEL:-qwen-vl-max}"
export VLM0525_UNIFIED_ONLY="${VLM0525_UNIFIED_ONLY:-1}"
export V13_TC_NUM_SAMPLES="${V13_TC_NUM_SAMPLES:-2}"
export V13_TC_TEMPERATURE="${V13_TC_TEMPERATURE:-0.3}"
export V13_MAPPING_TEMPERATURE="${V13_MAPPING_TEMPERATURE:-0.05}"

MODES=(
  full
  no_iso_review
  no_pl_precision
  student_answer_only
  student_no_salient_overlap
)

for mode in "${MODES[@]}"; do
  echo "[V13 ABLATION] mode=${mode} rows=${ROW_INDICES}"
  extra_args=()
  if [[ "${SKIP_EXISTING}" == "1" || "${SKIP_EXISTING}" == "true" ]]; then
    extra_args+=(--skip-existing)
  fi
  python run_v13_evidence_batch_and_audit.py \
    --csv "${CSV_PATH}" \
    --row-indices "${ROW_INDICES}" \
    --output-root "${OUTPUT_ROOT}/${mode}" \
    --ablation "${mode}" \
    --timeout "${TIMEOUT_SECONDS}" \
    "${extra_args[@]}"
done

python tools/aggregate_v13_ablation_results.py \
  --root "${OUTPUT_ROOT}" \
  --output-dir "${OUTPUT_ROOT}"

echo "[V13 ABLATION] summary: ${OUTPUT_ROOT}/ablation_report.md"
