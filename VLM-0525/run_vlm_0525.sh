#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$SCRIPT_DIR"

if [[ -f ".venv/bin/activate" ]]; then
  # shellcheck disable=SC1091
  source ".venv/bin/activate"
fi

: "${DASHSCOPE_API_KEY:?Please export DASHSCOPE_API_KEY before running this script.}"

CSV_PATH="${CSV_PATH:-${1:-input/export_urls_8.csv}}"
OUTPUT_ROOT="${OUTPUT_ROOT:-${2:-output_v13_server_run}}"
LIMIT="${LIMIT:-}"
TIMEOUT="${TIMEOUT:-3600}"
DOWNLOAD_DIR="${DOWNLOAD_DIR:-${OUTPUT_ROOT}/downloaded_images}"
RUN_TRAIN="${RUN_TRAIN:-0}"
RUN_INFER="${RUN_INFER:-0}"
export QWEN_VL_MODEL="${QWEN_VL_MODEL:-qwen-vl-max}"
export VLM0525_UNIFIED_ONLY="${VLM0525_UNIFIED_ONLY:-1}"

echo "[1/2] Server-side data generation"
bash run_v13_server_pipeline.sh "${CSV_PATH}" "${OUTPUT_ROOT}"

echo "[2/2] Post-run summary and optional downstream commands"
bash run_post_200case_workflow.sh "${OUTPUT_ROOT}"

echo "[done] VLM-0525 server flow completed."
echo "Output root: ${OUTPUT_ROOT}"
