#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
DEFAULT_CSV="${SCRIPT_DIR}/input/export_urls_8.csv"
CSV_PATH="${1:-${DEFAULT_CSV}}"
OUTPUT_ROOT="${2:-${SCRIPT_DIR}/output_v13_server_run}"
LIMIT="${LIMIT:-}"
TIMEOUT="${TIMEOUT:-3600}"
DOWNLOAD_DIR="${DOWNLOAD_DIR:-${OUTPUT_ROOT}/downloaded_images}"
export QWEN_VL_MODEL="${QWEN_VL_MODEL:-qwen-vl-max}"
export VLM0525_UNIFIED_ONLY="${VLM0525_UNIFIED_ONLY:-1}"

if [[ ! -f "${CSV_PATH}" ]]; then
  echo "Usage: bash run_v13_server_pipeline.sh [csv_path] [output_root]"
  echo ""
  echo "Default csv_path: input/export_urls_8.csv"
  echo "Current csv_path does not exist: ${CSV_PATH}"
  echo ""
  echo "Environment:"
  echo "  DASHSCOPE_API_KEY=..."
  echo "  QWEN_VL_MODEL=qwen-vl-max"
  echo "  LIMIT=20"
  echo "  TIMEOUT=3600"
  echo "  DOWNLOAD_DIR=<output_root>/downloaded_images"
  exit 2
fi

if [[ -z "${DASHSCOPE_API_KEY:-}" ]]; then
  echo "[ERROR] DASHSCOPE_API_KEY is not set."
  exit 2
fi

mkdir -p "${DOWNLOAD_DIR}"

echo "[1/4] Downloading CSV images to local server folder..."
DOWNLOAD_ARGS=(
  --csv "${CSV_PATH}" \
  --output-dir "${DOWNLOAD_DIR}" \
  --output-csv "${DOWNLOAD_DIR}/local_images_manifest.csv" \
  --fail-on-error
)
if [[ -n "${LIMIT}" ]]; then
  DOWNLOAD_ARGS+=(--limit "${LIMIT}")
fi
python tools/download_csv_images.py "${DOWNLOAD_ARGS[@]}"

echo "[2/4] Running V13 teacher pipeline from local image paths..."
RUN_ARGS=(
  --csv "${DOWNLOAD_DIR}/local_images_manifest.csv"
  --image-root "${DOWNLOAD_DIR}"
  --output-root "${OUTPUT_ROOT}"
  --timeout "${TIMEOUT}"
  --skip-existing
  --require-local-student-images
)
if [[ -n "${LIMIT}" ]]; then
  RUN_ARGS+=(--limit "${LIMIT}")
fi
python run_v13_evidence_batch_and_audit.py "${RUN_ARGS[@]}"

echo "[3/4] Running audit-only refresh..."
AUDIT_ARGS=(
  --csv "${DOWNLOAD_DIR}/local_images_manifest.csv"
  --image-root "${DOWNLOAD_DIR}"
  --output-root "${OUTPUT_ROOT}"
  --audit-only
  --require-local-student-images
)
if [[ -n "${LIMIT}" ]]; then
  AUDIT_ARGS+=(--limit "${LIMIT}")
fi
python run_v13_evidence_batch_and_audit.py "${AUDIT_ARGS[@]}"

echo "[4/4] Done."
echo "Output root: ${OUTPUT_ROOT}"
echo "Student dataset: ${OUTPUT_ROOT}/student_dataset"
echo "Journal consistency: ${OUTPUT_ROOT}/v13_journal_consistency_report.md"
