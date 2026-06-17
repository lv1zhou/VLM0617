#!/usr/bin/env bash
set -euo pipefail

ROOT="${ROOT:-${1:-output_v13_server_run}}"
export TRAIN_DATA="${TRAIN_DATA:-${ROOT}/student_dataset/student_qwen_vl_sft_v13.jsonl}"
export RUN_TRAIN="${RUN_TRAIN:-1}"
export RUN_INFER="${RUN_INFER:-1}"

bash run_post_200case_workflow.sh "${ROOT}"
