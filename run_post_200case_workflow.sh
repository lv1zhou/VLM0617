#!/usr/bin/env bash
set -euo pipefail

ROOT="${1:-output_v13_server_run}"
CSV="${CSV_PATH:-${ROOT}/downloaded_images/local_images_manifest.csv}"
LIMIT="${LIMIT:-200}"
RUN_TRAIN="${RUN_TRAIN:-0}"
RUN_INFER="${RUN_INFER:-0}"
MODEL_ID="${MODEL_ID:-Qwen/Qwen2-VL-2B-Instruct}"
TRAIN_OUT="${TRAIN_OUT:-output_qwen2vl_2b_sotif_lora}"
TRAIN_DATA="${TRAIN_DATA:-${ROOT}/student_dataset/student_qwen_vl_sft_v13.jsonl}"
INFER_DATA="${INFER_DATA:-${ROOT}/student_dataset/infer_smoke_5images.jsonl}"
INFER_OUTPUT="${INFER_OUTPUT:-${ROOT}/student_dataset/infer_smoke_5images_outputs.jsonl}"
MAX_PIXELS="${MAX_PIXELS:-1003520}"
TRAIN_TUNER_TYPE="${TRAIN_TUNER_TYPE:-lora}"
TRAIN_QUANT_METHOD="${TRAIN_QUANT_METHOD:-}"

if [[ -f ".venv/bin/activate" ]]; then
  # shellcheck disable=SC1091
  source ".venv/bin/activate"
fi

if [[ ! -d "${ROOT}" ]]; then
  echo "[ERROR] output root not found: ${ROOT}"
  exit 2
fi

if [[ ! -f "${CSV}" ]]; then
  echo "[ERROR] CSV manifest not found: ${CSV}"
  exit 2
fi

echo "[1/5] Refresh audit over existing 200-case outputs..."
python run_v13_evidence_batch_and_audit.py \
  --csv "${CSV}" \
  --image-root "${ROOT}/downloaded_images" \
  --output-root "${ROOT}" \
  --limit "${LIMIT}" \
  --audit-only \
  --require-local-student-images

echo "[2/5] Summarize batch status..."
python - <<PY
import json
from pathlib import Path

root = Path("${ROOT}")
batch = json.loads((root / "v13_batch_run_manifest.json").read_text(encoding="utf-8"))
failed = [x for x in batch if int(x.get("exit_code", 0)) != 0]
print("batch_total =", len(batch))
print("batch_failed =", len(failed))
print("batch_missing_run_dir =", sum(1 for x in batch if not x.get("run_dir")))
summary_path = root / "v13_evidence_pipeline_audit_summary.json"
if summary_path.exists():
    summary = json.loads(summary_path.read_text(encoding="utf-8"))
    print("audit_issues =", summary.get("issue_count", "n/a"))
    print("audit_blocking_issues =", summary.get("blocking_issue_count", "n/a"))
else:
    print("audit_summary_missing = True")
student_manifest = root / "student_dataset" / "manifest.json"
if student_manifest.exists():
    manifest = json.loads(student_manifest.read_text(encoding="utf-8"))
    print("student_dataset_status =", manifest.get("packaging_status", "unknown"))
    print("student_dataset_records =", manifest.get("num_records", "n/a"))
else:
    print("student_dataset_missing = True")
PY

echo "[3/5] Print the most important report files..."
for f in \
  "${ROOT}/v13_evidence_pipeline_audit_summary.md" \
  "${ROOT}/v13_journal_consistency_report.md" \
  "${ROOT}/student_visual_tc_pl_quality_report.md" \
  "${ROOT}/student_qwen_vl_quality_report_v13.md" \
  "${ROOT}/student_dataset/quality_report.md"
do
  if [[ -f "${f}" ]]; then
    echo "--- ${f} ---"
    sed -n '1,80p' "${f}"
    echo
  else
    echo "--- missing: ${f} ---"
  fi
done

echo "[4/5] Print the training command for the compact Qwen-VL student..."
cat <<EOF
Training input:
  ${TRAIN_DATA}

Recommended first-pass training command:
  swift sft \\
    --model ${MODEL_ID} \\
    --dataset ${TRAIN_DATA} \\
    --tuner_type lora \\
    --torch_dtype bfloat16 \\
    --max_length 2048 \\
    --lora_rank 8 \\
    --lora_alpha 32 \\
    --target_modules all-linear \\
    --num_train_epochs 3 \\
    --per_device_train_batch_size 1 \\
    --gradient_accumulation_steps 8 \\
    --learning_rate 1e-4 \\
    --save_steps 100 \\
    --output_dir ${TRAIN_OUT}

If you prefer QLoRA:
  swift sft \\
    --model ${MODEL_ID} \\
    --dataset ${TRAIN_DATA} \\
    --tuner_type lora \\
    --quant_method bnb \\
    --torch_dtype bfloat16 \\
    --max_length 2048 \\
    --lora_rank 8 \\
    --lora_alpha 32 \\
    --target_modules all-linear \\
    --num_train_epochs 3 \\
    --per_device_train_batch_size 1 \\
    --gradient_accumulation_steps 8 \\
    --learning_rate 1e-4 \\
    --output_dir ${TRAIN_OUT}_qlora

Deployment smoke test after training:
  swift infer \\
    --model ${MODEL_ID} \\
    --adapters <latest_checkpoint_under_${TRAIN_OUT}> \\
    --val_dataset ${INFER_DATA} \\
    --result_path ${INFER_OUTPUT}
EOF

if [[ "${RUN_TRAIN}" == "1" ]]; then
  echo "[5/5] Running training now..."
  command -v swift >/dev/null 2>&1 || {
    echo "[ERROR] swift not found. Install ms-swift first: pip install -U ms-swift"
    exit 3
  }
  export MAX_PIXELS="${MAX_PIXELS}"
  train_cmd=(
    swift sft
    --model "${MODEL_ID}"
    --dataset "${TRAIN_DATA}"
    --tuner_type "${TRAIN_TUNER_TYPE}"
    --torch_dtype bfloat16
    --max_length 2048
    --lora_rank 8
    --lora_alpha 32
    --target_modules all-linear
    --num_train_epochs 3
    --per_device_train_batch_size 1
    --gradient_accumulation_steps 8
    --learning_rate 1e-4
    --save_steps 100
    --output_dir "${TRAIN_OUT}"
  )
  if [[ -n "${TRAIN_QUANT_METHOD}" ]]; then
    train_cmd+=(--quant_method "${TRAIN_QUANT_METHOD}")
  fi
  "${train_cmd[@]}"
fi

if [[ "${RUN_INFER}" == "1" ]]; then
  echo "[5/5] Running inference smoke test now..."
  command -v swift >/dev/null 2>&1 || {
    echo "[ERROR] swift not found. Install ms-swift first: pip install -U ms-swift"
    exit 3
  }
  export MAX_PIXELS="${MAX_PIXELS}"
  mkdir -p "$(dirname "${INFER_DATA}")"
  python - <<PY
import json
from pathlib import Path

infer_data = Path("${INFER_DATA}")
images = [
    "/home/zhouhang/SOTIF-VLM/output_v13_server_run/downloaded_images/00495_0496_Y.jpg",
    "/home/zhouhang/SOTIF-VLM/output_v13_server_run/downloaded_images/00496_0497_Y.jpg",
    "/home/zhouhang/SOTIF-VLM/output_v13_server_run/downloaded_images/00497_0498_Y.jpg",
    "/home/zhouhang/SOTIF-VLM/output_v13_server_run/downloaded_images/00499_0500_Y.jpg",
    "/home/zhouhang/SOTIF-VLM/output_v13_server_run/downloaded_images/00500_0501_Y.jpg",
]
missing = [p for p in images if not Path(p).is_file()]
if missing:
    print("[ERROR] inference smoke images missing:")
    for p in missing:
        print("  " + p)
    raise SystemExit(4)

prompt = (
    "<image>\\n"
    "TC means Trigger Condition: a visible condition in the image that may limit perception. "
    "PL means Perception Limitation: the perception capability limited by one or more TCs. "
    "From the driving image, output one compact JSON trace: visual_evidence -> tc -> pl. "
    "Use only visible evidence. Required schema_version is student_visual_tc_pl_v1. "
    "Required keys exactly: schema_version, decision, visual_evidence, tc, pl, abstain_reason. "
    "visual_evidence objects use only id, loc, obj, state, cue, supports. "
    "tc objects use only id, evidence, text, question. pl objects use only key, tc. "
    "If no supported TC exists, set decision=abstain, tc=[], pl=[]. "
    "Do not infer actions, collision risk, or control advice. JSON only."
)
with infer_data.open("w", encoding="utf-8") as f:
    for idx, image_path in enumerate(images, start=1):
        record = {
            "id": f"infer_smoke_{idx:02d}_{Path(image_path).stem}",
            "images": [image_path],
            "messages": [
                {
                    "role": "user",
                    "content": prompt,
                }
            ],
            "metadata": {
                "task": "image_to_visual_evidence_tc_pl_trace",
                "source": "fixed_server_smoke_images",
                "label_source": "inference_only_no_gold",
            },
        }
        f.write(json.dumps(record, ensure_ascii=False) + "\\n")
print(f"infer_data={infer_data}")
print(f"infer_records={len(images)}")
PY
  ADAPTER_DIR="$(python - <<PY
from pathlib import Path

root = Path("${TRAIN_OUT}")
if not root.exists():
    raise SystemExit(1)
candidates = []
for p in root.rglob("adapter_model.safetensors"):
    candidates.append(p.parent)
if not candidates:
    for p in root.rglob("checkpoint-*"):
        if p.is_dir():
            candidates.append(p)
if not candidates:
    print("")
else:
    candidates = sorted(candidates, key=lambda p: p.stat().st_mtime, reverse=True)
    print(candidates[0])
PY
)"
  if [[ -z "${ADAPTER_DIR}" ]]; then
    echo "[ERROR] could not find latest LoRA adapter under ${TRAIN_OUT}"
    exit 5
  fi
  echo "adapter_dir=${ADAPTER_DIR}"
  swift infer \
    --model "${MODEL_ID}" \
    --adapters "${ADAPTER_DIR}" \
    --val_dataset "${INFER_DATA}" \
    --temperature 0 \
    --max_new_tokens 512 \
    --result_path "${INFER_OUTPUT}"
  echo "infer_output=${INFER_OUTPUT}"
fi

echo "[DONE] Post-200-case workflow finished."
