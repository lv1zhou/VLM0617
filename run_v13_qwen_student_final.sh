#!/usr/bin/env bash
set -euo pipefail

ROOT="${1:-output_v13_server_run}"
CSV="${CSV_PATH:-${ROOT}/downloaded_images/local_images_manifest.csv}"
LIMIT="${LIMIT:-200}"
RUN_AUDIT="${RUN_AUDIT:-1}"
RUN_TRAIN="${RUN_TRAIN:-1}"
RUN_INFER="${RUN_INFER:-1}"

MODEL_ID="${MODEL_ID:-Qwen/Qwen2-VL-2B-Instruct}"
TRAIN_OUT="${TRAIN_OUT:-output_qwen2vl_2b_sotif_lora_4gpu}"
STUDENT_MODE="${STUDENT_MODE:-minimal_v15}"
if [[ -z "${TRAIN_DATA:-}" ]]; then
  if [[ "${STUDENT_MODE}" == "fast_tc_v1" ]]; then
    TRAIN_DATA="${ROOT}/student_dataset/student_qwen_vl_sft_fast_tc_v1.jsonl"
  elif [[ "${STUDENT_MODE}" == "fast_1s_v1" || "${STUDENT_MODE}" == "fast_1s_v2" || "${STUDENT_MODE}" == "fast_1s_v3" || "${STUDENT_MODE}" == "fast_1s_v4" ]]; then
    TRAIN_DATA="${ROOT}/student_dataset/student_qwen_vl_sft_fast_1s_v4.jsonl"
  else
    TRAIN_DATA="${ROOT}/student_dataset/student_qwen_vl_sft_minimal_v15.jsonl"
  fi
fi
if [[ -z "${SWIFT_TRAIN_DATA:-}" ]]; then
  if [[ "${STUDENT_MODE}" == "fast_tc_v1" ]]; then
    SWIFT_TRAIN_DATA="${ROOT}/student_dataset/student_qwen_vl_sft_fast_tc_v1_swift_abs.jsonl"
  elif [[ "${STUDENT_MODE}" == "fast_1s_v1" || "${STUDENT_MODE}" == "fast_1s_v2" || "${STUDENT_MODE}" == "fast_1s_v3" || "${STUDENT_MODE}" == "fast_1s_v4" ]]; then
    SWIFT_TRAIN_DATA="${ROOT}/student_dataset/student_qwen_vl_sft_fast_1s_v4_swift_abs.jsonl"
  else
    SWIFT_TRAIN_DATA="${ROOT}/student_dataset/student_qwen_vl_sft_minimal_v15_swift_abs.jsonl"
  fi
fi
INFER_DATA="${INFER_DATA:-${ROOT}/student_dataset/infer_smoke_5images.jsonl}"
INFER_OUTPUT="${INFER_OUTPUT:-${ROOT}/student_dataset/infer_smoke_5images_outputs.jsonl}"

CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0,1,2,3}"
NPROC_PER_NODE="${NPROC_PER_NODE:-4}"
MAX_PIXELS="${MAX_PIXELS:-1003520}"
if [[ -z "${IMAGE_MAX_TOKEN_NUM:-}" ]]; then
  if [[ "${STUDENT_MODE}" == "fast_1s_v1" || "${STUDENT_MODE}" == "fast_1s_v2" || "${STUDENT_MODE}" == "fast_1s_v3" || "${STUDENT_MODE}" == "fast_1s_v4" || "${STUDENT_MODE}" == "fast_tc_v1" ]]; then
    IMAGE_MAX_TOKEN_NUM="512"
  else
    IMAGE_MAX_TOKEN_NUM="1280"
  fi
fi

TRAIN_TUNER_TYPE="${TRAIN_TUNER_TYPE:-lora}"
TRAIN_QUANT_METHOD="${TRAIN_QUANT_METHOD:-}"
DEEPSPEED_STAGE="${DEEPSPEED_STAGE:-}"
NUM_TRAIN_EPOCHS="${NUM_TRAIN_EPOCHS:-3}"
PER_DEVICE_TRAIN_BATCH_SIZE="${PER_DEVICE_TRAIN_BATCH_SIZE:-1}"
GRADIENT_ACCUMULATION_STEPS="${GRADIENT_ACCUMULATION_STEPS:-8}"
LEARNING_RATE="${LEARNING_RATE:-1e-4}"
SAVE_STEPS="${SAVE_STEPS:-100}"
MAX_LENGTH="${MAX_LENGTH:-2048}"
TRUNCATION_STRATEGY="${TRUNCATION_STRATEGY:-delete}"
if [[ -z "${INFER_MAX_NEW_TOKENS:-}" ]]; then
  if [[ "${STUDENT_MODE}" == "fast_tc_v1" ]]; then
    INFER_MAX_NEW_TOKENS="192"
  elif [[ "${STUDENT_MODE}" == "fast_1s_v1" || "${STUDENT_MODE}" == "fast_1s_v2" || "${STUDENT_MODE}" == "fast_1s_v3" || "${STUDENT_MODE}" == "fast_1s_v4" ]]; then
    INFER_MAX_NEW_TOKENS="96"
  else
    INFER_MAX_NEW_TOKENS="128"
  fi
fi
LORA_RANK="${LORA_RANK:-8}"
LORA_ALPHA="${LORA_ALPHA:-32}"

LOG_DIR="${LOG_DIR:-${ROOT}/_logs}"
mkdir -p "${LOG_DIR}"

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

if ! command -v python >/dev/null 2>&1; then
  echo "[ERROR] python not found"
  exit 3
fi

if [[ "${RUN_AUDIT}" == "1" ]]; then
  echo "[1/4] Refresh audit and package student data..."
  RUN_TRAIN=0 RUN_INFER=0 LIMIT="${LIMIT}" bash run_post_200case_workflow.sh "${ROOT}" \
    2>&1 | tee "${LOG_DIR}/audit_refresh.log"
fi

if [[ "${RUN_TRAIN}" == "1" ]]; then
  echo "[2/4] Running 4-GPU Qwen-VL LoRA training..."
  command -v swift >/dev/null 2>&1 || {
    echo "[ERROR] swift not found. Install ms-swift first: pip install -U ms-swift"
    exit 4
  }
  if [[ ! -f "${TRAIN_DATA}" ]]; then
    echo "[ERROR] training dataset not found: ${TRAIN_DATA}"
    exit 5
  fi
  echo "Preparing ms-swift absolute-path training dataset..."
  python - <<PY
import json
from pathlib import Path

src_path = Path("${TRAIN_DATA}")
dst_path = Path("${SWIFT_TRAIN_DATA}")
dataset_dir = src_path.parent
project_root = Path.cwd()

def candidates_for(image_value: str):
    p = Path(image_value)
    values = []
    if p.is_absolute():
        values.append(p)
    else:
        values.append(project_root / p)
        values.append(dataset_dir / p)
        values.append(project_root / "${ROOT}" / "student_dataset" / p)
        values.append(project_root / "${ROOT}" / "downloaded_images" / p.name)
    name = p.name
    if name.endswith(".jpg.jpg"):
        fixed_name = name[:-4]
        for base in [
            dataset_dir / "images",
            project_root / "${ROOT}" / "student_dataset" / "images",
            project_root / "${ROOT}" / "downloaded_images",
        ]:
            values.append(base / fixed_name)
    return values

records = []
missing = []
with src_path.open("r", encoding="utf-8") as f:
    for line_no, line in enumerate(f, start=1):
        if not line.strip():
            continue
        rec = json.loads(line)
        images = rec.get("images") or []
        fixed_images = []
        for image in images:
            image_text = str(image)
            if image_text.startswith(("http://", "https://")):
                fixed_images.append(image_text)
                continue
            resolved = None
            for cand in candidates_for(image_text):
                if cand.exists():
                    resolved = cand.resolve()
                    break
            if resolved is None:
                missing.append({"line": line_no, "id": rec.get("id"), "image": image_text})
                fixed_images.append(image_text)
            else:
                fixed_images.append(str(resolved))
        rec["images"] = fixed_images
        records.append(rec)

if missing:
    print("[ERROR] missing training images after path normalization:")
    for item in missing[:20]:
        print(item)
    print(f"missing_total={len(missing)}")
    raise SystemExit(8)

dst_path.parent.mkdir(parents=True, exist_ok=True)
with dst_path.open("w", encoding="utf-8") as f:
    for rec in records:
        f.write(json.dumps(rec, ensure_ascii=False) + "\\n")
print(f"swift_train_data={dst_path}")
print(f"swift_train_records={len(records)}")
PY

  train_cmd=(
    swift sft
    --model "${MODEL_ID}"
    --dataset "${SWIFT_TRAIN_DATA}"
    --tuner_type "${TRAIN_TUNER_TYPE}"
    --torch_dtype bfloat16
    --max_length "${MAX_LENGTH}"
    --truncation_strategy "${TRUNCATION_STRATEGY}"
    --lora_rank "${LORA_RANK}"
    --lora_alpha "${LORA_ALPHA}"
    --target_modules all-linear
    --num_train_epochs "${NUM_TRAIN_EPOCHS}"
    --per_device_train_batch_size "${PER_DEVICE_TRAIN_BATCH_SIZE}"
    --gradient_accumulation_steps "${GRADIENT_ACCUMULATION_STEPS}"
    --learning_rate "${LEARNING_RATE}"
    --save_steps "${SAVE_STEPS}"
    --output_dir "${TRAIN_OUT}"
  )

  if [[ -n "${DEEPSPEED_STAGE}" ]]; then
    train_cmd+=(--deepspeed "${DEEPSPEED_STAGE}")
  fi

  if [[ -n "${TRAIN_QUANT_METHOD}" ]]; then
    train_cmd+=(--quant_method "${TRAIN_QUANT_METHOD}")
  fi

  CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES}" \
  NPROC_PER_NODE="${NPROC_PER_NODE}" \
  MAX_PIXELS="${MAX_PIXELS}" \
  IMAGE_MAX_TOKEN_NUM="${IMAGE_MAX_TOKEN_NUM}" \
  "${train_cmd[@]}" 2>&1 | tee "${LOG_DIR}/qwen_lora_train.log"
fi

if [[ "${RUN_INFER}" == "1" ]]; then
  echo "[3/4] Building 5-image inference smoke dataset..."
  command -v swift >/dev/null 2>&1 || {
    echo "[ERROR] swift not found. Install ms-swift first: pip install -U ms-swift"
    exit 4
  }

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
    raise SystemExit(6)

if "${STUDENT_MODE}" == "fast_tc_v1":
    prompt = (
        "<image>\\n"
        "Return one TRACE-SOTIF-Fast-TC JSON. Use keys v,tc,ab. Set v=ftc2. "
        "Each tc item is an object with keys peu,text,pl. PEU format is loc|object|cue. "
        "PL codes: 1 object_detection, 2 object_classification, 3 road_structure, 4 vru_observability, 5 visual_quality, 6 traffic_control. "
        "Keep all important supported TC chains, not a fixed number. Hard cap 6. "
        "If no supported PL exists, use tc=[] and ab in 1..3. If any TC is kept, use ab=0. JSON only."
    )
    system_prompt = (
        "TRACE-SOTIF-Fast-TC writes important PEU->TC->PL chains. "
        "Each chain has peu, text, and pl fields. JSON only."
    )
elif "${STUDENT_MODE}" in {"fast_1s_v1", "fast_1s_v2", "fast_1s_v3", "fast_1s_v4"}:
    prompt = (
        "<image>\\n"
        "Return one fast TRACE-SOTIF JSON for this driving image. "
        "Use keys v,peu,tc,pl,ab. Set v=f1d. "
        "pl codes: 0 none, 1 object_detection, 2 object_classification, 3 road_structure, 4 vru_observability, 5 visual_quality, 6 traffic_control. "
        "ab codes: 0 none, 1 clean_scene, 2 weak_evidence, 3 boundary_case. "
        "If supported, write one strongest PEU as loc|object|cue, one short TC text, one nonzero pl code, and ab=0. "
        "If no supported PL exists, use pl=0 and ab in 1..3. JSON only."
    )
    system_prompt = (
        "TRACE-SOTIF-Fast-1S maps a driving image to one compact PEU->TC->PL chain. "
        "PEU=loc|object|cue. TC=short condition from PEU. PL=fixed label. JSON only."
    )
else:
    prompt = (
        "<image>\\n"
        "Build a compact TRACE-SOTIF-Lite perception trace from this driving image. "
        "First write Perceptual Evidence Units (PEUs), then TC perception triggers from PEUs, "
        "then PL links from TCs. "
        "Return exactly one JSON object for schema student_sotif_trace_v15. "
        "Required keys exactly: schema_version, status, peu, tc, pl, abstain_code. "
        "status is a trace status, not a driving action, and must be one of: active, abstain, boundary. "
        "peu objects use only id, loc, obj, cue. "
        "tc objects use only id, q, peu. "
        "pl objects use only key, tc. "
        "Allowed PL keys: PL_object_detection_limitation, PL_object_classification_limitation, "
        "PL_road_structure_limitation, PL_vru_observability_limitation, PL_visual_quality_limitation, "
        "PL_traffic_control_limitation. "
        "Budgets: peu<=6, tc<=8, pl<=6. Include every visually supported active PL. "
        "Every TC must cite existing PEU ids. Every PL must cite existing TC ids. "
        "If no supported PL exists, use status abstain or boundary, pl=[], and a valid abstain_code. "
        "Use short visible evidence cues only. "
        "Do not output any other keys. Do not output keys named decision, action, recommendation, risk, confidence, "
        "score, reason, camera, categories, student, w1, obs, text, or visibility. Do not output driving actions, control advice, "
        "collision prediction, risk scores, or scene recommendations. JSON only."
    )
    system_prompt = (
        "You are TRACE-SOTIF-Lite, a compact SOTIF perception-trace writer for driving images. "
        "Convert visible image evidence into PEUs, TC triggers, and PL links. Output JSON only. Never output driving actions, recommendations, "
        "confidence, risk scores, or collision predictions."
    )
with infer_data.open("w", encoding="utf-8") as f:
    for idx, image_path in enumerate(images, start=1):
        record = {
            "id": f"infer_smoke_{idx:02d}_{Path(image_path).stem}",
            "images": [image_path],
            "messages": [
                {
                    "role": "system",
                    "content": system_prompt,
                },
                {
                    "role": "user",
                    "content": prompt,
                }
            ],
            "metadata": {
                "task": "image_to_trace_sotif_lite_peu_tc_pl_trace",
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
    print("")
    raise SystemExit(0)

candidates = []
for p in root.rglob("adapter_model.safetensors"):
    candidates.append(p.parent)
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
    echo "[ERROR] could not find LoRA adapter or checkpoint under ${TRAIN_OUT}"
    exit 7
  fi
  echo "adapter_dir=${ADAPTER_DIR}"
  rm -f "${INFER_OUTPUT}"

  swift infer \
    --model "${MODEL_ID}" \
    --adapters "${ADAPTER_DIR}" \
    --val_dataset "${INFER_DATA}" \
    --temperature 0 \
    --repetition_penalty 1.15 \
    --max_new_tokens "${INFER_MAX_NEW_TOKENS}" \
    --result_path "${INFER_OUTPUT}" \
    2>&1 | tee "${LOG_DIR}/qwen_infer_smoke.log"
fi

if [[ "${RUN_AUDIT}" == "1" || "${RUN_TRAIN}" == "1" || "${RUN_INFER}" == "1" ]]; then
  echo "[4/4] Done."
fi

echo "Output root: ${ROOT}"
echo "Student dataset: ${ROOT}/student_dataset"
echo "Audit summary: ${ROOT}/v13_evidence_pipeline_audit_summary.md"
echo "Journal consistency: ${ROOT}/v13_journal_consistency_report.md"
echo "Training output: ${TRAIN_OUT}"
echo "Student mode: ${STUDENT_MODE}"
echo "Swift training data: ${SWIFT_TRAIN_DATA}"
echo "Inference output: ${INFER_OUTPUT}"
echo "Inference max new tokens: ${INFER_MAX_NEW_TOKENS}"
echo "Image max token num: ${IMAGE_MAX_TOKEN_NUM}"
