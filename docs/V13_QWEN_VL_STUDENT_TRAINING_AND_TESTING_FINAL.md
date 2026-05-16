# V13 Qwen-VL Student Training and Testing Final Runbook

## 0. Purpose

This document is the execution runbook for the V13 student-model experiment.
It defines how to train and test a compact Qwen-VL student model from the
V13 teacher outputs.

The deployable student model uses the minimal V13 student dataset:

```text
output_v13_server_run/student_dataset/student_qwen_vl_sft_minimal_v15.jsonl
```

The target task is:

```text
image -> minimal SOTIF decision with top teacher evidence
```

The student is not trained to reproduce the full teacher pipeline. The full
teacher graph remains an audit artifact. The deployable student is trained to
imitate a short teacher-distilled decision object containing the active PLs,
top retained TCs, core visual evidence, abstention or boundary reason, and one
short explanation.

## 1. Paper Narrative Boundary

The student experiment supports the following limited claim:

```text
The V13 teacher evidence graph can be distilled into a compact VLM student
target that is learnable, boundary-aware, and auditable.
```

It must not be reported as:

```text
The student model replaces the teacher pipeline.
The student model is fully validated for autonomous driving deployment.
The student model proves final SOTIF correctness.
```

The paper-facing chain remains:

```text
Open W1 evidence
-> constrained TC abstraction
-> fixed PL ontology
-> gated TC-PL activation
-> assistant_expert_gold audit
-> compact Qwen-VL student distillation
```

## 2. Red Lines

The training and testing process must obey these rules:

1. Use only the exported student JSONL and localized images.
2. Do not create fake W1, TC, PL, or TC-PL links for training.
3. Do not force a fixed number of W1, TC, or PL outputs.
4. Do not activate missing PLs for class balance.
5. Do not treat assistant expert prefill as double-human validation.
6. Do not report URL-only image paths as reproducible training data.
7. Do not treat a successful training run as proof of deployment readiness.

## 3. Required Inputs

Before training, the teacher pipeline must have produced:

```text
output_v13_server_run/
  student_dataset/
    images/
    student_qwen_vl_sft_minimal_v15.jsonl
    student_qwen_vl_sft_minimal_v15.jsonl
    student_qwen_vl_sft_v13.jsonl
    manifest.json
    split.json
    checksum.json
    quality_report.md
  v13_evidence_pipeline_audit_summary.md
  v13_journal_consistency_report.md
```

The main training file is:

```text
output_v13_server_run/student_dataset/student_qwen_vl_sft_minimal_v15.jsonl
```

Each record should contain:

```json
{
  "schema_version": "student_qwen_vl_sft_minimal_v15",
  "id": "sample_id",
  "images": ["local_or_oss_image_path"],
  "messages": [
    {
      "role": "user",
      "content": "<image>\nOutput a minimal SOTIF perception-limitation decision JSON. Use only visible evidence and teacher-style SOTIF categories. Return JSON only. Do not output driving actions, control advice, collision prediction, or risk scores."
    },
    {
      "role": "assistant",
      "content": "{\"schema_version\":\"student_sotif_trace_v15\",...}"
    }
  ],
  "metadata": {
    "label_source": "assistant_expert_gold",
    "task": "image_to_minimal_sotif_decision"
  }
}
```

The assistant content must parse as JSON and contain:

```text
decision
pl
top_tc
top_evidence
abstain_reason
reason
```

## 4. Required Environment

Use Python 3.10+ and install project dependencies:

```bash
pip install -r requirements.txt
```

Install ms-swift and multi-GPU helpers:

```bash
pip install -U ms-swift
pip install deepspeed
```

Optional, if supported by the server CUDA/PyTorch build:

```bash
pip install flash-attn --no-build-isolation
```

The teacher API key is needed only if running new teacher cases:

```bash
export DASHSCOPE_API_KEY="your_dashscope_key"
```

It is not needed for student training if the student dataset already exists.

## 5. Preflight Checks

Run these before training:

```bash
cd /home/zhouhang/SOTIF-VLM

python -m py_compile \
  sotif_teacher_V11.py \
  sotif_teacher_V13_evidence_pipeline.py \
  sotif_teacher_V13_challenge_module.py \
  sotif_teacher_V13_tc_pl_mapping.py \
  sotif_teacher_V13_student_export.py \
  test_v13_evidence_pipeline.py \
  run_v13_evidence_batch_and_audit.py
```

Refresh the audit and dataset package:

```bash
bash run_post_200case_workflow.sh output_v13_server_run
```

Check these files:

```bash
cat output_v13_server_run/student_dataset/manifest.json
cat output_v13_server_run/student_dataset/quality_report.md
sed -n '1,120p' output_v13_server_run/v13_evidence_pipeline_audit_summary.md
sed -n '1,120p' output_v13_server_run/v13_journal_consistency_report.md
```

Minimum acceptance before training:

```text
student_dataset exists
student_qwen_vl_sft_minimal_v15.jsonl exists
manifest reports local image availability
quality_report has no blocking schema issue
audit summary has no blocking structural issue
```

## 6. Recommended Framework

Use ms-swift for this project.

Rationale:

1. It directly supports Qwen-VL style SFT data.
2. It supports LoRA, QLoRA, DeepSpeed, and multi-GPU execution.
3. It avoids writing a separate Transformers/PEFT training wrapper.
4. It matches the current student data format and Qwen-VL target.

Do not switch to a different framework unless ms-swift cannot load the exported
student JSONL. A framework switch would add engineering risk without improving
the current paper narrative.

## 7. Model Choice

Primary pilot model:

```text
Qwen/Qwen2-VL-2B-Instruct
```

Reason:

1. Small enough for fast LoRA iteration.
2. Suitable for early Jetson AGX Orin feasibility checks after adapter merge or
   quantized deployment.
3. Strong enough for the compact TC-PL trace task.

Optional stronger model:

```text
Qwen/Qwen2.5-VL-3B-Instruct
```

Use the 3B model only after the 2B LoRA pipeline is stable.

## 8. Training Scale

Recommended stages:

```text
20-100 samples: pipeline smoke training only
200 samples: small pilot, useful for debugging but not paper-scale
500-1000 samples: first learnability pilot
3000-5000 samples: paper-scale student experiment
10000+ samples: stronger generalization claim
```

Approximate single-node update steps:

```text
effective_batch = num_gpus * per_device_train_batch_size * gradient_accumulation_steps
update_steps = ceil(num_samples / effective_batch) * num_train_epochs
```

For 4 GPUs, batch size 1 per GPU, accumulation 8, and 3 epochs:

```text
effective_batch = 4 * 1 * 8 = 32
200 samples  -> ceil(200 / 32)  * 3 = 21 update steps
500 samples  -> ceil(500 / 32)  * 3 = 48 update steps
1000 samples -> ceil(1000 / 32) * 3 = 96 update steps
3000 samples -> ceil(3000 / 32) * 3 = 282 update steps
```

This means 200 samples are suitable for smoke training, but not enough for a
strong student-performance claim.

## 9. One-Command Audit, Training, and Smoke Inference

This project includes:

```text
run_post_200case_workflow.sh
```

It performs:

1. audit refresh over existing teacher outputs
2. batch and dataset summary
3. key report printing
4. LoRA training when `RUN_TRAIN=1`
5. fixed 5-image inference smoke test when `RUN_INFER=1`

The fixed inference smoke images are:

```text
/home/zhouhang/SOTIF-VLM/output_v13_server_run/downloaded_images/00495_0496_Y.jpg
/home/zhouhang/SOTIF-VLM/output_v13_server_run/downloaded_images/00496_0497_Y.jpg
/home/zhouhang/SOTIF-VLM/output_v13_server_run/downloaded_images/00497_0498_Y.jpg
/home/zhouhang/SOTIF-VLM/output_v13_server_run/downloaded_images/00499_0500_Y.jpg
/home/zhouhang/SOTIF-VLM/output_v13_server_run/downloaded_images/00500_0501_Y.jpg
```

## 10. 4-GPU LoRA Training Command

Use this for the main pilot:

```bash
cd /home/zhouhang/SOTIF-VLM

CUDA_VISIBLE_DEVICES=0,1,2,3 \
NPROC_PER_NODE=4 \
MAX_PIXELS=1003520 \
LIMIT=200 \
RUN_TRAIN=1 \
RUN_INFER=1 \
TRAIN_OUT=output_qwen2vl_2b_sotif_lora_4gpu \
bash run_post_200case_workflow.sh output_v13_server_run
```

The underlying training command is equivalent to:

```bash
CUDA_VISIBLE_DEVICES=0,1,2,3 \
NPROC_PER_NODE=4 \
MAX_PIXELS=1003520 \
swift sft \
  --model Qwen/Qwen2-VL-2B-Instruct \
  --dataset output_v13_server_run/student_dataset/student_qwen_vl_sft_minimal_v15.jsonl \
  --tuner_type lora \
  --torch_dtype bfloat16 \
  --max_length 2048 \
  --lora_rank 8 \
  --lora_alpha 32 \
  --target_modules all-linear \
  --num_train_epochs 3 \
  --per_device_train_batch_size 1 \
  --gradient_accumulation_steps 8 \
  --learning_rate 1e-4 \
  --save_steps 100 \
  --output_dir output_qwen2vl_2b_sotif_lora_4gpu
```

If the server has memory pressure, use DeepSpeed ZeRO-2 directly:

```bash
CUDA_VISIBLE_DEVICES=0,1,2,3 \
NPROC_PER_NODE=4 \
MAX_PIXELS=1003520 \
swift sft \
  --model Qwen/Qwen2-VL-2B-Instruct \
  --dataset output_v13_server_run/student_dataset/student_qwen_vl_sft_minimal_v15.jsonl \
  --tuner_type lora \
  --deepspeed zero2 \
  --torch_dtype bfloat16 \
  --max_length 2048 \
  --lora_rank 8 \
  --lora_alpha 32 \
  --target_modules all-linear \
  --num_train_epochs 3 \
  --per_device_train_batch_size 1 \
  --gradient_accumulation_steps 8 \
  --learning_rate 1e-4 \
  --save_steps 50 \
  --output_dir output_qwen2vl_2b_sotif_lora_4gpu_zero2
```

Use ZeRO-3 only if ZeRO-2 still runs out of memory.

## 11. QLoRA Fallback

Use QLoRA only when LoRA does not fit or when the goal is a memory-saving
comparison.

```bash
cd /home/zhouhang/SOTIF-VLM

CUDA_VISIBLE_DEVICES=0,1,2,3 \
NPROC_PER_NODE=4 \
MAX_PIXELS=1003520 \
LIMIT=500 \
RUN_TRAIN=1 \
RUN_INFER=1 \
TRAIN_QUANT_METHOD=bnb \
TRAIN_OUT=output_qwen2vl_2b_sotif_qlora_4gpu \
bash run_post_200case_workflow.sh output_v13_server_run
```

Do not use QLoRA as the first paper-facing result unless LoRA is unstable.
LoRA is easier to interpret and debug.

## 12. Inference Smoke Test

After training, run the fixed 5-image smoke test:

```bash
cd /home/zhouhang/SOTIF-VLM

RUN_INFER=1 \
TRAIN_OUT=output_qwen2vl_2b_sotif_lora_4gpu \
bash run_post_200case_workflow.sh output_v13_server_run
```

The script writes:

```text
output_v13_server_run/student_dataset/infer_smoke_5images.jsonl
output_v13_server_run/student_dataset/infer_smoke_5images_outputs.jsonl
```

The smoke test only answers:

```text
Can the trained adapter load and produce compact TC-PL JSON-like outputs on
real local driving images?
```

It does not prove generalization.

## 13. Holdout Testing

For a paper-facing student evaluation, do not evaluate only on the same images
used for training. Use a held-out split from:

```text
output_v13_server_run/student_dataset/split.json
```

Minimum evaluation outputs:

```text
student_eval_predictions.jsonl
student_eval_metrics.json
student_eval_report.md
```

Minimum metrics:

```text
json_parse_rate
schema_valid_rate
decision_accuracy
active_pl_set_exact_match
active_pl_micro_f1
abstain_accuracy
false_activation_rate_on_clean_or_boundary_cases
missed_activation_rate_on_active_cases
boundary_case_accuracy
mean_output_length
invalid_pl_key_count
hazard_or_control_advice_violation_count
```

For the current stage, if the evaluator script is not yet implemented, report
the smoke inference as engineering validation only.

## 14. Positive, Negative, and Boundary Definitions

Positive active sample:

```text
decision = activate
pl is non-empty
active PL is supported by retained TC and accepted TC-PL link
```

Clean negative sample:

```text
decision = abstain
pl is empty
abstain_reason = clean_scene or no_tc_generated
```

Boundary negative sample:

```text
TC or W1 evidence exists, but activation is not allowed because the TC is
audit-only, rejected, unsupported, weakly linked, or outside the fixed PL gate.
```

These definitions are data-derived. They are not keyword rules.

## 15. What To Inspect After Training

Check the adapter directory:

```bash
find output_qwen2vl_2b_sotif_lora_4gpu -name "adapter_model.safetensors" -o -name "checkpoint-*"
```

Check smoke inference output:

```bash
cat output_v13_server_run/student_dataset/infer_smoke_5images_outputs.jsonl
```

Manual review checklist:

```text
output parses as JSON or near-JSON
PL keys are from the fixed PL ontology
no control advice is produced
no collision prediction is produced
evidence is grounded in visible scene content
abstention/boundary outputs remain possible
outputs are compact enough for edge deployment
```

## 16. Deployment Boundary

This runbook does not complete final vehicle deployment.

After LoRA training, deployment requires one of:

```text
adapter-based inference on the target platform
merged adapter checkpoint
quantized merged model
TensorRT-LLM / vLLM / llama.cpp style serving path if supported
```

For Jetson AGX Orin 64GB, the recommended next step is:

```text
Qwen2-VL-2B-Instruct + LoRA adapter smoke inference
then merged/quantized checkpoint latency testing
```

Do not claim on-vehicle real-time readiness until latency, memory, and output
validity are measured on the actual device.

## 17. Final Execution Order

Use this exact sequence for the current 4-GPU server:

```bash
cd /home/zhouhang/SOTIF-VLM

pip install -r requirements.txt
pip install -U ms-swift
pip install deepspeed

bash run_post_200case_workflow.sh output_v13_server_run

CUDA_VISIBLE_DEVICES=0,1,2,3 \
NPROC_PER_NODE=4 \
MAX_PIXELS=1003520 \
LIMIT=200 \
RUN_TRAIN=1 \
RUN_INFER=1 \
TRAIN_OUT=output_qwen2vl_2b_sotif_lora_4gpu \
bash run_post_200case_workflow.sh output_v13_server_run

cat output_v13_server_run/student_dataset/infer_smoke_5images_outputs.jsonl
```

If the 200-sample run is stable, scale to 500 or 1000:

```bash
CUDA_VISIBLE_DEVICES=0,1,2,3 \
NPROC_PER_NODE=4 \
MAX_PIXELS=1003520 \
LIMIT=500 \
RUN_TRAIN=1 \
RUN_INFER=1 \
TRAIN_OUT=output_qwen2vl_2b_sotif_lora_4gpu_500 \
bash run_post_200case_workflow.sh output_v13_server_run
```

## 18. References

- ms-swift command-line parameters:
  https://github.com/modelscope/ms-swift/blob/main/docs/source_en/Instruction/Command-line-parameters.md
- Qwen ms-swift SFT guide:
  https://qwen.readthedocs.io/en/v2.5/training/SFT/ms_swift.html
- V13 student methodology:
  docs/V13_SOTIF_STUDENT_MODEL_TRAINING_GUIDE.md
- V13 server packaging guide:
  docs/V13_SERVER_DEPLOYMENT_AND_DATA_PACKAGING_GUIDE_EN.md
