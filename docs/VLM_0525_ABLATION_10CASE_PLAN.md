# VLM-0525 Ablation 10-Case Plan

This plan evaluates four paper-facing ablations without changing the default
full pipeline behavior.

## Ablation Modes

- `full`: current image-first SOTIF-VLM pipeline.
- `no_iso_review`: raw image-first TC candidates bypass ISO21448/SOTIF review.
- `no_pl_precision`: LLM TC-PL mapping keeps the semantic mapping stage and
  structural validation, but removes the explicit prompt-level
  `precision_check` subfield and the validation requirement for it.
- `student_answer_only`: writes an answer-only student baseline target
  `{"v":"ans1","decision":...,"pl":[...]}` in `student_ablation_target.json`.
- `student_no_salient_overlap`: disables salient-overlap TC retention in the
  compact student target, reproducing the old PL-minimal compression behavior.

## Commands

Use the same model and decoding configuration as the full fresh runs.

```bash
export QWEN_VL_MODEL=qwen-vl-max
export VLM0525_UNIFIED_ONLY=1
export V13_TC_NUM_SAMPLES=2
export V13_TC_TEMPERATURE=0.3
export V13_MAPPING_TEMPERATURE=0.05
```

Run each mode:

```bash
python run_v13_evidence_batch_and_audit.py \
  --csv output_v13_latest_clean_50case_input.csv \
  --row-indices 1-10 \
  --output-root output_v13_ablation_10case/full \
  --ablation full \
  --timeout 7200

python run_v13_evidence_batch_and_audit.py \
  --csv output_v13_latest_clean_50case_input.csv \
  --row-indices 1-10 \
  --output-root output_v13_ablation_10case/no_iso_review \
  --ablation no_iso_review \
  --timeout 7200

python run_v13_evidence_batch_and_audit.py \
  --csv output_v13_latest_clean_50case_input.csv \
  --row-indices 1-10 \
  --output-root output_v13_ablation_10case/no_pl_precision \
  --ablation no_pl_precision \
  --timeout 7200

python run_v13_evidence_batch_and_audit.py \
  --csv output_v13_latest_clean_50case_input.csv \
  --row-indices 1-10 \
  --output-root output_v13_ablation_10case/student_answer_only \
  --ablation student_answer_only \
  --timeout 7200

python run_v13_evidence_batch_and_audit.py \
  --csv output_v13_latest_clean_50case_input.csv \
  --row-indices 1-10 \
  --output-root output_v13_ablation_10case/student_no_salient_overlap \
  --ablation student_no_salient_overlap \
  --timeout 7200
```

Aggregate:

```bash
python tools/aggregate_v13_ablation_results.py \
  --root output_v13_ablation_10case \
  --output-dir output_v13_ablation_10case
```

Or run the whole 10-case suite:

```bash
DASHSCOPE_API_KEY=... bash run_v13_ablation_10case.sh
```

## Metrics

Teacher-side:

- generated TC count;
- retained / audit-only / rejected TC count;
- structural issue count;
- generated-but-no-retained count;
- candidate false-negative W1 count.

PL mapping:

- active PL count;
- TC-PL links;
- rejected links;
- precision required flag;
- over-broad PL examples from manual/LLM audit.

Student-side:

- student target validity;
- TC count distribution;
- PL count distribution;
- dropped active PL;
- compression ratio;
- hard truncation count;
- salient TC dropped examples.

## Paper Interpretation

- `no_iso_review` should expose more weak, duplicate, or presence-only TC
  candidates.
- `no_pl_precision` should increase active PL breadth or reduce directness.
- `student_answer_only` should be compact but loses explainable TC grounding.
- `student_no_salient_overlap` should reproduce over-compression cases such as
  dropping cone-curb TC when a barrier TC already covers the same PL.
