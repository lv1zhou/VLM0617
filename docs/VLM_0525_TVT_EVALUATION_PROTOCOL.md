# VLM-0525 TVT-Level Evaluation Protocol

Date: 2026-06-04

## Purpose

This document defines the paper-level evaluation protocol for the VLM-0525
SOTIF-VLM pipeline. The goal is to move beyond structural validity and prove
that the method can generate image-grounded ISO 21448 / SOTIF triggering
conditions, map them to fixed perception limitation labels, and distill the
teacher trace into compact student VLM supervision.

The evaluation should follow the spirit of recent autonomous-driving MLLM
benchmarks such as DriveSOTIF, DriveLM, LingoQA, and AutoDrive-QA, while adding
metrics that are specific to our W1-TC-PL risk chain.

## Paper Claims

| Claim | Why It Matters | Minimum Convincing Evidence |
|---|---|---|
| C1: Image-first teacher chain | The teacher should discover SOTIF trigger conditions from visual scene evidence, not from templates or keyword rules. | High TC validity, high image grounding, low presence-only error, low duplicate TC rate, and human-audited examples. |
| C2: TC-PL semantic gate | Broad visual trigger discovery should be controlled by a strict LLM semantic mapping to fixed PL ontology labels. | Better PL precision and lower over-broad PL rate than direct VLM one-shot and no-PL-precision ablation. |
| C3: Compact student supervision | A small VLM should learn compact TC-PL reasoning rather than only PL labels. | Student trained on compact TC-PL targets outperforms answer-only and direct one-shot SFT on PL F1, TC validity, and explanation grounding. |
| C4: Deployment-oriented efficiency | The student target must be short enough for Qwen2-VL / Qwen2.5-VL 2B-3B training and inference. | Lower target token length, valid JSON rate, no hard truncation, acceptable latency and memory. |

## Reference Evaluation Logic

DriveSOTIF-style metrics are useful but insufficient alone. They mainly cover
closed-ended VQA accuracy, open-ended VQA score, caption metrics such as BLEU,
METEOR, ROUGE, CIDEr, SPICE, and inference time.

For VLM-0525, the primary evaluation object is not caption quality. It is the
correctness of the risk chain:

```text
image
-> W1 visual evidence ledger
-> ISO 21448-style triggering condition
-> fixed PL semantic activation
-> compact student target
```

Therefore, caption metrics should be reported only as auxiliary indicators.
The main metrics should measure trigger validity, image grounding, PL semantic
precision, traceability, student learnability, and efficiency.

## Metric Family 1: Teacher TC Quality

These metrics are the primary teacher-model evidence. They evaluate whether the
teacher output artifact is scientifically useful, not merely whether the
pipeline produced parseable JSON. Structural metrics such as activation count,
average TC count, and student-valid rate are sanity checks only; they cannot
prove teacher output quality.

| Metric | Definition | Direction |
|---|---|---|
| Teacher Artifact Score | Sample-level 100-point score for TC validity, grounding, salient coverage, specificity, non-redundancy, W1 trace quality, PL precision, and lifecycle calibration. | Higher |
| TC Valid Rate | Fraction of retained TCs judged to satisfy the project definition of an ISO 21448-style triggering condition: a visible scenario condition that may trigger perception or planning insufficiency. | Higher |
| Image Grounding Rate | Fraction of retained TCs whose described object, region, visual state, and trigger mechanism can be verified in the image. | Higher |
| Presence-only Error Rate | Fraction of retained TCs that only describe object existence without an insufficiency trigger mechanism. | Lower |
| Salient TC Recall | Fraction of human-identified salient risk-relevant visual conditions that appear in teacher TCs. | Higher |
| Duplicate TC Rate | Fraction of retained TCs that duplicate another TC's trigger mechanism and evidence without adding a distinct visual condition or PL-relevant function. | Lower |
| W1-TC Trace Validity | Fraction of retained TCs whose cited W1 evidence supports the TC text. | Higher |
| TC Specificity Score | Human or LLM-assisted score from 1 to 5 for object specificity, region specificity, visual mechanism, and SOTIF relevance. | Higher |
| Abstain Correctness | Fraction of abstain cases where no sufficient TC-PL activation should be produced. | Higher |

The quality definition is detailed in
`docs/VLM_0525_TEACHER_OUTPUT_QUALITY_RUBRIC.md`.

### TC Audit Rubric

Each retained TC should be reviewed with the following fields:

| Field | Values |
|---|---|
| `tc_valid` | yes / partial / no |
| `image_grounded` | yes / partial / no |
| `presence_only` | yes / no |
| `duplicate_of` | TC id or empty |
| `salient_condition_missed` | yes / no |
| `specificity_score` | 1-5 |
| `reason` | short reviewer note |

Recommended pilot threshold before scaling:

| Metric | Minimum Target |
|---|---:|
| TC Valid Rate | >= 80% |
| Image Grounding Rate | >= 85% |
| Presence-only Error Rate | <= 15% |
| Duplicate TC Rate | <= 20% |

## Metric Family 2: PL Mapping Quality

These metrics evaluate whether fixed PL labels are activated only when directly
supported by retained TCs.

| Metric | Definition | Direction |
|---|---|---|
| PL Micro-F1 | Multi-label F1 over all PL activations. | Higher |
| PL Macro-F1 | Average F1 across PL classes, useful for rare PL labels. | Higher |
| PL Precision | Fraction of active PL labels that are semantically supported. | Higher |
| PL Recall | Fraction of human-identified PL labels recovered by the system. | Higher |
| Exact Match | Fraction of samples whose active PL set exactly matches the reference. | Higher |
| Jaccard Similarity | Intersection over union between predicted and reference PL sets. | Higher |
| Over-broad PL Rate | Fraction of PL activations judged too broad or only weakly supported by the TC. | Lower |
| TC-PL Directness Score | Score from 1 to 5 for whether each TC directly supports its PL link. | Higher |
| Dropped Active PL | Number of teacher active PLs lost during student compact export. | Lower |

This metric family is central to the paper. The TC stage is allowed to be
recall-oriented and visually broad, but the PL stage must be precision-oriented.
The no-PL-precision ablation should demonstrate that the semantic gate is not a
decorative prompt but a necessary boundary for PL activation.

## Metric Family 3: Student Target Quality

These metrics evaluate the compact training target before any student model is
trained.

| Metric | Definition | Direction |
|---|---|---|
| JSON Valid Rate | Fraction of student targets satisfying the `stc6` schema. | Higher |
| Full Teacher PL Coverage | Fraction of teacher active PL labels preserved in the student target. | Higher |
| TC Skeleton Preservation | Whether compact TC text keeps object, region, visual trigger mechanism, and affected perception function. | Higher |
| Hard Truncation Rate | Fraction of targets containing destructive `...` or broken text truncation. | Must be 0 |
| Average Target Tokens | Average token count of student target. | Lower, subject to quality |
| Compression Ratio | Student target length divided by full teacher trace length. | Lower, subject to quality |
| Student TC Count Distribution | Distribution over 0, 1, 2, 3, or more TCs per sample. | Report |
| Redundant Student TC Rate | Fraction of student TCs that duplicate another student TC. | Lower |

Recommended target for Qwen2-VL / Qwen2.5-VL 2B-3B:

| Constraint | Target |
|---|---:|
| Student TC budget | usually 1-3, allow more only when necessary |
| Hard truncation | 0 |
| Dropped active PL | 0 |
| JSON valid | >= 99% before SFT |

## Metric Family 4: Student Model Performance

These metrics evaluate the trained student VLM.

### Primary Student Task

```text
image -> compact TC-PL trace
```

The student should output compact JSON with:

- decision: activate / abstain
- compact visual evidence
- compact TC list
- active PL labels linked to TC ids

### Student Metrics

| Metric | Definition | Direction |
|---|---|---|
| PL Micro-F1 | Multi-label PL F1 over the test set. | Higher |
| PL Macro-F1 | Class-balanced PL F1. | Higher |
| PL Exact Match | Exact match of active PL set. | Higher |
| Activate/Abstain Accuracy | Correct binary decision. | Higher |
| Activate/Abstain F1 | F1 for activate and abstain decisions. | Higher |
| JSON Valid Rate | Valid parseable output. | Higher |
| TC Valid Rate | Student-generated TC satisfies SOTIF trigger definition. | Higher |
| TC Image Grounding Rate | Student TC is visually grounded. | Higher |
| TC-PL Support Rate | Student PL labels are supported by student TCs. | Higher |
| Output Token Length | Average generated tokens per sample. | Lower, subject to quality |
| Latency | Seconds per image. | Lower |
| GPU Memory | Peak memory. | Lower |

Caption metrics such as BLEU, METEOR, ROUGE, CIDEr, and SPICE may be reported
for comparability with DriveSOTIF-style work, but they should not be the main
claims because SOTIF TC-PL reasoning is not ordinary image captioning.

## Main Baselines and Ablations

| System | Role | Main Question |
|---|---|---|
| Direct VLM One-shot | Strong baseline | Can a VLM directly output TC/PL without staged W1-TC-PL reasoning? |
| Full VLM-0525 | Main method | Does the full image-first teacher + semantic PL gate + compact student target work? |
| w/o ISO TC Review/Merge | Teacher ablation | Does ISO-style review reduce duplicate or weak TC pressure? |
| w/o PL Precision Gate | PL ablation | Does the semantic precision gate prevent over-broad PL activations? |
| Student Answer-only | Student ablation | Does TC explanation supervision improve student behavior beyond PL labels? |
| Student Direct One-shot SFT | Student baseline | Does direct teacher output produce weaker student learning than compact TC-PL traces? |

Optional appendix ablations:

- w/o salient-overlap student retention
- different TC budgets: 1, 2, 3, 4
- Qwen2-VL-2B vs Qwen2.5-VL-3B
- FP16 vs INT4 inference

## Paper Tables

### Table 1: Teacher Output Quality and PL Mapping

| Method | Artifact Score | TC Precision | TC Recall | TC F1 | Salient Recall | PL Micro-F1 | Link F1 | Over-broad PL |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Direct VLM One-shot |  |  |  |  |  |  |  |  |
| w/o ISO TC Review |  |  |  |  |  |  |  |  |
| w/o PL Precision |  |  |  |  |  |  |  |  |
| Ours Full |  |  |  |  |  |  |  |  |

This is the main paper table for teacher quality. A separate structural table
may report sample count, activation rate, average TC count, citation id
existence, and JSON validity, but that table should be treated as engineering
hygiene rather than quality evidence.

The precision/recall/F1 metrics require a gold reference sheet. TC matching is
reviewer-provided and should not be inferred from Python string similarity. PL
metrics are set-based because PL keys are fixed ontology labels.

### Table 2: Student Model Performance

| Training Data | PL Micro-F1 | PL Macro-F1 | Exact Match | TC Valid | Grounding | JSON Valid | Latency |
|---|---:|---:|---:|---:|---:|---:|---:|
| Base Qwen-VL |  |  |  |  |  |  |  |
| Direct One-shot SFT |  |  |  |  |  |  |  |
| Answer-only SFT |  |  |  |  |  |  |  |
| Ours Compact TC-PL SFT |  |  |  |  |  |  |  |

### Table 3: Compact Target Quality

| Target Type | JSON Valid | Dropped PL | Avg TC | Avg Tokens | Compression Ratio | Hard Truncation |
|---|---:|---:|---:|---:|---:|---:|
| Full teacher trace |  |  |  |  |  |  |
| Direct one-shot target |  |  |  |  |  |  |
| Answer-only target |  |  |  |  |  |  |
| Ours compact target |  |  |  |  |  |  |

### Table 4: Efficiency and Deployment

| Model | Params | Precision | Latency | Peak Memory | PL Micro-F1 | TC Valid |
|---|---:|---|---:|---:|---:|---:|
| Teacher VLM API |  |  |  |  |  |  |
| Qwen2-VL-2B | 2B | FP16 / INT4 |  |  |  |  |
| Qwen2.5-VL-3B | 3B | FP16 / INT4 |  |  |  |  |

## Experiment Roadmap

### Phase 1: 50-Case Teacher Audit

Goal:

- Validate metric definitions.
- Check whether the latest full pipeline is ready for scale.
- Identify remaining false abstain, over-broad PL, duplicate TC, and
  presence-only TC issues.

Required outputs:

- teacher audit CSV
- per-case audit markdown
- Table 1 pilot version
- examples for paper qualitative figure

Decision gate:

- TC Valid Rate >= 80%
- Image Grounding Rate >= 85%
- Presence-only Error Rate <= 15%
- PL Precision >= 80%
- Hard truncation = 0

### Phase 2: 200-Case Paper-Scale Teacher Run

Goal:

- Produce stable teacher quality and ablation tables.
- Compare full method against direct VLM, no ISO review, and no PL precision.

Required outputs:

- automatic structural summary
- human-audited subset
- PL distribution
- failure taxonomy
- final teacher ablation table

Decision gate:

- Full method improves PL precision and traceability over direct one-shot.
- Full method has lower duplicate and presence-only error than no ISO review.
- No PL precision ablation shows worse PL precision or more unstable activation.

### Phase 3: Student Dataset Packaging

Goal:

- Export a clean Qwen-VL SFT dataset.

Required outputs:

- `student_dataset/*.jsonl`
- image manifest
- train/val/test split
- checksum report
- target quality report

Decision gate:

- JSON valid >= 99%
- dropped active PL = 0
- hard truncation = 0
- acceptable target token distribution

### Phase 4: Student SFT Pilot

Goal:

- Test whether compact TC-PL supervision improves small VLM learning.

Recommended setup:

- Qwen2-VL-2B-Instruct
- Qwen2.5-VL-3B-Instruct if available
- 500-1000 training cases
- 100-200 held-out test cases

Compared systems:

- base model
- direct one-shot SFT
- answer-only SFT
- ours compact TC-PL SFT

Decision gate:

- Ours improves PL Micro-F1 / Macro-F1 over answer-only.
- Ours improves TC validity / grounding over direct one-shot SFT.
- Output token length and latency remain acceptable.

### Phase 5: Student SFT Scale-Up

Goal:

- Produce final paper-level student results.

Recommended setup:

- 3000-5000 training cases if teacher quality remains stable.
- 3 seeds if compute budget allows.
- report mean and standard deviation for PL F1 and exact match.

## Immediate Next Actions

1. Implement `tools/audit_v13_teacher_quality.py`.
   - Input: full pipeline output directory.
   - Output: TC-level audit CSV and paper metric summary.
   - Must include TC validity, image grounding, presence-only flag, duplicate
     flag, W1-TC trace validity, PL correctness, and over-broad PL flag.

2. Run a 50-case full pipeline teacher audit.
   - Use the latest VLM-0525 flow only.
   - Do not change prompts during the run unless structural failure blocks the
     experiment.
   - Inspect every 10 cases for severe drift.

3. Build the 50-case human audit sheet.
   - At least one expert pass.
   - Prefer a second reviewer on 20% of cases for agreement estimation.

4. Aggregate pilot metrics.
   - Produce Table 1 pilot.
   - Identify whether errors are mostly TC recall, TC precision, PL precision,
     or student compression.

5. If Phase 1 passes, scale to 200 cases.
   - Full + direct one-shot + no ISO review + no PL precision.
   - Keep replay ablations where possible to reduce VLM variance and cost.

6. Prepare student dataset packaging.
   - Export Qwen-VL JSONL.
   - Include image paths, checksums, split metadata, and target quality report.

7. Start student SFT pilot.
   - Compare compact TC-PL against answer-only and direct one-shot SFT.
   - Report both PL prediction metrics and TC explanation metrics.

## References

- DriveSOTIF: https://arxiv.org/abs/2505.07084
- ISO 21448 official standard page: https://www.iso.org/standard/77490.html
- DriveLM: https://arxiv.org/abs/2312.14150
- LingoQA: https://arxiv.org/abs/2312.14115
- AutoDrive-QA: https://arxiv.org/abs/2503.15778
