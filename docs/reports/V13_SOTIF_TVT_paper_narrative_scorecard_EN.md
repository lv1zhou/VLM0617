# V13 SOTIF Evidence Pipeline: Paper Narrative and Scorecard

Version: journal_v2 pilot review  
Date: 2026-05-07

## 1. One-Sentence Paper Narrative

This work proposes an auditable evidence-chain and student-distillation framework for perception insufficiency under automotive SOTIF. It converts open-world visual evidence (W1) into constrained triggering conditions (TCs), activates fixed perception limitation (PL) labels through gated TC-PL links, and distills the resulting evidence graph into a compact VLM training target for edge-deployable student models.

Core pipeline:

```text
Open W1 evidence
-> constrained TC abstraction
-> fixed PL ontology
-> gated TC-PL activation
-> assistant_expert_gold audit
-> compact student VLM distillation
```

## 2. Paper Positioning

This paper should not be framed as a generic VLM scene-description system. It should also avoid claiming that a VLM directly performs safety decision-making. The stronger TVT-style positioning is:

```text
An auditable diagnosis and distillation framework for perception-related SOTIF insufficiencies in autonomous-driving scenes.
```

Compared with DriveSOTIF:

- DriveSOTIF emphasizes MLLM understanding of SOTIF scenes and SOTIF-VQA/caption construction.
- This work emphasizes W1-TC-PL evidence graphs, lifecycle gating, boundary supervision, and compact student VLM distillation.

## 3. Current journal_v2 Pilot Evidence

Experiment directory:

```text
output_v13_closed_loop_csv7_vlm20_journal_v2
```

Current results:

- 20 cases completed end to end.
- 1269 JSON/JSONL files parsed successfully, with 0 parsing errors.
- Structural issue count: 0.
- Journal consistency status: `journal_pilot_ready`.
- Consistency checks: pass=725, warning=1, blocking=0.
- Manual audit: 1088 rows, 0 empty key fields.
- `assistant_expert_gold` is complete.
- Qwen-VL SFT data: 20 records, valid rate=1.0, issues={}.

Active PL coverage:

| PL | Active Count |
|---|---:|
| PL_object_detection_limitation | 12 |
| PL_object_classification_limitation | 13 |
| PL_road_structure_limitation | 17 |
| PL_vru_observability_limitation | 4 |
| PL_visual_quality_limitation | 2 |
| PL_traffic_control_limitation | 2 |

The only warning is:

```text
020_0421_N.jpg / W1_E035 -> primary_in_audit_only_tc
```

Interpretation: this admissible W1 evidence was consumed by a TC, but the TC remained audit-only instead of supporting an active PL. This is not a traceability failure. It supports the boundary-supervision narrative.

## 4. Three Main Contributions

### Contribution 1: Auditable Evidence Graph for SOTIF Perception Insufficiency

The framework structures open-world visual evidence W1 into an evidence ledger with region, entity, mechanism, operational question, confidence, and TC eligibility, then converts it into constrained TCs. This avoids direct VLM risk labeling.

### Contribution 2: TC/PL Lifecycle Gating and Boundary Supervision

The framework preserves retained TCs, audit-only TCs, rejected TCs, rejected TC-PL links, and abstention cases. Weak evidence and failed links are not discarded; they become boundary supervision for the student model.

### Contribution 3: Compact TC-PL Trace Distillation for Edge VLMs

The framework compresses the teacher evidence graph into an `image -> compact TC-PL trace with evidence` target, suitable for Qwen-VL style SFT and later deployment evaluation on devices such as Jetson AGX Orin.

## 5. Positive, Negative, and Boundary Sample Definitions

### Positive Active Samples

A sample is positive for a PL if the PL is active and supported by at least one retained TC and an accepted strong/moderate TC-PL link.

```text
decision = activate
pl != []
```

### Clean Negative Samples

A sample is a clean negative if the W1/TC/PL gates do not provide enough evidence for PL activation.

```text
decision = abstain
abstain_reason = clean_scene
pl = []
```

### Boundary Negative Samples

A boundary negative contains W1 or TC candidates, but the TC is audit-only/rejected, or the TC-PL link is rejected. These samples teach the student model not to over-activate PLs.

### Structural Negative Samples

These are mainly used for later DPO/RLAIF-style preference tuning:

- missing active PL
- wrong PL activation
- TC without W1 citation
- false activation on clean scenes
- invalid JSON output
- hazard/control-advice output

## 6. Claims That Should Not Be Overstated Yet

The current pilot cannot claim:

- completed double-human annotation or kappa agreement
- trained student model performance improvement
- full large-scale PL ontology coverage
- pixel-level grounding
- calibrated evidential uncertainty quantification
- fully ontology-driven reasoning

Safer phrasing:

```text
ontology-inspired TC annotation
LLM-assisted expert pre-annotation
student-supervision ready
journal-pilot-ready evidence chain
```

## 7. Next-Step Plan

### Code and Data Plan

1. Export a standard `student_dataset/` directory containing images, Qwen-VL JSONL, manifest, split, checksum, and quality report.
2. Localize images or mirror them to OSS, with SHA256 checksums.
3. Add human verification protocol files: manual verification protocol, annotation guideline, and agreement template.
4. Extend the consistency report with separate blocking issue, warning, and data coverage gap categories.
5. Add Qwen-VL target token length, PL distribution, decision distribution, and image accessibility checks.

### Student Model Training Plan

```text
Stage 0: 20-100 samples for sanity check
Stage 1: 500-1000 samples for LoRA SFT learnability pilot
Stage 2: boundary-aware SFT
Stage 3: DPO/RLAIF-style preference tuning
Stage 4: Jetson AGX Orin deployment evaluation
```

Recommended models:

- Qwen2-VL-2B-Instruct: smaller and faster for early edge experiments.
- Qwen2.5-VL-3B-Instruct: stronger and recommended for the main student experiment.

Main student task:

```text
image -> compact TC-PL trace with evidence
```

W1 QA, TC QA, and PL QA can be used as auxiliary ablations, but they should not replace the main deployment-oriented task.

## 8. Paper Narrative Scorecard

The scorecard follows a benchmark/evaluation-paper review frame: research gap, construction pipeline, evaluation framework, empirical findings, companion method, quality control, and paper readiness.

| Dimension | Score | Review |
|---|---:|---|
| Research gap clarity | 8.5/10 | The SOTIF + VLM + evidence graph gap is clear and differentiated from DriveSOTIF. The introduction should further emphasize why direct VLM risk labeling is insufficient. |
| Narrative consistency | 9/10 | The W1-TC-PL-student chain is coherent and supported by current code outputs. |
| Construction pipeline | 8.5/10 | W1 ledger, TC lifecycle, PL gate, audit, and student export are complete. Student dataset packaging and image checksums still need to be finalized. |
| Evaluation framework | 7.5/10 | Structural audit and journal consistency are strong. Main experiments, ablations, negative controls, and human verification protocol still need work. |
| Empirical findings | 6.5/10 | The 20-case pilot is strong but too small for main paper claims. |
| Quality control | 8/10 | assistant_expert_gold, manual audit, and consistency checker are complete. Human verification and agreement are still needed. |
| Student model plan | 7.5/10 | The data format and training plan are reasonable. Actual SFT/DPO results are still missing. |
| TVT paper readiness | 7/10 | The method and pilot are promising. Submission readiness requires larger-scale experiments, ablations, human verification, and student model results. |

Overall scores:

```text
Current paper narrative: 8.0 / 10
Current submission readiness: 7.0 / 10
Current pilot deliverability: 8.8 / 10
```

## 9. Key Judgment

The current narrative is valid and stronger than a simple ?teacher LLM generates labels for a student model? story. The next stage should not focus on adding more modules. It should focus on:

1. scaling stratified data
2. packaging Qwen-VL training data
3. running SFT and answer-only ablations
4. adding DPO/RLAIF-style preference tuning if SFT is stable
5. adding human verification and agreement
6. adding clean/corruption/text-only/boundary negative controls

If these are completed, the project can mature into a TVT-style full paper.

## 10. References

- DriveSOTIF: https://arxiv.org/abs/2505.07084
- DriveLM: https://arxiv.org/abs/2312.14150
- DriveBench: https://arxiv.org/abs/2501.04003
- ReasonDrive: https://arxiv.org/abs/2504.10757
- Ontology-based TC identification: https://arxiv.org/abs/2210.08724
- ms-swift: https://github.com/modelscope/ms-swift
- Qwen training docs: https://qwen.readthedocs.io/en/v2.5/training/SFT/ms_swift.html
