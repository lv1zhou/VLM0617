# V13 SOTIF Evidence Pipeline: Experiment and Methodology Upgrade Guide

## 0. Source of Methodological Guidance

This guide adapts the `benchmark-paper-template` skill from HKUSTDial/Supervisor-Skills to our V13 SOTIF evidence pipeline. The relevant skill frames a benchmark/evaluation paper around five reviewer-facing pillars:

1. Research gap.
2. Construction pipeline.
3. Evaluation framework.
4. Empirical findings.
5. Optional companion method.

Relevant references:

- Supervisor-Skills benchmark skill: https://raw.githubusercontent.com/HKUSTDial/Supervisor-Skills/main/plugins/phd-research/skills/benchmark-paper-template/SKILL.md
- Benchmark design goals and taxonomy: https://raw.githubusercontent.com/HKUSTDial/Supervisor-Skills/main/plugins/phd-research/skills/benchmark-paper-template/references/benchmark-design.md
- Construction pipeline and quality control: https://raw.githubusercontent.com/HKUSTDial/Supervisor-Skills/main/plugins/phd-research/skills/benchmark-paper-template/references/construction-pipeline.md
- Experiment and finding design: https://raw.githubusercontent.com/HKUSTDial/Supervisor-Skills/main/plugins/phd-research/skills/benchmark-paper-template/references/experiments.md
- Engineering execution reference, systematic debugging: https://github.com/obra/superpowers/blob/main/skills/systematic-debugging/SKILL.md
- Engineering execution reference, test-driven development: https://github.com/obra/superpowers/blob/main/skills/test-driven-development/SKILL.md

The adaptation principle is:

```text
We are not merely generating more SOTIF labels.
We are building an auditable evaluation and distillation pipeline that measures whether VLMs can move from open-world visual evidence to constrained SOTIF triggering conditions and fixed perception limitation activation.
```

## 1. Paper Narrative: First Principles

The paper should not be narrated as a generic VLM scene-understanding system. Its core claim should be:

```text
Open W1, constrained TC, fixed PL, gated mapping, evidence verification, student learns boundaries.
```

Each system component must support one part of this claim:

| Component | Paper role | Must prove |
|---|---|---|
| W1 evidence ledger | Open-world perception audit layer | Visual claims are preserved with region, entity class, mechanism, relevance, confidence, and TC eligibility |
| TC generator | Evidence-constrained abstraction | TCs are functional perception conditions, not captions, hazards, or control commands |
| TC verifier and reliability gate | Quality boundary | Weak, context-only, duplicated, or unsupported TCs are rejected or audit-only |
| PL semantic mapping gate | Ontology boundary | Retained TCs can only activate fixed PLs through LLM-accepted direct semantic links |
| TC-PL mapper | Relevance boundary | Strong direct links activate PLs; moderate/weak/none links are preserved as audit negatives |
| Student export | Distillation boundary | Student sees positives, abstentions, audit-only cases, rejected links, and traceability graphs |
| Human audit | Scientific validation | Human reviewers can validate W1 grounding, TC validity, TC-PL relevance, PL correctness, and abstention correctness |

The paper must avoid claiming a full Dempster-Shafer implementation. The correct wording is:

```text
An evidence-inspired support/conflict/ignorance reliability gate.
```

## 2. Benchmark-Style Design Goals

Following the Supervisor-Skills benchmark design frame, use G1-G4 as the formal design goals.

| Goal | V13 SOTIF adaptation | Concrete implementation |
|---|---|---|
| G1 Coverage | Cover diverse visual limitation phenomena | Stratify by occlusion, low contrast, haze, far distance, low light, road-structure ambiguity, traffic-control ambiguity, open-world objects |
| G2 Diagnostics | Identify where the pipeline fails | Report per-stage metrics: W1 evidence, TC validity, TC abstraction, TC-PL relevance, PL correctness, abstention correctness |
| G3 Scalability | Enable larger runs without proportional manual effort | Automated structural audit for all samples; manual audit on stratified subset |
| G4 Quality | Make labels reliable | Multi-stage gates, rejected cases, human labels, inter-rater agreement, expert spot-check |

Use a hybrid construction paradigm:

```text
Adaptive Generation + Expert Annotation
```

The VLM generates W1 and TC candidates, deterministic gates enforce structure, and humans validate a subset. This is more appropriate than pure controlled injection because our image scenes are real-world and the target judgment is nuanced.

### 2.1 Engineering Execution Rule: Mechanism First, No Keyword Fallback

All V13 code upgrades must follow a root-cause-first engineering process:

```text
observe failure -> trace stage root cause -> form mechanism-level hypothesis -> add invariant test -> implement minimal mechanism fix -> rerun bounded pilot
```

The pipeline must never use scene-word fallback rules such as:

```text
if haze then audit_only
if cone then road_structure PL
if worker then VRU PL
if far_distance then visual_quality PL
```

These rules are prohibited because they only patch a small number of cases, do not generalize, and weaken the paper claim. Scene words may appear in W1 text, but they cannot directly decide TC retention, PL activation, or abstention. Every decision must be mediated by structured fields:

```text
entity_class
region/locality
operational_question
mechanism
functional_perception_impact
driving_relevance
W1 admissibility
TC lifecycle stage
PL semantic mapping
TC-PL relevance
```

W1 is an evidence hypothesis, not ground truth. The pipeline should not invent reliability or uncertainty scores without calibrated evidence. Instead, each W1 item must be assigned a structural disposition:

```text
admissible:
  specific visual anchor
  driving-critical entity, boundary, traffic control, VRU, or visibility target
  clear operational perception question
  concrete mechanism and locality

audit_only:
  plausible but underspecified visual anchor
  contextual driving relevance
  incomplete mechanism, locality, or operational question

rejected:
  caption-only, background-only, contradictory, unsupported, or not tied to a perception function
```

Acceptance tests must include negative controls proving that:

- A scene word alone cannot activate a PL.
- A scene word alone cannot retain a TC.
- Audit-only or rejected W1 evidence cannot directly activate an active PL.
- A single W1 can support a retained TC only when it is structurally specific, localized, and driving-critical.
- Clean or unsupported samples remain abstention or boundary supervision.

### 2.2 Journal-Grade Closed-Loop Pilot Rules

The closed-loop pilot must be deliverable without empty scientific links. A
claim is allowed only when the corresponding artifact exists and the status is
explicitly labeled.

Allowed status labels:

```text
completed
pilot_supported
assistant_expert_gold_complete
protocol_ready
pending_optional_second_human_verification
pending_large_scale_validation
```

The pilot must not use target-count fallback. Stratified sampling may use
assistant expert visual pre-screening to choose informative candidates, but the
system must not force a fixed number of cases per bucket. If a bucket has fewer
usable candidates, the shortage is reported as a data coverage gap.

The following are prohibited in code and reports:

```text
keyword -> W1 admissibility
keyword -> TC retention
keyword -> PL activation
keyword -> abstention
empty human label fields treated as completed audit
student export treated as student performance
inferred ontology annotation treated as full ontology reasoning
```

Assistant expert gold is a full human-style expert audit pass for pilot closure.
It must fill the same functional fields expected from a human review, including
sample-level and PL-level judgments, rationales, verification fields, reviewer
identity, timestamp, and override-ready fields. The source must be declared as
`assistant_expert_gold`, and later human experts may override it without
rerunning the pipeline.

Ontology annotation is a structured explanation of TC abstraction. It may be
`model_explicit`, `partial_explicit`, `inferred`, or `invalid_or_missing`. It
must never bypass W1 admissibility, TC lifecycle, LLM TC-PL semantic mapping, or TC-PL
relevance gates.

## 3. Required Code Upgrades Before Paper-Scale Experiments

The latest 10-case run fixed the TC-PL mapping closure. Five remaining issues should be upgraded before large-scale experiments.

### 3.1 Tighten TC Reliability Gate

Current issue:

- Most retained TCs are only `support_level=medium`.
- Many active TCs cite only one evidence item.
- The gate currently demonstrates traceability but not enough selectivity.

Required change:

- Introduce tiered TC disposition:

```text
retain_primary:
  support_level=high
  cited_evidence_count >= 2
  confidence in {confirmed, probable}
  ignorance_level=low

retain_secondary:
  support_level=medium
  cited_evidence_count >= 1
  confidence in {confirmed, probable}
  ignorance_level in {low, medium}
  PL activation allowed only if link relevance=strong

audit_only:
  confidence=possible
  single evidence support
  context_only driving relevance
  medium ignorance with low self-consistency

reject:
  no valid citation
  nonexistent citation
  PL mention inside TC statement
  hazard/control term
  unsupported mechanism/question
  high conflict or high ignorance
```

Student export should include `tc_activation_tier` so downstream training can distinguish strong from weak positive examples.

Acceptance target for next 20-case pilot:

- At least 10-25% of generated TCs should be `audit_only` or `reject`, unless the batch is unusually clean.
- Active PLs should be supported mostly by `retain_primary` or strong-link `retain_secondary`.

### 3.2 Make Rejected TCs Visible

Current issue:

- `rejected_tcs=0` in the 10-case run.
- This weakens the claim that the system teaches boundaries.

Required change:

- Keep a `tc_candidate_pool` before reliability gating.
- Export every TC candidate with:

```json
{
  "tc_id": "...",
  "tc_statement": "...",
  "candidate_stage": "generated|normalized|verified|retained|audit_only|rejected",
  "failure_reasons": [],
  "cited_w1_evidence": [],
  "verification_record": {},
  "reliability_record": {}
}
```

- Add adversarial/unit test TCs to the smoke test:
  - missing citation
  - fake `W1_E999`
  - TC mentioning `PL_...`
  - TC saying brake/avoid/collision
  - context-only TC
  - duplicated TC

Acceptance target:

- Smoke tests must prove each rejection path.
- Audit export must include positive, audit-only, and rejected TCs when present.

### 3.3 Strengthen TC Deduplication and Abstraction Control

Current issue:

- Near-duplicate TCs still appear.
- Some TCs remain caption-like or overly local.

Required change:

- Build a TC signature using:

```text
normalized_statement_core
affected_operational_question
affected_entity_class
scope
mechanism_set
cited_evidence_set
```

- Collapse duplicates when:
  - same evidence set and same question/entity/scope
  - high lexical similarity after normalizing underscores, hyphens, plurals, and common synonyms
  - one TC differs only by "observability" vs "detection" wording without changing evidence or PL candidate

- Prefer the retained representative with:
  - more cited evidence
  - higher confidence
  - broader but still evidence-supported wording
  - no hazard/control terms

Acceptance target:

- Near-duplicate rate below 5% in a 20-case pilot.
- Manual reviewers should label at least 80% of retained TCs as `valid` or `acceptable`.

### 3.4 Replace Placeholder Export Tuples

Current issue:

- `export_tuples` can contain empty `target`, `scope`, `immediacy`, and `mechanisms`.
- This is acceptable for traceability debugging but weak for student distillation.

Required change:

Build export tuples directly from supporting TC-PL links and TC fields:

```json
{
  "pl_key": "PL_object_detection_limitation",
  "source_tc_ids": ["TC_01"],
  "target": "vehicle|vru|road_structure|traffic_control|obstruction|visibility_field",
  "scope": "front_left|front_center|...",
  "immediacy": "ego_proximal|near_forward|roadside_near|far_ahead|global",
  "mechanisms": ["partial_occlusion"],
  "supporting_w1_evidence": ["W1_E001"],
  "link_roles": ["primary"],
  "mean_relevance": "strong",
  "confidence": 0.0,
  "export_note": "derived_from_tc_pl_links"
}
```

Rules:

- Aggregate one tuple per active PL.
- Merge mechanisms and evidence across supporting strong/moderate links.
- Use primary links first; secondary links can supplement mechanisms/evidence.
- If all fields cannot be filled, mark `export_quality="incomplete"` and send to audit.

Acceptance target:

- No active PL should have an empty export tuple.
- `export_tuples.length == active_pls.length` for non-abstain samples.

### 3.5 Add Manual Visual Audit Protocol

Current issue:

- Current audit is structural only.
- It cannot validate whether W1 evidence and final PLs are visually correct.

Required change:

Use a two-layer evaluation:

1. Automated structural audit for all samples.
2. Human visual audit for a stratified subset.

Manual label schema:

| Dimension | Labels |
|---|---|
| W1 groundedness | correct, partially_correct, hallucinated, unclear |
| TC validity | valid, over_abstracted, unsupported, too_specific, not_a_tc |
| TC abstraction quality | good, acceptable, too_caption_like, too_risk_like, too_vague |
| TC-PL relevance | strong, moderate, weak, none |
| Final PL correctness | correct, partially_correct, wrong, missing_pl, unsupported_pl |
| Abstention correctness | correct_abstain, false_abstain, missed_abstain, not_applicable |

Protocol:

- Two annotators independently audit the same 20-30 pilot samples.
- A third adjudicator resolves disagreements.
- Report Cohen's kappa for binary/nominal labels or weighted kappa for ordinal labels.
- Expert spot-check at least 10% of the full sample set.

Acceptance target:

- W1 groundedness correct/partially_correct >= 85%.
- TC validity valid/acceptable >= 80%.
- TC-PL relevance strong/moderate agreement >= 75%.
- Final PL correctness correct/partially_correct >= 75%.
- False abstain and missed abstain must be explicitly reported.

## 4. Evaluation Taxonomy

Use a Phenomenon Type x Severity Spectrum taxonomy, with an auxiliary Quality dimension.

### 4.1 Phenomenon Types

| Type | Description | Expected PLs |
|---|---|---|
| Occlusion | Partial/full visual blockage | object detection, VRU observability, road structure |
| Low contrast / haze | Poor local/global visual quality | visual quality, traffic control, object detection |
| Far distance / small object | Low-detail distant entities | object detection, traffic control |
| Road structure ambiguity | Lane/free-space/topology uncertainty | road structure |
| Traffic-control ambiguity | Signals/signs/markings unclear | traffic control |
| Open-world object | Unusual construction/object/artifact | object detection, classification, road structure |
| Clean / negative | No eligible TC | abstention |

### 4.2 Severity Levels

Use three levels first:

```text
low: single weak cue, far/low-detail, low urgency
medium: visible degradation with plausible perception impact
high: ego-proximal or critical degradation with direct perception impact
```

After manual audit, calibrate to five levels if needed.

## 5. Research Questions and Experiments

Organize experiments around RQs, not around implementation modules.

### RQ1: Does evidence-constrained TC generation reduce hallucinated or over-risky conditions?

Experiment:

- Compare V11 challenge generation vs V13 evidence-constrained TC generation.

Metrics:

- TC citation validity.
- TC validity.
- Over-abstraction rate.
- Hazard/control leakage rate.
- Duplicate TC rate.

Expected finding:

- V13 should reduce unsupported and risk-like TCs while preserving useful perception limitations.

### RQ2: Does admissibility-gated TC-PL mapping improve PL correctness and auditability?

Experiment:

- Compare:
  - no admissibility gate
  - admissibility gate only
  - admissibility + relevance mapping
  - admissibility + relevance + reliability tiers

Metrics:

- Final PL correctness.
- Unsupported PL rate.
- Missing PL rate.
- Weak/none activation rate.
- Rejected-link traceability.

Expected finding:

- Gated mapping should reduce unsupported PL activation and expose why irrelevant PLs are rejected.

### RQ3: Can the student export teach boundary behavior rather than only positive labels?

Experiment:

- Train/evaluate student variants:
  - positives only
  - positives + abstentions
  - positives + abstentions + rejected links
  - positives + abstentions + audit-only + reliability tiers

Metrics:

- PL activation F1.
- Abstention calibration.
- False activation rate on clean scenes.
- Missing activation rate on non-clean scenes.
- Boundary consistency under near-duplicate scenes.

Expected finding:

- Boundary-rich export should improve abstention and reduce unsupported PL activation.

## 6. Required Tables and Figures

### Table 1: Benchmark/Pipeline Comparison

Compare existing SOTIF/VLM or perception-risk datasets against this pipeline:

| Work | Open-world evidence | TC abstraction | Fixed PL ontology | Gated mapping | Abstention | Human audit |
|---|---|---|---|---|---|---|

### Figure 1: Running Example

Show one image through:

```text
W1 evidence -> evidence ledger -> TC -> admissible PLs -> accepted/rejected links -> student record
```

### Figure 2: Construction Pipeline

Use left-to-right flow:

```text
Source image URLs
  -> W1 VLM perception
  -> evidence ledger
  -> TC candidate generation
  -> verification/reliability gates
  -> admissibility gate
  -> TC-PL relevance mapping
  -> student/audit export
  -> human audit
```

Annotate data counts at every stage.

### Table 2: Dataset Statistics

Report:

- sample count
- clean/non-clean/uncertain
- evidence count
- eligible evidence count
- generated/retained/audit-only/rejected TC count
- accepted/rejected TC-PL links
- active PL distribution
- phenomenon type distribution
- severity distribution

### Table 3: Main Evaluation Results

Rows:

- V11 baseline
- V13 without TC reliability tiers
- V13 with reliability tiers
- V13 with full audit-aware export

Columns:

- W1 groundedness
- TC validity
- TC abstraction
- TC-PL relevance
- final PL correctness
- abstention correctness
- structural pass rate

### Figure 3: Error Taxonomy

Stacked bars:

- hallucinated evidence
- unsupported TC
- over-abstracted TC
- wrong PL
- missing PL
- false abstain
- missed abstain

### Figure 4: Boundary Learning Ablation

Compare student variants by:

- clean false positive rate
- non-clean missed PL rate
- abstention calibration
- PL F1

## 7. Next Implementation Checklist

### Code

- Implement reliability tiers.
- Export all TC candidates and their lifecycle stage.
- Strengthen TC deduplication.
- Derive export tuples from TC-PL links instead of placeholders.
- Add manual-audit-ready sample bundles.
- Add tests for every reject/audit-only path.

### Pilot Run

- Run exactly 20-30 stratified cases:
  - 5 clean/easy
  - 5 occlusion
  - 5 low contrast/haze/far distance
  - 5 road structure
  - 5 traffic control or open-world construction

### Audit

- Automated structural audit on all pilot cases.
- Human visual audit on all pilot cases.
- Compute agreement and label distributions.
- Produce `v13_evidence_pipeline_audit_summary.md/json` with both structural and manual labels.

### Stop/Go Criteria

Proceed to larger experiments only if:

- All JSON/JSONL files parse.
- Active PLs all have supporting strong/moderate TC-PL links.
- No weak/none links activate PLs.
- No context-only TC activates PL.
- Clean scenes mostly abstain.
- Non-clean scenes are not over-abstained.
- Manual TC validity >= 80%.
- Manual final PL correctness >= 75%.

## 8. Recommended Immediate Next Step

Do not run more data yet. First implement the five code upgrades in Section 3, then rerun a fresh 20-case pilot and conduct manual visual audit. The next paper-ready claim should be:

```text
The upgraded V13 pipeline produces auditable SOTIF supervision in which every active PL is traceable to verified W1 evidence through a retained TC and an admissibility-passed relevance link, while clean, unsupported, context-only, and weak cases are preserved as abstention or negative training signals.
```

## 9. Closed-Loop Pilot Consistency Addendum

The pilot audit is judged by narrative-critical consistency, not by forcing a
fixed number of TCs or PLs. The following checks are required before a pilot is
reported as journal-pilot-ready:

- every active PL has an accepted strong/moderate TC-PL link
- every active TC cites W1 evidence
- every active TC has an admissible primary W1
- every compact student target contains all active PLs
- every admissible W1 has a destination
- manual audit rows have no empty key fields
- `assistant_expert_gold` is explicit and complete
- Qwen-VL SFT records are valid two-turn image-to-JSON samples

W1 destinations are:

```text
primary_in_active_tc
supporting_in_active_tc
primary_in_audit_only_tc
primary_in_rejected_tc
supporting_context_only
suppressed_with_reason
```

Audit labels must declare granularity:

```text
sample: whole-image expert conclusion
unit: W1/TC/link conservative review
pl: PL-level activation or non-activation judgment
```

Coverage gaps such as low visual-quality positives are data coverage warnings,
not code failures. They must not be fixed by keyword or target-count fallback.
