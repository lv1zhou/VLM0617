# VLM-0525 Teacher Output Quality Rubric

Date: 2026-06-04

## Why This Document Exists

The previous structural tables are useful for sanity checks, but they do not
answer the central paper question:

> Is the teacher model producing high-quality SOTIF-relevant visual triggering
> conditions and trustworthy TC-PL links?

Counts such as sample number, activation rate, average retained TC count, and
student JSON validity only prove that the pipeline runs. They do not prove that
the teacher output is scientifically useful.

For the paper, the primary evaluation target must be the quality of the teacher
output artifact itself.

## Teacher Output Artifact

The teacher output is not a single label. It is a structured risk-analysis
artifact:

```text
image
-> W1 visual evidence ledger
-> TC candidate and lifecycle decision
-> retained / audit-only / rejected TC partition
-> TC-PL semantic links
-> compact student supervision
```

For teacher-model evaluation, the most important parts are:

1. W1 visual evidence ledger quality;
2. TC quality;
3. TC lifecycle quality;
4. TC-PL mapping quality;
5. sample-level decision quality.

The student target is downstream and should be evaluated separately.

## What Counts As A Good Teacher Output

A good teacher output should satisfy the following properties.

| Dimension | Meaning | Bad Output Example |
|---|---|---|
| Image grounded | The text refers to visible objects, regions, visual states, and scene relations that can be verified in the image. | Mentions a blocked lane or sign that is not visible. |
| SOTIF-trigger valid | The TC is a scenario condition that may trigger perception or planning insufficiency, not an ordinary object description. | "Multiple vehicles are present in the right lane." |
| Mechanism explicit | The output names the visual mechanism: occlusion, low contrast, haze, glare, far distance, visual clutter, ambiguous boundary, etc. | "There is a traffic sign." |
| Risk-chain clear | The TC explains why the visible condition matters for perception or planning. | Describes cones but does not state boundary ambiguity or free-space impact. |
| Specific | The TC contains concrete object, region, visual cue, and affected function. | "Poor visibility affects detection." |
| Salient coverage | Major risk-relevant visual conditions in the image are not missed. | Misses a construction barrier, road sign, or VRU crowd while keeping a minor object. |
| Non-redundant | Similar TCs are merged unless they represent different visual triggers or different risk chains. | Two TCs both say far vehicles are hazy and hard to classify. |
| Traceable | Retained TCs cite W1 evidence that supports the TC. | TC cites unrelated W1 or has no evidence. |
| PL precise | Active PL labels are directly supported by retained TCs. | Global overcast activates VRU observability without TC-level VRU ambiguity. |
| Calibrated lifecycle | Weak or generic candidates become audit-only/rejected, not active training labels. | Ordinary object presence is retained as active TC. |

## Teacher Quality Rubric

Each case should receive a sample-level quality score. Each retained TC and
each accepted TC-PL link should also be reviewed.

### Sample-Level Teacher Artifact Score

Recommended 100-point score:

| Component | Weight | Review Question |
|---|---:|---|
| TC validity | 20 | Are retained TCs genuine SOTIF triggering conditions? |
| Image grounding | 15 | Are retained TCs verifiable in the image? |
| Salient coverage | 20 | Did the teacher capture the main risk-relevant visual conditions? |
| Specificity | 10 | Are object, region, visual cue, and affected function concrete? |
| Non-redundancy | 10 | Are near-duplicate TCs merged or avoided? |
| W1 trace quality | 10 | Do cited W1 items support retained TCs? |
| PL precision | 10 | Are active PL labels directly supported by TCs? |
| Lifecycle calibration | 5 | Are weak/generic candidates placed into audit-only or rejected states? |

Suggested interpretation:

| Score | Interpretation |
|---:|---|
| 90-100 | Paper-grade teacher output |
| 80-89 | Strong, acceptable for scale-up |
| 70-79 | Usable but needs focused prompt or review improvement |
| 60-69 | Risky; likely weak for paper-scale training |
| <60 | Not acceptable for student data generation |

### TC-Level Review Fields

Each retained TC should be reviewed using:

| Field | Values | Meaning |
|---|---|---|
| `tc_valid` | yes / partial / no | Whether this is a SOTIF triggering condition. |
| `image_grounded` | yes / partial / no | Whether the described condition is visible. |
| `presence_only` | yes / no | Whether it is merely object existence. |
| `specificity_score` | 1-5 | Concrete object, location, visual cue, mechanism, affected function. |
| `risk_chain_score` | 1-5 | Visible condition -> insufficiency hypothesis -> affected function. |
| `salience_score` | 1-5 | Importance of this TC relative to the image. |
| `duplicate_of` | TC id or empty | Whether it duplicates another retained TC. |
| `missing_salient_condition` | free text | Major visible risk condition that should have been included. |
| `review_notes` | free text | Reviewer rationale. |

### TC-PL Link Review Fields

Each accepted TC-PL link should be reviewed using:

| Field | Values | Meaning |
|---|---|---|
| `pl_correct` | yes / partial / no | Whether the PL is supported by this TC. |
| `over_broad_pl` | yes / no | Whether the PL is too broad for the TC. |
| `directness_score` | 1-5 | Whether the link is direct, not downstream speculation. |
| `missing_pl` | PL key or empty | Whether a supported PL was missed. |
| `review_notes` | free text | Reviewer rationale. |

## Main Metrics For The Paper

The following metrics should be considered primary:

| Metric | Level | Why It Matters |
|---|---|---|
| Teacher Artifact Score | sample | Directly measures overall teacher output quality. |
| TC Valid Rate | TC | Proves output is not ordinary captioning. |
| Image Grounding Rate | TC | Proves the teacher is image-first. |
| Presence-only Error Rate | TC | Measures weak TC pollution. |
| Salient Condition Recall | sample | Measures whether important visual triggers are missed. |
| Duplicate TC Rate | TC/sample | Measures whether ISO review/merge is useful. |
| PL Precision | TC-PL | Measures whether PL activation is controlled. |
| Over-broad PL Rate | TC-PL | Measures whether the PL stage is too permissive. |
| Abstain Correctness | sample | Measures whether fail-closed cases are real boundaries. |

## Detection Metrics

The paper should report teacher quality as a detection problem, not only as a
generation problem.

### TC Detection

Gold TC:

```text
A human/expert-approved salient SOTIF triggering condition visible in the image.
```

Predicted TC:

```text
A teacher-retained TC or a direct-baseline TC.
```

Reviewers assign each predicted TC:

| Status | Meaning |
|---|---|
| TP | The predicted TC matches a gold TC and is a valid SOTIF triggering condition. |
| FP | The predicted TC is invalid, not image-grounded, presence-only, or has no matching gold TC. |
| partial | The predicted TC partially matches a gold TC but misses an important object, region, mechanism, or affected function. |

False negatives are gold TCs not matched by any TP prediction.

```text
TC Precision = TP_TC / (TP_TC + FP_TC)
TC Recall    = TP_TC / (TP_TC + FN_TC)
TC F1        = 2 * Precision * Recall / (Precision + Recall)
```

For the main table, use strict metrics where `partial` is reported separately.
For appendix analysis, a soft metric may count `partial = 0.5 TP`.

### PL Detection

PL labels are fixed ontology keys, so set-based multi-label metrics can be
computed once gold PL keys are filled:

```text
TP_PL = predicted PL keys ∩ gold PL keys
FP_PL = predicted PL keys - gold PL keys
FN_PL = gold PL keys - predicted PL keys
```

Report:

- PL Micro-Precision;
- PL Micro-Recall;
- PL Micro-F1;
- PL Macro-F1 when enough samples exist for each PL;
- Exact Match;
- Jaccard Similarity.

### TC-PL Link Detection

Gold link:

```text
(gold_tc_id, PL_key)
```

Predicted link:

```text
(pred_tc_id, PL_key)
```

A predicted link is TP only when:

1. the predicted TC matches the gold TC; and
2. the PL key is directly supported by that TC.

Report:

```text
Link Precision = TP_link / (TP_link + FP_link)
Link Recall    = TP_link / (TP_link + FN_link)
Link F1        = 2PR / (P + R)
```

The following metrics are secondary sanity checks:

| Metric | Role |
|---|---|
| JSON valid rate | Structural sanity only. |
| Activation count | Descriptive only. |
| Average retained TC count | Descriptive only. |
| Citation id existence | Trace sanity only. |
| Hard truncation count | Required hygiene check. |
| Student valid rate | Student target hygiene, not teacher quality. |

## Why The Previous Table Was Insufficient

The previous pilot table showed:

- full: 20 / 20 activate;
- 100% student valid;
- 100% citation id existence;
- 0 hard truncation.

These are good engineering signals, but they do not distinguish whether:

- a TC is a real triggering condition or just object presence;
- the teacher missed a salient construction object, traffic sign, or VRU group;
- low contrast was mapped to too many PLs;
- two retained TCs are semantically redundant;
- a PL link is direct or over-broad.

Therefore, that table should not be used as the main quality evidence. It
should only appear as a structural sanity table or appendix table.

## Revised Phase-1 Evaluation Goal

Phase 1 should not primarily ask:

> Did the pipeline run on 50 cases?

It should ask:

> Are the teacher outputs good enough to become paper-grade labels and student
> training targets?

The 50-case Phase-1 audit should produce:

1. Teacher Artifact Score distribution;
2. TC Valid Rate;
3. Image Grounding Rate;
4. Presence-only Error Rate;
5. Salient Condition Recall;
6. Duplicate TC Rate;
7. PL Precision;
8. Over-broad PL Rate;
9. qualitative examples of excellent, borderline, and failed teacher outputs.

## Recommended 50-Case Review Protocol

For each case:

1. View the image.
2. Read W1 evidence ledger only as supporting trace, not as the sole basis.
3. Read retained, audit-only, and rejected TCs.
4. Score retained TCs using the TC-level fields.
5. Check whether any salient visual risk condition was missed.
6. Review each accepted TC-PL link.
7. Assign a sample-level Teacher Artifact Score.

Recommended pass criteria:

| Metric | Target |
|---|---:|
| Mean Teacher Artifact Score | >= 80 |
| TC Valid Rate | >= 85% |
| Image Grounding Rate | >= 85% |
| Presence-only Error Rate | <= 10-15% |
| Salient Condition Recall | >= 80% |
| Duplicate TC Rate | <= 15-20% |
| PL Precision | >= 80% |
| Over-broad PL Rate | <= 15% |

## Paper Narrative After This Correction

The paper should not claim:

> The method works because the JSON is valid and all cases activate.

The paper should claim:

> The method improves teacher output quality by converting image-grounded visual
> evidence into valid SOTIF triggering conditions, controlling PL activation
> through semantic TC-PL review, and producing compact student supervision with
> preserved risk-chain structure.

The structural table remains useful, but only after the quality table proves
that the outputs themselves are meaningful.
