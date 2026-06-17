# VLM-0525 Fresh 10-Case v6 Audit

Date: 2026-06-01

Result root:

```text
output_v13_latest_clean_10case_v6
```

## Run Status

The fresh 10-case run completed with real Qwen-VL calls.

- Downloaded images: 10 / 10
- Structural audit issue count: 0
- Required output completeness: 10 / 10 complete
- Student compact target validity: 10 / 10 structurally valid
- Training-eligible student records: 8 / 10
- Student dataset rows: 8

## Aggregate Results

| Metric | Result |
| --- | ---: |
| Activate | 8 |
| Abstain | 2 |
| Abstain reason | `no_generated_tc`: 2 |
| Total W1 evidence | 145 |
| TC-eligible W1 | 85 |
| Generated TC count | 28 |
| Retained TC count | 16 |
| Audit-only TC count | 6 |
| Rejected TC count | 6 |
| Active TC-PL links | 17 |
| Average student compression ratio, all cases | 0.1669 |
| Average student compression ratio, eligible records | 0.0729 |

Active PL distribution:

- `PL_road_structure_limitation`: 7
- `PL_visual_quality_limitation`: 5
- `PL_object_detection_limitation`: 2
- `PL_traffic_control_limitation`: 2
- `PL_object_classification_limitation`: 1

## Case Table

| Case | W1 | Eligible W1 | Generated TC | Retained TC | Active PL | Decision |
| --- | ---: | ---: | ---: | ---: | ---: | --- |
| 001 | 13 | 9 | 4 | 2 | 2 | activate |
| 002 | 14 | 11 | 3 | 2 | 3 | activate |
| 003 | 13 | 6 | 3 | 1 | 1 | activate |
| 004 | 15 | 10 | 0 | 0 | 0 | abstain |
| 005 | 15 | 8 | 4 | 2 | 2 | activate |
| 006 | 16 | 10 | 0 | 0 | 0 | abstain |
| 007 | 15 | 7 | 3 | 2 | 2 | activate |
| 008 | 14 | 9 | 2 | 1 | 1 | activate |
| 009 | 15 | 11 | 4 | 3 | 3 | activate |
| 010 | 15 | 4 | 5 | 3 | 3 | activate |

## Good Signs

The new pipeline is structurally clean:

- no malformed JSON target;
- no `...` or ellipsis truncation in student targets;
- no active legacy `PL_free_space_occupancy_limitation` in student targets;
- no Python teacher-order student rank fallback for positive training records;
- W1 / TC / PL trace files are complete for all cases.

The student `stc6` output is compact enough for Qwen 2B/3B training:

- average `ve`: 1.875
- average `tc`: 1.875
- average `pl`: 2.125
- average eligible compression ratio: 0.0729

## Representative Positive Case

Case `007_00007_Y`:

Teacher retained:

- `TC_01`: A continuous green construction barrier runs along the left roadside, partially obscuring a parked white scooter and the adjacent curb.
- `TC_02`: A white car is parked behind a white scooter on the left roadside, with its front portion obscured by a green construction barrier.

Active PLs:

- `PL_road_structure_limitation`
- `PL_object_detection_limitation`

Student target:

```json
{"v":"stc6","decision":"activate","ve":[{"id":"E1","area":"left_roadside","obj":"green construction barrier; construction barrier; barrier; roadside barrier","cue":"green; metallic; rectangular posts"},{"id":"E2","area":"left_roadside","obj":"white car; car; vehicle; sedan","cue":"white; car; side view"}],"tc":[{"id":"T1","ve":["E1"],"text":"A continuous green construction barrier runs along the left roadside, partially obscuring a parked white scooter and the adjacent curb.","func":["free_space_occupancy","road_structure_boundary"]},{"id":"T2","ve":["E2"],"text":"A white car is parked behind a white scooter on the left roadside, with its front portion obscured by a green construction barrier.","func":["existence_identity","observability"]}],"pl":[{"key":"PL_object_detection_limitation","tc":["T2"]},{"key":"PL_road_structure_limitation","tc":["T1"]}]}
```

This case fits the intended story: concrete visual evidence, image-specific TC,
and compact student trace.

## Issues Found

### 1. Two abstain cases stop at ISO review

Cases `004_00004_N` and `006_00006_N` both have many W1 items and raw TC
candidates, but `iso21448_tc_review` returns no reviewed, audit-only, or
dropped TCs.

This is structurally safe, because no polluted student positive is emitted.
However, it is analytically weak: the audit labels the breakpoint as
`tc_generation_stage`, while the raw candidate files show candidates existed.
The true breakpoint is more precisely the ISO TC review / merge stage.

### 2. Low-contrast / overcast PL mapping remains slightly broad

Case `002` maps global overcast / low contrast to both:

- `PL_visual_quality_limitation`
- `PL_object_classification_limitation`

The visual-quality link is strong. The classification link is plausible but
still broad because the TC itself does not name a concrete object whose
classification is directly impaired.

Case `009` maps overcast lighting to traffic-control limitation through a
visible distant traffic signal. This is more defensible than case `002`, but it
still depends on the LLM inferring the distant signal effect from global
lighting.

### 3. One TC is close to object-presence description

Case `010` keeps:

> A red traffic signal is illuminated overhead at a distance ahead, mounted on a horizontal pole.

The mapping rationale adds distance and haze, but the TC text itself mainly
states object presence. The text should explicitly encode the trigger-condition
aspect, such as small/distant signal state under low contrast, without becoming
a PL consequence sentence.

### 4. Teacher TC chain still contains a deprecated PL candidate key

Several teacher `sotif_chain.pl_candidates` include:

```text
PL_free_space_occupancy_limitation
```

This key does not appear in active student targets or active PL exports, but it
does appear in teacher metadata. For a clean paper artifact, the TC review
schema should either remove `pl_candidates` or validate it against the fixed PL
ontology.

### 5. One student TC contains garbled plate text

Case `008` student target contains:

```text
ÕãAD12353
```

This is likely an OCR/encoding artifact for a license plate. It is not a
semantic failure, but exact plate text is unnecessary for SOTIF TC learning and
may pollute small-model training.

## Current Judgment

The pipeline is now suitable for a 50-case pilot, but not yet ideal for
large-scale paper production without one more cleanup pass.

Recommended immediate fixes:

1. Reclassify empty ISO-review output as an explicit review-stage failure, not
   `no_generated_tc`.
2. Tighten the LLM TC-PL prompt so scene-level low contrast cannot activate
   object classification unless a concrete object and direct classification
   ambiguity are named in the TC itself.
3. Tighten TC rewrite prompt so traffic-control TC text includes the visible
   difficulty cue, not only object presence.
4. Remove or validate `sotif_chain.pl_candidates` against the fixed PL
   ontology.
5. In student compression, ask the LLM rank/compression step to omit exact
   license-plate strings unless they are semantically necessary.

## Score After Fresh v6

| Dimension | Score |
| --- | ---: |
| Structural reliability | 9.1 / 10 |
| Red-line compliance | 8.5 / 10 |
| Student data compactness | 8.7 / 10 |
| TC semantic strength | 7.7 / 10 |
| PL precision | 7.6 / 10 |
| Paper pilot readiness | 8.1 / 10 |
| Server-scale readiness | 7.6 / 10 |
