# VLM-0525 Paper Narrative Snapshot - 10 Case v5

Date: 2026-06-01

Result root: `output_v13_latest_clean_10case_v5`

## Core Claim

The current VLM-0525 pipeline supports a clean pilot narrative:

`image -> VLM W1 visual evidence ledger -> LLM W1-to-TC eligibility review -> image-first ISO 21448 TC generation/review -> LLM-only TC-PL mapping -> compact stc6 student target`.

The implementation no longer depends on Python semantic keyword rules for W1, TC text generation, or TC-PL mapping. Python is used for schema validation, trace packaging, ID consistency, and fail-closed filtering.

## Empirical Basis From v5

The 10-case v5 run produced:

- Structural audit failure count: 0.
- Paper narrative readiness: `pilot_ready`.
- Scene decisions: 7 non-clean activate, 3 uncertain abstain.
- W1 groundedness: 10/10 correct.
- TC validity: 10/10 valid.
- TC abstraction quality: 7 good, 3 acceptable.
- TC-PL relevance: 7 strong, 3 not applicable.
- Required output file completeness: 10/10 complete.
- Active PL export tuples: 19/19 complete.

Student data:

- Qwen-VL SFT records: 10/10 valid.
- Compact `stc6` training records kept for positive training: 7.
- Blocked/not-for-training records: 3.
- Average compact target size: 766 chars.
- Average compression ratio: 0.0671 versus the full teacher reference.
- Dropped unique PL count: 0.

## What This Supports

1. The teacher is no longer template-driven in the old sense. TC text is image-specific and trace-linked to W1 evidence, for example:

   `A black tarp-covered truck in the center lane has a dark, featureless rear surface with no visible cargo details or reflective markers.`

2. W1 and TC are now conceptually separated:

   - W1 is phrase-level visual evidence: area, object, state, cue.
   - TC is an ISO 21448 style condition: a visible situation that can cause perception insufficiency.
   - PL is a fixed ontology link decided by LLM semantic mapping.

3. Student data is compact enough for Qwen 2B/3B style SFT. The student target uses `visual_evidence`, `TC`, and `PL` definitions in the system prompt and emits compact `stc6` JSON.

4. The latest partial W1 review acceptance improves yield without semantic fallback. Invalid W1 review items are dropped structurally and cannot become TC evidence.

## Case-Level Narrative Example

Case: `006_0006_N.jpg`

Teacher retained four TCs:

- TC_01: black tarp-covered truck with dark, featureless rear surface.
- TC_02: uniformly gray overcast sky causing low scene contrast.
- TC_03: small distant motorcycle rider blending with pavement.
- TC_04: distant red overhead traffic lights slightly blurred by haze.

Student compact target:

- 4 visual evidence items.
- 4 compact TCs.
- 4 active PL links:
  - `PL_object_classification_limitation`
  - `PL_traffic_control_limitation`
  - `PL_visual_quality_limitation`
  - `PL_vru_observability_limitation`

This is the strongest example for the paper narrative because it demonstrates multiple independent visual trigger conditions and multiple PL mappings without relying on Python keyword mapping.

## Remaining Claim Boundaries

1. This is a pilot audit, not final trained student performance.
2. Human labels are assistant-expert prefill; a paper-scale experiment still needs human verification or clearly stated label provenance.
3. Three cases remain abstained because all TCs were audit-only or rejected. That is acceptable for strict trace cleanliness, but it is also a recall boundary.
4. Some active TCs still map broad scene-level low contrast to several PLs. This is semantically defensible in some cases, but should be monitored with human review to avoid over-broad PL activation.
5. Ontology annotation fields remain `invalid_or_missing` in the audit report. The main TC/PL flow is working, but ontology annotation should not be over-claimed unless strengthened in a later prompt stage.

## Recommended Next Experiment

Run a 50-case server pilot before the full batch:

- Keep `VLM0525_UNIFIED_ONLY=1`.
- Track activate/abstain ratio.
- Track `partial_w1_tc_review_accepted_invalid_records_dropped`.
- Manually review at least 10 activate and 10 abstain cases.
- Promote to server-scale only if structural failures remain 0 and false abstain / over-broad PL links are within acceptable limits.
