#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
SOTIF Teacher V13 Evidence-Grounded Pipeline
===========================================

Purpose
-------
This module adds an evidence-audited layer around the existing V13 pipeline:

    image -> direct VLM W1 visual evidence ledger
    -> LLM W1-to-TC eligibility review
    -> image-first VLM TC generation
    -> TC verification and support/conflict/ignorance gate
    -> LLM-only TC-PL semantic mapping
    -> PL activation -> enhanced student export -> audit export.

Design principles
-----------------
1. Keep W1 open-world and image-first: production W1 ledger records are generated
   directly by the VLM from the driving image, not by Python semantic conversion.
2. Keep W1 pure visual evidence; W1 never contains TC/PL semantics.
3. Add a separate LLM review stage for W1-to-TC eligibility annotations.
4. Generate open-form TCs only from image-grounded, reviewed W1 evidence.
5. Keep the PL ontology fixed and map TC-to-PL semantics with an LLM-only stage.
6. Use evidence-inspired support/conflict/ignorance labels, not a full Dempster-Shafer implementation.
7. Preserve existing V13 modules when available; fail closed when image-first
   generation is unavailable. Do not synthesize semantic fallback text.

Integration
-----------
The production server flow calls run_v13_direct_sample.py, which bypasses the
historical V11 W1 runner. The current pipeline ignores legacy W1 inputs.

    from sotif_teacher_V13_evidence_pipeline import run_sotif_v13_evidence_pipeline

    v13_result = run_sotif_v13_evidence_pipeline(
        w1_norm={},
        teacher_full={},
        image_url=IMAGE_URL,
        image_file=IMAGE_FILE,
        output_dir=run_dir,
        model=VLM_MODEL,
        api_key=DASHSCOPE_API_KEY,
        seed=int(SEED) if SEED else None,
    )

This module intentionally avoids heavy new dependencies.
"""

from __future__ import annotations

import inspect
import json
import os
import re
import statistics
import time
from datetime import datetime
from dataclasses import dataclass
from typing import Any, Callable, Dict, Iterable, List, Optional, Sequence, Tuple


# ============================================================
# Constants
# ============================================================

SCHEMA_VERSION = "sotif_v13_evidence_pipeline_v1"

ABLATION_MODES = {
    "full",
    "no_iso_review",
    "no_pl_precision",
    "student_answer_only",
    "student_no_salient_overlap",
}


def _normalize_ablation_mode(mode: Any) -> str:
    value = _clean_text(mode) or "full"
    return value if value in ABLATION_MODES else "full"


def _ablation_config(mode: Any) -> Dict[str, Any]:
    ablation_mode = _normalize_ablation_mode(mode)
    return {
        "schema_version": "v13_ablation_config_v1",
        "ablation_mode": ablation_mode,
        "use_iso_review": ablation_mode != "no_iso_review",
        "use_pl_precision": ablation_mode != "no_pl_precision",
        "student_target_family": "answer_only" if ablation_mode == "student_answer_only" else "lite_v6",
        "student_salient_overlap": ablation_mode != "student_no_salient_overlap",
        "semantic_hardcoding": False,
        "python_semantic_fallback": False,
    }

REGION_SECTORS = [
    "front_left", "front_center", "front_right",
    "left_adjacent_lane", "right_adjacent_lane",
    "left_roadside", "right_roadside", "far_ahead", "global_scene",
]

FUNCTIONAL_ENTITY_CLASSES = [
    "vru", "vehicle", "road_structure", "traffic_control", "obstruction",
    "visibility_field", "unknown_relevant_object", "background_artifact",
]

OPERATIONAL_QUESTIONS = [
    "observability",
    "existence_identity",
    "classification",
    "road_structure_boundary",
    "free_space_occupancy",
    "traffic_control_recognition",
    "visual_quality",
]

MECHANISM_TAGS = [
    "partial_occlusion",
    "roadside_screening",
    "low_contrast",
    "glare",
    "glare_backlight",
    "haze",
    "haze_visibility",
    "low_light",
    "small_object",
    "far_distance",
    "topology_complexity",
    "lane_cue_weakness",
    "open_set_appearance",
    "motion_blur",
    "compression_artifact",
    "temporary_traffic_control",
    "unusual_placement",
    "rule_semantics_ambiguity",
]

TC_CONFIDENCE_LABELS = ["confirmed", "probable", "possible", "uncertain"]
TC_SEVERITY_LABELS = ["low", "medium", "high"]
RELEVANCE_LABELS = ["strong", "moderate", "weak", "none"]
W1_VISUAL_STATES = ["clear", "degraded", "ambiguous", "occluded", "low_detail"]
W1_DRIVING_RELEVANCE_LABELS = ["critical", "supportive", "context_only", "unknown"]
W1_ADMISSIBILITY_LABELS = ["admissible", "audit_only", "rejected"]
W1_VISUAL_CONFIDENCE_LABELS = ["high", "medium", "low"]

TC_REJECT_REASON_ALIASES: Dict[str, str] = {
    "tc_mentions_pl_label": "pl_label_leakage",
    "tc_mechanism_not_supported_by_cited_evidence": "unsupported_mechanism",
    "tc_question_not_directly_supported_by_cited_evidence": "unsupported_operational_question",
    "missing_or_invalid_operational_question": "invalid_operational_question",
    "primary_w1_not_admissible_for_tc": "primary_w1_not_admissible",
    "context_only_tc": "context_only_tc",
    "near_duplicate_tc": "near_duplicate_tc",
    "single_evidence_support": "single_evidence_support",
    "possible_confidence": "possible_confidence",
    "medium_ignorance": "medium_ignorance",
    "high_ignorance": "high_ignorance",
    "medium_conflict": "medium_conflict",
    "insufficient_functional_impact": "insufficient_functional_impact",
    "borderline_functional_impact": "borderline_functional_impact",
}

# Canonical 2D single-frame PL ontology for the enhanced V13 path.
# Keep compatibility aliases in helper functions below.
PL_DEFS_EVIDENCE_V13: Dict[str, str] = {
    "PL_object_existence_detection_limitation": (
        "Limitation in detecting whether a driving-relevant object exists in the scene."
    ),
    "PL_object_classification_limitation": (
        "Limitation in assigning a reliable semantic class to a visible object."
    ),
    "PL_vru_observability_limitation": (
        "Limitation in observing vulnerable road users due to visibility, occlusion, or low-detail conditions."
    ),
    "PL_road_structure_perception_limitation": (
        "Limitation in perceiving lane boundaries, drivable-area boundaries, free space, or road topology."
    ),
    "PL_traffic_control_recognition_limitation": (
        "Limitation in recognizing or interpreting traffic lights, signs, markings, or other traffic-control cues."
    ),
    "PL_scene_visibility_quality_limitation": (
        "Auxiliary limitation indicating that global or local visual quality may be insufficient for reliable perception."
    ),
}

# Aliases used to normalize uploaded V13 document PL keys.
PL_ALIAS_TO_CANONICAL: Dict[str, str] = {
    "PL_visual_quality_limitation": "PL_scene_visibility_quality_limitation",
    "PL_object_detection_limitation": "PL_object_existence_detection_limitation",
    "PL_road_structure_limitation": "PL_road_structure_perception_limitation",
    "PL_traffic_control_limitation": "PL_traffic_control_recognition_limitation",
}

CANONICAL_TO_STUDENT_PL: Dict[str, str] = {
    "PL_scene_visibility_quality_limitation": "PL_visual_quality_limitation",
    "PL_object_existence_detection_limitation": "PL_object_detection_limitation",
    "PL_road_structure_perception_limitation": "PL_road_structure_limitation",
    "PL_traffic_control_recognition_limitation": "PL_traffic_control_limitation",
}

STUDENT_VISUAL_PL_KEYS = [
    "PL_object_detection_limitation",
    "PL_object_classification_limitation",
    "PL_vru_observability_limitation",
    "PL_road_structure_limitation",
    "PL_traffic_control_limitation",
    "PL_visual_quality_limitation",
]

DIRECT_W1_EVIDENCE_LEDGER_PROMPT = """
You are generating W1 phrase-level visual evidence for an ISO 21448 / SOTIF
visual perception pipeline.

Primary source: inspect the driving image directly.

W1 definition:
W1 is phrase-level visual evidence. It is not a Trigger Condition (TC), not a
Perception Limitation (PL), not a risk/control recommendation, and not a
semantic eligibility decision. Each W1 record is only a concrete visible
evidence anchor: area, object/element, visible state, and visual cue.

Output one JSON object only:
{
  "schema_version": "direct_vlm_w1_visual_evidence_v1",
  "w1_evidence_items": [
    {
      "evidence_id": "W1_E001",
      "region": "front_left|front_center|front_right|left_adjacent_lane|right_adjacent_lane|left_roadside|right_roadside|far_ahead|global_scene",
      "visible_anchor": "specific visible object or element",
      "visible_state": "concrete visible state, position, occlusion, lighting, clarity, or relation",
      "visual_cues": ["short visible cue terms"],
      "object_terms": ["specific object or element terms"],
      "evidence_phrase": "one short visual evidence sentence grounded in the image",
      "confidence": "high|medium|low"
    }
  ]
}

Rules:
1. Generate W1 directly from the image. Do not summarize a previous W1 report.
2. Do not output functional classes, degradation mechanisms, operational
   questions, TC eligibility, PL labels, risks, control actions, or consequences.
3. Do not write TC-like consequence sentences. Avoid phrases such as "causes a
   PL", "limits recognition", "may trigger", or "will lead to collision".
4. Use concrete objects and locations. Prefer "green construction barrier along
   the left roadside" over generic "degradation evidence".
5. Keep records compact but complete. About 8-24 W1 records is typical; there
   is no fixed target count.
6. Do not invent unseen evidence. If nothing relevant is visible, return
   {"w1_evidence_items":[]}.
7. Separate traffic-control semantics from irrelevant instance identifiers.
   For ordinary vehicles and background objects, do not transcribe exact license
   plate strings, phone numbers, QR contents, advertisement text, brand/model
   marketing text, or random OCR. Describe them by category, color, position,
   and visible state instead.
8. Forbidden W1 records for ordinary non-traffic-control objects: do not output
   a standalone W1 item whose visible_anchor, visible_state, visual_cues,
   object_terms, or evidence_phrase is primarily about a license plate area,
   registration/fleet code, phone number, QR code, advertisement label,
   decorative text, or brand/model mark. Omit the entire W1 item. If such
   material physically changes visibility of a driving-relevant structure,
   describe only the physical visual condition, such as obscured taillights,
   blocked vehicle outline, hidden curb, or low-contrast marking. Do not name
   the identifier, advertisement, QR, phone, fleet code, brand mark, decorative
   graphic, or plate area as the evidence anchor. Even when a decorative or
   advertising surface physically covers a cue, name the occluded physical cue
   and vehicle/road part, not the advertisement or decorative content.
9. Preserve traffic-control rule semantics when visibly supported. For traffic
   signs, road-rule plates, lane-use signs, signals, and road markings, keep the
   driving-relevant rule meaning or value in compact form, such as
   "speed-limit-30 sign", "no-right-turn sign",
   "no-right-turn-for-tour-buses sign", "bus-only lane sign",
   "green-arrow traffic signal", or "crosswalk marking".
""".strip()

W1_TC_ELIGIBILITY_REVIEW_PROMPT = """
You are reviewing image-grounded W1 visual evidence for possible ISO 21448 /
SOTIF Trigger Condition (TC) generation.

Primary source: inspect the driving image directly.
Secondary source: use the provided W1 visual evidence records as anchors.

Your task is not to generate TC text. Decide whether each W1 visual anchor can
support later TC generation, and provide ontology-index annotations for the
next stage.

Output one JSON object only:
{
  "schema_version": "w1_tc_eligibility_review_v1",
  "reviewed_w1": [
    {
      "evidence_id": "W1_E001",
      "tc_eligibility": "eligible|audit_only|reject",
      "functional_entity_class": "vru|vehicle|road_structure|traffic_control|obstruction|visibility_field|unknown_relevant_object|background_artifact",
      "open_world_label": "specific visible anchor name",
      "visual_state": "clear|degraded|ambiguous|occluded|low_detail",
      "candidate_mechanisms": ["partial_occlusion|roadside_screening|low_contrast|glare|glare_backlight|haze|haze_visibility|low_light|small_object|far_distance|topology_complexity|lane_cue_weakness|open_set_appearance|motion_blur|compression_artifact|temporary_traffic_control|unusual_placement|rule_semantics_ambiguity"],
      "candidate_functions": ["observability|existence_identity|classification|road_structure_boundary|free_space_occupancy|traffic_control_recognition|visual_quality"],
      "driving_relevance": "critical|supportive|context_only|unknown",
      "visual_trigger_reason": "why this visual anchor is or is not a SOTIF-relevant trigger-condition support",
      "review_confidence": "confirmed|probable|possible|uncertain"
    }
  ]
}

Rules:
1. Judge semantics from the image and the W1 evidence, not from keyword
   matching.
2. eligible means the visible anchor itself contains a perception-limiting or
   ambiguity-inducing condition that can support a later TC.
3. audit_only means useful visual context but not enough for TC generation.
4. reject means not driving-relevant or not image-grounded.
4a. tc_eligibility="eligible" is inconsistent with
    driving_relevance="context_only". If a W1 item is context-only, mark it
    audit_only unless the image supports changing driving_relevance to
    critical or supportive.
5. Do not create new W1 IDs. Use only provided evidence_id values.
   Return exactly one reviewed_w1 record for every provided W1 evidence_id.
   Do not omit traffic signs, signals, markings, or any other W1 because the
   object seems clear; mark it eligible, audit_only, or reject with an explicit
   image-grounded reason.
6. Do not write TC text or PL links here.
7. Every enum value must be copied exactly from the allowed lists in INPUT_JSON.
   Do not output synonyms, Chinese labels, combined values with "|", or free-text
   enum values. If unsure, choose "audit_only" or "unknown" rather than inventing
   a new enum.
8. candidate_mechanisms and candidate_functions may be empty arrays for
   audit_only or reject records. Never write "none", "N/A", "not_applicable",
   or explanatory text inside these arrays.
9. visual_state must be exactly one of the allowed_visual_states. If unsure,
   use "ambiguous". visual_state is a schema token, not a natural-language
   phrase: do not write free-text states such as "partially visible",
   "partly hidden", "fully visible", or "visible but small". Choose the
   closest allowed token from clear, degraded, ambiguous, occluded, low_detail.
10. Do not mark a roadside barrier, fence, parked object, vegetation, cone, or
    sign as audit_only merely because the object itself is clear. If its visible
    spatial relation screens, partially hides, narrows, masks, or visually
    separates a curb, sidewalk, lane edge, roadside free space, traffic sign,
    pedestrian area, or nearby object, mark the W1 eligible and use the visible
    screening/occlusion relation as the reason.
11. When one W1 item is a clear object but another visible element in the same
     local region makes it a SOTIF-relevant relation, the object may still be
     eligible as support evidence for a later multi-W1 TC. Explain the relation
     in visual_trigger_reason without inventing unseen content.
12. Do not treat exact license plate strings, license plate areas, phone
    numbers, QR contents, advertisement text or graphics, brand/model marketing
    text, fleet/registration codes, decorative text, or random OCR as TC value.
    If such material physically changes visibility, review only the physical
    driving-relevant condition, such as obscured taillights, hidden road
    boundary, blocked vehicle outline, or degraded marking visibility. The
    identifier/advertisement/QR/phone/brand/decorative content itself must not
    be the eligible anchor. If the visual issue is physical coverage, review
    the covered physical cue or surface, not the non-driving graphic/text.
13. Traffic-control rule semantics are different from random OCR. If a visible
    sign, signal, or road marking expresses a driving rule, preserve the compact
    rule meaning or value when it is relevant to traffic_control_recognition,
    such as speed-limit-30, no-right-turn, bus restriction, lane-use, green
    arrow, pedestrian crossing, or temporary traffic-control semantics.
14. For traffic-control W1 records, judge the rule-bearing sign/signal/marking
    itself as the possible TC anchor. Nearby cones, officers, vehicles, or
    roadside objects may support context, but they must not replace the
    sign/signal/marking as the primary reviewed anchor when the later TC would
    describe the rule-bearing object.
15. If the relevant cue is a temporary sign, temporary lane-control setup,
    portable cone/sign/officer configuration, unusual sign placement, or
    visually ambiguous rule semantics, use the exact mechanisms
    "temporary_traffic_control", "unusual_placement", or
    "rule_semantics_ambiguity" as appropriate. If none of the allowed
    mechanisms or functions apply, mark the record audit_only with empty arrays
    rather than inventing enum values.
16. A clearly visible foreground object can still be eligible when its spatial
    relation blocks or screens another driving-relevant cue. Judge the relation
    itself: occluding a crosswalk, curb, lane edge, adjacent vehicle outline,
    traffic-control context, pedestrian area, or free-space boundary can support
    TC generation even when the occluding object is easy to recognize.
""".strip()

W1_TC_ELIGIBILITY_REVIEW_REPAIR_PROMPT = """
You are repairing a previous W1-to-TC eligibility review for an ISO 21448 /
SOTIF visual reasoning pipeline.

Primary source: inspect the driving image directly.
Secondary sources: the original W1 visual evidence, the previous review JSON,
and the structural validation errors.

This is not a new W1 generation task and not a TC generation task. Your job is
to produce a complete, structurally valid eligibility review while preserving
the image-grounded judgement as much as possible.

Output one JSON object only:
{
  "schema_version": "w1_tc_eligibility_review_v1",
  "reviewed_w1": [
    {
      "evidence_id": "W1_E001",
      "tc_eligibility": "eligible|audit_only|reject",
      "functional_entity_class": "vru|vehicle|road_structure|traffic_control|obstruction|visibility_field|unknown_relevant_object|background_artifact",
      "open_world_label": "specific visible anchor name",
      "visual_state": "clear|degraded|ambiguous|occluded|low_detail",
      "candidate_mechanisms": ["partial_occlusion|roadside_screening|low_contrast|glare|glare_backlight|haze|haze_visibility|low_light|small_object|far_distance|topology_complexity|lane_cue_weakness|open_set_appearance|motion_blur|compression_artifact|temporary_traffic_control|unusual_placement|rule_semantics_ambiguity"],
      "candidate_functions": ["observability|existence_identity|classification|road_structure_boundary|free_space_occupancy|traffic_control_recognition|visual_quality"],
      "driving_relevance": "critical|supportive|context_only|unknown",
      "visual_trigger_reason": "why this visual anchor is or is not a SOTIF-relevant trigger-condition support",
      "review_confidence": "confirmed|probable|possible|uncertain"
    }
  ]
}

Repair rules:
1. Return exactly one reviewed_w1 record for every input W1 evidence_id.
2. Do not create, rename, merge, or drop W1 IDs.
3. Use exact enum strings from INPUT_JSON only. Do not output synonyms,
   combined enum strings, Chinese labels, or free-text enum values.
4. If a previous item used an invalid enum, re-evaluate the image and choose
   the closest allowed enum only when it is semantically supported. Otherwise
   mark the record audit_only with empty candidate_mechanisms and
   candidate_functions.
4a. visual_state is also an enum token. Never copy a free-text visual state
    from the previous invalid review. Replace it with exactly one allowed
    visual_state token from INPUT_JSON.
4b. Do not place mechanism names such as far_distance, haze_visibility,
    partial_occlusion, or low_contrast in visual_state. If distance or haze is
    relevant, put it in candidate_mechanisms and choose a valid visual_state
    such as low_detail, degraded, ambiguous, occluded, or clear.
5. If tc_eligibility is eligible, candidate_mechanisms and
   candidate_functions must be non-empty and image-grounded.
6. If no allowed mechanism/function fits, use tc_eligibility="audit_only" with
   empty candidate arrays; do not invent a replacement mechanism or function.
6a. candidate_functions may contain only allowed_functions. Do not invent
    function names such as object_detection, lane_detection,
    lane_boundary_detection, segmentation, tracking, depth_estimation, or
    obstacle_detection.
7. Keep traffic-control rule semantics when visibly supported; traffic signs,
   signals, road markings, lane-use signs, and temporary traffic-control setups
   are not random OCR.
8. Do not use license plate strings, license plate areas, phone numbers, QR
   codes, advertising graphics/text, brand/model marks, fleet/registration
   codes, or decorative/random OCR as eligible anchors. If they affect
   visibility, describe only the physical driving-relevant condition and the
   covered physical part; do not name the non-driving graphic/text as the
   trigger.
9. The validation errors are structural feedback, not semantic labels. Repair
   only enough to make a faithful complete review.
10. A clear object may still be eligible if its position visibly occludes,
    screens, or masks a driving-relevant cue such as a crosswalk, curb, lane
    edge, adjacent object outline, traffic-control context, pedestrian area, or
    free-space boundary. Judge the visible relation, not only the object's own
    recognizability.
""".strip()

W1_TC_ELIGIBILITY_INVALID_RECORD_REPAIR_PROMPT = """
You are repairing only the invalid W1 review records from a previous ISO 21448 /
SOTIF eligibility review.

Primary source: inspect the driving image directly.
Secondary sources: the selected W1 visual evidence, previous invalid records,
and validation errors.

Output one JSON object only:
{
  "schema_version": "w1_tc_eligibility_review_v1",
  "reviewed_w1": [
    {
      "evidence_id": "W1_E001",
      "tc_eligibility": "eligible|audit_only|reject",
      "functional_entity_class": "vru|vehicle|road_structure|traffic_control|obstruction|visibility_field|unknown_relevant_object|background_artifact",
      "open_world_label": "specific visible anchor name",
      "visual_state": "clear|degraded|ambiguous|occluded|low_detail",
      "candidate_mechanisms": ["partial_occlusion|roadside_screening|low_contrast|glare|glare_backlight|haze|haze_visibility|low_light|small_object|far_distance|topology_complexity|lane_cue_weakness|open_set_appearance|motion_blur|compression_artifact|temporary_traffic_control|unusual_placement|rule_semantics_ambiguity"],
      "candidate_functions": ["observability|existence_identity|classification|road_structure_boundary|free_space_occupancy|traffic_control_recognition|visual_quality"],
      "driving_relevance": "critical|supportive|context_only|unknown",
      "visual_trigger_reason": "why this visual anchor is or is not a SOTIF-relevant trigger-condition support",
      "review_confidence": "confirmed|probable|possible|uncertain"
    }
  ]
}

Rules:
1. Return exactly one reviewed_w1 record for every evidence_id listed in
   repair_w1_ids, and no other records.
2. Do not create, rename, merge, or drop W1 IDs.
3. Use exact enum strings from INPUT_JSON only.
3a. visual_state must be exactly one allowed_visual_states token from
    INPUT_JSON; it must not be a phrase such as partial visibility, partly
    visible, fully visible, or visible-but-clear.
3b. Do not place mechanism names such as far_distance, haze_visibility,
    partial_occlusion, or low_contrast in visual_state. If distance or haze is
    relevant, put it in candidate_mechanisms and choose a valid visual_state
    such as low_detail, degraded, ambiguous, occluded, or clear.
4. If the record cannot be expressed with allowed candidate_mechanisms and
   allowed candidate_functions, set tc_eligibility="audit_only" and use empty
   candidate_mechanisms and candidate_functions.
5. A record with tc_eligibility="eligible" must have non-empty allowed
   candidate_mechanisms and candidate_functions.
5a. tc_eligibility="eligible" cannot be paired with
    driving_relevance="context_only"; either justify critical/supportive
    relevance from the image or mark the record audit_only.
6. If validation_errors reports invalid_candidate_function,
   invalid_candidate_mechanism, invalid_visual_state, or
   eligible_review_without_mechanism, repair conservatively: use audit_only
   with empty candidate arrays unless the image clearly supports exact enum
   values from the allowed lists.
7. candidate_functions may contain only allowed_functions. candidate_mechanisms
   may contain only allowed_mechanisms. Do not move mechanism-like terms into
   candidate_functions or function-like terms into candidate_mechanisms.
7a. Do not invent function names such as object_detection, lane_detection,
    lane_boundary_detection, segmentation, tracking, depth_estimation, or
    obstacle_detection. Choose from allowed_functions only, or use audit_only
    with empty candidate arrays.
8. Keep visual_trigger_reason short, preferably under 24 words.
9. Ordinary clear scene context, route layout, lane markings, background
   landmarks, and fully visible non-limiting objects should be audit_only
   unless the image shows a concrete perception-limiting or
   ambiguity-inducing relation. Do not mark a normally visible vehicle,
   pedestrian, lane marking, or sign eligible merely because it is relevant to
   driving.
9a. If the only reason for eligibility is object presence, lane presence,
    brake-light presence, or ordinary target relevance, change the record to
    audit_only with empty candidate arrays.
10. Traffic-control rule semantics remain valid anchors when visibly supported.
11. Do not use identifiers, license plate areas, phone/QR/ad/fleet text, or
   decorative/random OCR as eligible anchors.
12. A visible object that physically blocks another driving-relevant cue can be
    eligible even if the object itself is clear. Review the occlusion or
    screening relation, not only the object's recognizability.
""".strip()

LLM_TC_PL_MAPPING_PROMPT = """
You are mapping reviewed ISO 21448 / SOTIF Trigger Conditions (TCs) to a fixed
Perception Limitation (PL) ontology. This stage is also the semantic precision
gate: only direct, strong TC-PL links may become positive PL labels.

Primary source: inspect the driving image directly.
Secondary sources: reviewed TC records, W1 visual evidence, and the PL
ontology definitions. Do not use keyword matching or deterministic lookup.

Return one JSON object only:
{
  "schema_version": "llm_tc_pl_mapping_v1",
  "tc_pl_links": [
    {
      "tc_id": "TC_01",
      "pl_key": "PL_object_classification_limitation",
      "relevance_label": "strong",
      "semantic_reason": "why this TC semantically supports or does not support this PL",
      "evidence_basis": ["W1_E001"],
      "precision_check": {
        "directly_supported_by_tc_text": true,
        "directly_supported_by_image": true,
        "uses_primary_affected_function": true,
        "not_only_secondary_or_downstream": true,
        "reason": "why this is a direct strong link"
      }
    }
  ],
  "rejected_links": [
    {
      "tc_id": "TC_01",
      "pl_key": "PL_object_classification_limitation",
      "rejection_type": "secondary_only|too_broad|not_in_tc_text|not_image_grounded|wrong_pl_ontology|uncertain",
      "reason": "brief reason"
    }
  ]
}

Rules:
1. Map only from retained reviewed TCs. Do not invent TC IDs or W1 IDs.
2. Put a link in tc_pl_links only when the TC's visible condition and
   sotif_chain primary_affected_functions directly support the PL under the
   ontology. This should normally be relevance_label="strong".
3. One TC may support multiple PLs; multiple TCs may support one PL.
4. Each tc_pl_links item must contain exactly one PL key. If one TC supports
   several PLs, output several separate link objects. Never join PL keys with
   "|", "/", ",", "and", or any other separator.
5. Use only exact PL keys from allowed_pl_keys in INPUT_JSON.
6. Ordinary object presence, indirect downstream effects, or generic scene
   context should be weak/none or rejected.
7. If no PL is supported, return empty tc_pl_links.
8. Do not activate broad scene-level low contrast for object_detection,
   classification, traffic_control, or VRU observability unless the TC text or
   sotif_chain directly names the affected object/control/VRU evidence and the
   image shows a concrete perceptual limitation for that target.
9. If a PL is only plausible, downstream, secondary, or moderate, put it in
   rejected_links with a reason. It is useful audit evidence but must not be a
   positive student PL label.
10. There is no PL_free_space_occupancy_limitation key. If free-space occupancy
    is directly affected by road edge, curb, barrier, lane boundary, or
    drivable-area ambiguity, the only possible fixed ontology key is
    PL_road_structure_limitation; otherwise reject the link.
11. Scene-level overcast sky, diffuse lighting, haze, or low contrast should
    normally map only to PL_visual_quality_limitation. Map it to
    classification, detection, traffic-control, or VRU PLs only when a concrete
    object/sign/signal/VRU is explicitly named in the TC text and the visible
    limiting cue is direct for that target.
12. Every strong tc_pl_links item must pass the precision_check:
    directly_supported_by_tc_text=true, directly_supported_by_image=true,
    uses_primary_affected_function=true, and not_only_secondary_or_downstream=true.
    If any of these is false or uncertain, put the pair in rejected_links.
13. Do not create new TCs, new W1 IDs, new PL keys, or PL keys outside
    allowed_pl_keys. Do not repair a weak link by changing the TC meaning.
""".strip()


LLM_TC_PL_MAPPING_NO_PRECISION_ABLATION_PROMPT = """
You are mapping reviewed ISO 21448 / SOTIF Trigger Conditions (TCs) to a fixed
Perception Limitation (PL) ontology for an ablation study. This ablation removes
the explicit precision-check subfield, while preserving the LLM semantic mapping
stage and all ontology boundaries.

Primary source: inspect the driving image directly.
Secondary sources: reviewed TC records, W1 visual evidence, and the PL
ontology definitions. Do not use keyword matching or deterministic lookup.

Return one JSON object only:
{
  "schema_version": "llm_tc_pl_mapping_v1",
  "tc_pl_links": [
    {
      "tc_id": "TC_01",
      "pl_key": "PL_object_classification_limitation",
      "relevance_label": "strong",
      "semantic_reason": "why this TC semantically supports this PL",
      "evidence_basis": ["W1_E001"]
    }
  ],
  "rejected_links": [
    {
      "tc_id": "TC_01",
      "pl_key": "PL_object_classification_limitation",
      "rejection_type": "secondary_only|too_broad|not_in_tc_text|not_image_grounded|wrong_pl_ontology|uncertain",
      "reason": "brief reason"
    }
  ]
}

Rules:
1. Map only from retained reviewed TCs. Do not invent TC IDs or W1 IDs.
2. Put a link in tc_pl_links only when the TC's visible condition and
   sotif_chain primary_affected_functions directly support the PL under the
   ontology. This should normally be relevance_label="strong".
3. One TC may support multiple PLs; multiple TCs may support one PL.
4. Each tc_pl_links item must contain exactly one PL key. If one TC supports
   several PLs, output several separate link objects. Never join PL keys with
   "|", "/", ",", "and", or any other separator.
5. Use only exact PL keys from allowed_pl_keys in INPUT_JSON.
6. Ordinary object presence, indirect downstream effects, or generic scene
   context should be weak/none or rejected.
7. If no PL is supported, return empty tc_pl_links.
8. Do not activate broad scene-level low contrast for object_detection,
   classification, traffic_control, or VRU observability unless the TC text or
   sotif_chain directly names the affected object/control/VRU evidence and the
   image shows a concrete perceptual limitation for that target.
9. If a PL is only plausible, downstream, secondary, or moderate, put it in
   rejected_links with a reason. It is useful audit evidence but must not be a
   positive student PL label.
10. There is no PL_free_space_occupancy_limitation key. If free-space occupancy
    is directly affected by road edge, curb, barrier, lane boundary, or
    drivable-area ambiguity, the only possible fixed ontology key is
    PL_road_structure_limitation; otherwise reject the link.
11. Scene-level overcast sky, diffuse lighting, haze, or low contrast should
    normally map only to PL_visual_quality_limitation. Map it to
    classification, detection, traffic-control, or VRU PLs only when a concrete
    object/sign/signal/VRU is explicitly named in the TC text and the visible
    limiting cue is direct for that target.
12. This ablation intentionally does not require the precision_check object.
    Continue to judge directness semantically, but do not output or rely on the
    precision_check subfield.
13. Do not create new TCs, new W1 IDs, new PL keys, or PL keys outside
    allowed_pl_keys. Do not repair a weak link by changing the TC meaning.
""".strip()


def _tc_pl_mapping_prompt(require_precision_check: bool = True) -> str:
    return LLM_TC_PL_MAPPING_PROMPT if require_precision_check else LLM_TC_PL_MAPPING_NO_PRECISION_ABLATION_PROMPT

QUESTION_TO_TC_CHALLENGE_TYPE: Dict[str, str] = {
    "observability": "vru_low_detail_observability",
    "existence_identity": "object_detail_washout",
    "classification": "object_detail_washout",
    "road_structure_boundary": "drivable_boundary_ambiguity",
    "free_space_occupancy": "free_space_ambiguity",
    "traffic_control_recognition": "traffic_control_discernibility",
    "visual_quality": "object_detail_washout",
}

CONFIDENCE_TO_SCORE = {
    "confirmed": 1.0,
    "probable": 0.75,
    "possible": 0.50,
    "uncertain": 0.20,
}

SEVERITY_TO_SCORE = {
    "high": 1.0,
    "medium": 0.65,
    "low": 0.35,
}

# ============================================================
# Generic helpers
# ============================================================

def _as_dict(x: Any) -> Dict[str, Any]:
    return x if isinstance(x, dict) else {}


def _as_list(x: Any) -> List[Any]:
    return x if isinstance(x, list) else []


def _clean_text(x: Any) -> str:
    return str(x).strip() if x is not None else ""


def _lower_blob(obj: Any) -> str:
    try:
        return json.dumps(obj, ensure_ascii=False, sort_keys=True).lower()
    except Exception:
        return str(obj).lower()


def _dedup(items: Iterable[Any], max_n: Optional[int] = None) -> List[Any]:
    out: List[Any] = []
    seen = set()
    for item in items:
        if isinstance(item, str):
            key = item.strip()
            val = key
        else:
            key = json.dumps(item, ensure_ascii=False, sort_keys=True)
            val = item
        if not key or key in seen:
            continue
        seen.add(key)
        out.append(val)
        if max_n is not None and len(out) >= max_n:
            break
    return out


def _term_phrase(value: Any, max_words: int = 5, max_chars: int = 72) -> str:
    text = re.sub(r"\s+", " ", _clean_text(value)).strip(" .;:")
    if not text:
        return ""
    words = text.split()
    if len(words) > max_words:
        text = " ".join(words[:max_words])
    return text[:max_chars].strip(" ,.;:")


def _term_list(values: Iterable[Any], max_n: int = 6, max_words: int = 5) -> List[str]:
    return _dedup(
        [_term_phrase(v, max_words=max_words) for v in values if _term_phrase(v, max_words=max_words)],
        max_n=max_n,
    )


def _function_name_from_chain_item(item: Any) -> str:
    if isinstance(item, dict):
        return _clean_text(item.get("function") or item.get("name") or item.get("affected_function"))
    return _clean_text(item)


def _primary_function_names(chain: Dict[str, Any], fallback: Sequence[Any] = ()) -> List[str]:
    names = [_function_name_from_chain_item(x) for x in _as_list(chain.get("primary_affected_functions"))]
    if not names:
        names = [_function_name_from_chain_item(x) for x in _as_list(chain.get("affected_functions"))]
    if not names:
        names = [_function_name_from_chain_item(x) for x in fallback]
    return _dedup([name for name in names if name in OPERATIONAL_QUESTIONS], max_n=8)


def _direct_primary_functions_for_tc(tc: Dict[str, Any]) -> List[str]:
    """Return the TC functions allowed to drive PL activation.

    Modern records store these in ``sotif_chain.primary_affected_functions``.
    ``affected_functions`` is accepted as the compact normalized mirror. The
    singular ``affected_operational_question`` is only a legacy fallback; the
    plural historical field can contain secondary/context functions and must
    not expand PL activation.
    """
    d = _as_dict(tc)
    chain = _as_dict(d.get("sotif_chain"))
    functions = _primary_function_names(chain, fallback=_as_list(d.get("affected_functions")))
    if not functions:
        question = _clean_text(d.get("affected_operational_question"))
        if question in OPERATIONAL_QUESTIONS:
            functions = [question]
    return _dedup(functions, max_n=8)


def _secondary_function_records(chain: Dict[str, Any]) -> List[Dict[str, str]]:
    out: List[Dict[str, str]] = []
    for raw in _as_list(chain.get("secondary_possible_functions")):
        if isinstance(raw, dict):
            name = _function_name_from_chain_item(raw)
            if name in OPERATIONAL_QUESTIONS:
                out.append({
                    "function": name,
                    "directness": _clean_text(raw.get("directness")) or "indirect_or_possible",
                    "image_grounded_reason": _clean_text(raw.get("image_grounded_reason") or raw.get("reason")),
                })
        else:
            name = _function_name_from_chain_item(raw)
            if name in OPERATIONAL_QUESTIONS:
                out.append({"function": name, "directness": "indirect_or_possible", "image_grounded_reason": ""})
    seen = set()
    deduped: List[Dict[str, str]] = []
    for rec in out:
        if rec["function"] in seen:
            continue
        seen.add(rec["function"])
        deduped.append(rec)
    return deduped


def _clip01(x: float) -> float:
    try:
        return max(0.0, min(1.0, float(x)))
    except Exception:
        return 0.0


def _normalize_tc_reason(reason: Any) -> str:
    key = _clean_text(reason)
    return TC_REJECT_REASON_ALIASES.get(key, key)


def _ensure_dir(path: str) -> None:
    os.makedirs(path or ".", exist_ok=True)


def _safe_json_dump(path: str, obj: Any) -> None:
    _ensure_dir(os.path.dirname(path) or ".")
    with open(path, "w", encoding="utf-8") as f:
        json.dump(obj, f, ensure_ascii=False, indent=2)


def _safe_text_dump(path: str, text: str) -> None:
    _ensure_dir(os.path.dirname(path) or ".")
    with open(path, "w", encoding="utf-8") as f:
        f.write(text)


def _append_jsonl(path: str, record: Dict[str, Any]) -> None:
    _ensure_dir(os.path.dirname(path) or ".")
    with open(path, "a", encoding="utf-8") as f:
        f.write(json.dumps(record, ensure_ascii=False) + "\n")


def _touch_jsonl(path: str) -> None:
    _ensure_dir(os.path.dirname(path) or ".")
    with open(path, "a", encoding="utf-8"):
        pass


def _call_with_supported_kwargs(func: Callable[..., Any], **kwargs: Any) -> Any:
    """Call a function with only kwargs accepted by its signature.

    This keeps the enhanced pipeline compatible with slightly different local
    implementations of the existing V13 modules.
    """
    try:
        sig = inspect.signature(func)
        if any(p.kind == inspect.Parameter.VAR_KEYWORD for p in sig.parameters.values()):
            return func(**kwargs)
        supported = {k: v for k, v in kwargs.items() if k in sig.parameters}
        return func(**supported)
    except TypeError:
        # Last-resort fallback for older functions with positional-only patterns.
        return func(**kwargs)


def _canonical_pl_key(pl_key: str) -> str:
    key = _clean_text(pl_key)
    return PL_ALIAS_TO_CANONICAL.get(key, key)


def _student_pl_key(pl_key: str, use_student_pl_key: bool = False) -> str:
    key = _canonical_pl_key(pl_key)
    if use_student_pl_key:
        return CANONICAL_TO_STUDENT_PL.get(key, key)
    return key


# ============================================================
# 1. Direct image-first W1 evidence ledger
# ============================================================

def _empty_direct_w1_ledger(source: str, reason: str, errors: Optional[Sequence[Any]] = None) -> Dict[str, Any]:
    return {
        "schema_version": "w1_evidence_ledger_v3",
        "w1_visual_evidence_items": [],
        "w1_tc_eligibility_review": [],
        "reviewed_w1_trace_items": [],
        # Compatibility alias for older local readers. New code reads reviewed_w1_trace_items.
        "w1_evidence_items": [],
        "w1_element_evidence_items": [],
        "tc_eligible_evidence_items": [],
        "w1_admissibility_audit": [],
        "ledger_meta": {
            "num_evidence": 0,
            "num_tc_eligible": 0,
            "num_context_only": 0,
            "w1_admissibility_distribution": {},
            "created_at_unix": time.time(),
            "source": source,
            "primary_source": "image",
            "legacy_python_semantic_conversion": False,
            "reason": reason,
            "errors": [_clean_text(x) for x in _as_list(errors) if _clean_text(x)],
            "w1_output_policy": "split_visual_w1_and_llm_tc_eligibility",
            "w1_evidence_items_compat_alias": "reviewed_w1_trace_items",
        },
    }


def _blocked_w1_ledger_from_visual_obj(
    obj: Dict[str, Any],
    validation: Dict[str, Any],
    source: str,
    reason: str,
    errors: Optional[Sequence[Any]] = None,
) -> Dict[str, Any]:
    visual_items: List[Dict[str, Any]] = []
    for raw in _as_list(obj.get("w1_evidence_items")):
        d = _as_dict(raw)
        visual_items.append({
            "evidence_id": _clean_text(d.get("evidence_id")),
            "region": _clean_text(d.get("region")),
            "visible_anchor": _clean_text(d.get("visible_anchor")),
            "visible_state": _clean_text(d.get("visible_state")),
            "visual_cues": [_clean_text(x) for x in _as_list(d.get("visual_cues")) if _clean_text(x)],
            "object_terms": [_clean_text(x) for x in _as_list(d.get("object_terms")) if _clean_text(x)],
            "evidence_phrase": _clean_text(d.get("evidence_phrase")),
            "confidence": _clean_text(d.get("confidence")),
        })
    return {
        "schema_version": "w1_evidence_ledger_v3",
        "w1_visual_evidence_items": visual_items,
        "w1_tc_eligibility_review": [],
        "reviewed_w1_trace_items": [],
        "w1_evidence_items": [],
        "w1_element_evidence_items": [],
        "tc_eligible_evidence_items": [],
        "w1_admissibility_audit": [],
        "ledger_meta": {
            "num_evidence": len(visual_items),
            "num_tc_eligible": 0,
            "num_context_only": 0,
            "w1_admissibility_distribution": {},
            "created_at_unix": time.time(),
            "source": source,
            "primary_source": "image",
            "legacy_python_semantic_conversion": False,
            "w1_output_policy": "visual_w1_preserved_but_tc_eligibility_blocked",
            "semantic_generation_blocked": True,
            "not_for_training": True,
            "blocked_reason": reason,
            "reason": reason,
            "errors": [_clean_text(x) for x in _as_list(errors) if _clean_text(x)],
            "validation": validation,
            "w1_evidence_items_compat_alias": "reviewed_w1_trace_items",
        },
    }


def _reviewed_w1_items(evidence_ledger: Dict[str, Any]) -> List[Dict[str, Any]]:
    reviewed = _as_list(evidence_ledger.get("reviewed_w1_trace_items"))
    if reviewed:
        return [_as_dict(x) for x in reviewed]
    return [_as_dict(x) for x in _as_list(evidence_ledger.get("w1_evidence_items"))]


def _visual_w1_items(evidence_ledger: Dict[str, Any]) -> List[Dict[str, Any]]:
    visual = _as_list(evidence_ledger.get("w1_visual_evidence_items"))
    if visual:
        return [_as_dict(x) for x in visual]
    out: List[Dict[str, Any]] = []
    for item in _reviewed_w1_items(evidence_ledger):
        d = _as_dict(item)
        visual_d = _as_dict(d.get("w1_visual_evidence"))
        if not visual_d:
            continue
        out.append({
            "evidence_id": _clean_text(d.get("evidence_id")),
            "region": _clean_text(d.get("region")),
            "visible_anchor": _clean_text(visual_d.get("visible_anchor")),
            "visible_state": _clean_text(visual_d.get("visible_state")),
            "visual_cues": _as_list(visual_d.get("visual_cues")),
            "object_terms": _as_list(visual_d.get("object_terms")),
            "evidence_phrase": _clean_text(d.get("raw_visual_claim")),
            "confidence": _clean_text(visual_d.get("confidence")),
        })
    return out


def _direct_w1_item_structural_issues(item: Dict[str, Any], seen_ids: set) -> List[str]:
    issues: List[str] = []
    allowed_keys = {"evidence_id", "region", "visible_anchor", "visible_state", "visual_cues", "object_terms", "evidence_phrase", "confidence"}
    extra = set(item.keys()) - allowed_keys
    if extra:
        issues.append("w1_visual_item_contains_semantic_or_extra_keys")
    evidence_id = _clean_text(item.get("evidence_id"))
    if not re.fullmatch(r"W1_E\d{3}", evidence_id or ""):
        issues.append("invalid_evidence_id")
    elif evidence_id in seen_ids:
        issues.append("duplicate_evidence_id")
    if _clean_text(item.get("region")) not in REGION_SECTORS:
        issues.append("invalid_region")
    if not _clean_text(item.get("visible_anchor")):
        issues.append("missing_visible_anchor")
    if not _clean_text(item.get("visible_state")):
        issues.append("missing_visible_state")
    if not isinstance(item.get("visual_cues"), list):
        issues.append("visual_cues_not_list")
    if not _as_list(item.get("object_terms")):
        issues.append("missing_object_terms")
    phrase = _clean_text(item.get("evidence_phrase"))
    if not phrase:
        issues.append("missing_evidence_phrase")
    if "..." in phrase or "\u2026" in phrase:
        issues.append("evidence_phrase_contains_ellipsis")
    if _clean_text(item.get("confidence")) not in W1_VISUAL_CONFIDENCE_LABELS:
        issues.append("invalid_visual_confidence")
    return _dedup(issues, max_n=30)


def validate_direct_w1_evidence_ledger(obj: Dict[str, Any]) -> Dict[str, Any]:
    issues: List[str] = []
    if _clean_text(obj.get("schema_version")) != "direct_vlm_w1_visual_evidence_v1":
        issues.append("invalid_direct_w1_schema_version")
    items = [_as_dict(x) for x in _as_list(obj.get("w1_evidence_items"))]
    if not isinstance(obj.get("w1_evidence_items"), list):
        issues.append("w1_evidence_items_not_list")
    if len(items) > 40:
        issues.append("too_many_w1_evidence_items")
    seen_ids: set = set()
    item_issues: List[Dict[str, Any]] = []
    for idx, item in enumerate(items, 1):
        rec_issues = _direct_w1_item_structural_issues(item, seen_ids)
        evidence_id = _clean_text(item.get("evidence_id"))
        if evidence_id:
            seen_ids.add(evidence_id)
        if rec_issues:
            item_issues.append({
                "index": idx,
                "evidence_id": evidence_id or f"index_{idx}",
                "issues": rec_issues,
            })
    if item_issues:
        issues.append("invalid_w1_evidence_item")
    return {
        "valid": not issues,
        "issues": _dedup(issues, max_n=30),
        "item_issues": item_issues,
        "num_items": len(items),
    }


def validate_w1_tc_eligibility_review(obj: Dict[str, Any], w1_ids: Sequence[str]) -> Dict[str, Any]:
    issues: List[str] = []
    if _clean_text(obj.get("schema_version")) != "w1_tc_eligibility_review_v1":
        issues.append("invalid_w1_tc_review_schema_version")
    allowed_ids = {_clean_text(x) for x in w1_ids if _clean_text(x)}
    records = [_as_dict(x) for x in _as_list(obj.get("reviewed_w1"))]
    if not isinstance(obj.get("reviewed_w1"), list):
        issues.append("reviewed_w1_not_list")
    seen: set = set()
    item_issues: List[Dict[str, Any]] = []
    for idx, rec in enumerate(records, 1):
        rec_issues: List[str] = []
        eid = _clean_text(rec.get("evidence_id"))
        if eid not in allowed_ids:
            rec_issues.append("review_references_unknown_w1")
        if eid in seen:
            rec_issues.append("duplicate_reviewed_w1")
        seen.add(eid)
        if _clean_text(rec.get("tc_eligibility")) not in {"eligible", "audit_only", "reject"}:
            rec_issues.append("invalid_tc_eligibility")
        if _clean_text(rec.get("functional_entity_class")) not in FUNCTIONAL_ENTITY_CLASSES:
            rec_issues.append("invalid_functional_entity_class")
        if not _clean_text(rec.get("open_world_label")):
            rec_issues.append("missing_open_world_label")
        if _clean_text(rec.get("visual_state")) not in W1_VISUAL_STATES:
            rec_issues.append("invalid_visual_state")
        for mechanism in _as_list(rec.get("candidate_mechanisms")):
            if _clean_text(mechanism) not in MECHANISM_TAGS:
                rec_issues.append("invalid_candidate_mechanism")
        for func in _as_list(rec.get("candidate_functions")):
            if _clean_text(func) not in OPERATIONAL_QUESTIONS:
                rec_issues.append("invalid_candidate_function")
        if _clean_text(rec.get("driving_relevance")) not in W1_DRIVING_RELEVANCE_LABELS:
            rec_issues.append("invalid_driving_relevance")
        if not _clean_text(rec.get("visual_trigger_reason")):
            rec_issues.append("missing_visual_trigger_reason")
        if _clean_text(rec.get("review_confidence")) not in TC_CONFIDENCE_LABELS:
            rec_issues.append("invalid_review_confidence")
        if _clean_text(rec.get("tc_eligibility")) == "eligible":
            if not _as_list(rec.get("candidate_mechanisms")):
                rec_issues.append("eligible_review_without_mechanism")
            if not _as_list(rec.get("candidate_functions")):
                rec_issues.append("eligible_review_without_function")
            if _clean_text(rec.get("driving_relevance")) == "context_only":
                rec_issues.append("eligible_review_with_context_only_relevance")
        if rec_issues:
            item_issues.append({"index": idx, "evidence_id": eid or f"index_{idx}", "issues": _dedup(rec_issues, max_n=20)})
    missing_reviews = sorted(allowed_ids - seen)
    if missing_reviews:
        issues.append("missing_w1_tc_review_records")
        item_issues.append({
            "index": 0,
            "evidence_id": "missing",
            "issues": ["missing_review_for_w1_id"],
            "missing_w1_ids": missing_reviews,
        })
    if item_issues:
        issues.append("invalid_w1_tc_review_item")
    return {"valid": not issues, "issues": _dedup(issues, max_n=20), "item_issues": item_issues, "num_items": len(records)}


def _w1_tc_review_record_is_structurally_valid(rec: Dict[str, Any], allowed_ids: set, seen: set) -> Tuple[bool, List[str]]:
    rec_issues: List[str] = []
    eid = _clean_text(rec.get("evidence_id"))
    if eid not in allowed_ids:
        rec_issues.append("review_references_unknown_w1")
    if eid in seen:
        rec_issues.append("duplicate_reviewed_w1")
    if _clean_text(rec.get("tc_eligibility")) not in {"eligible", "audit_only", "reject"}:
        rec_issues.append("invalid_tc_eligibility")
    if _clean_text(rec.get("functional_entity_class")) not in FUNCTIONAL_ENTITY_CLASSES:
        rec_issues.append("invalid_functional_entity_class")
    if not _clean_text(rec.get("open_world_label")):
        rec_issues.append("missing_open_world_label")
    if _clean_text(rec.get("visual_state")) not in W1_VISUAL_STATES:
        rec_issues.append("invalid_visual_state")
    for mechanism in _as_list(rec.get("candidate_mechanisms")):
        if _clean_text(mechanism) not in MECHANISM_TAGS:
            rec_issues.append("invalid_candidate_mechanism")
    for func in _as_list(rec.get("candidate_functions")):
        if _clean_text(func) not in OPERATIONAL_QUESTIONS:
            rec_issues.append("invalid_candidate_function")
    if _clean_text(rec.get("driving_relevance")) not in W1_DRIVING_RELEVANCE_LABELS:
        rec_issues.append("invalid_driving_relevance")
    if not _clean_text(rec.get("visual_trigger_reason")):
        rec_issues.append("missing_visual_trigger_reason")
    if _clean_text(rec.get("review_confidence")) not in TC_CONFIDENCE_LABELS:
        rec_issues.append("invalid_review_confidence")
    if _clean_text(rec.get("tc_eligibility")) == "eligible":
        if not _as_list(rec.get("candidate_mechanisms")):
            rec_issues.append("eligible_review_without_mechanism")
        if not _as_list(rec.get("candidate_functions")):
            rec_issues.append("eligible_review_without_function")
        if _clean_text(rec.get("driving_relevance")) == "context_only":
            rec_issues.append("eligible_review_with_context_only_relevance")
    return not rec_issues, _dedup(rec_issues, max_n=20)


def _partial_valid_w1_tc_eligibility_review(
    obj: Dict[str, Any],
    w1_ids: Sequence[str],
    original_validation: Dict[str, Any],
) -> Tuple[Dict[str, Any], Dict[str, Any]]:
    """Deprecated: partial W1 review acceptance is disabled in the main chain.

    The pipeline now requires complete LLM review coverage for every W1 item.
    This helper is retained only for legacy tests/imports and always reports an
    invalid no-partial policy result.
    """
    validation = {
        "valid": False,
        "partial_accept": False,
        "issues": ["partial_w1_tc_review_disabled_complete_llm_review_required"],
        "item_issues": [],
        "missing_w1_ids": [_clean_text(x) for x in w1_ids if _clean_text(x)],
        "num_items": 0,
        "num_dropped_items": len(_as_list(_as_dict(obj).get("reviewed_w1"))),
        "original_validation": original_validation,
    }
    return {"schema_version": "w1_tc_eligibility_review_v1", "reviewed_w1": []}, validation


def _w1_tc_eligibility_prompt_payload(w1_visual_obj: Dict[str, Any]) -> Dict[str, Any]:
    return {
        "w1_visual_evidence": _as_list(w1_visual_obj.get("w1_evidence_items")),
        "allowed_functions": OPERATIONAL_QUESTIONS,
        "allowed_mechanisms": MECHANISM_TAGS,
        "allowed_entity_classes": FUNCTIONAL_ENTITY_CLASSES,
        "allowed_visual_states": W1_VISUAL_STATES,
        "allowed_tc_eligibility": ["eligible", "audit_only", "reject"],
        "allowed_driving_relevance": W1_DRIVING_RELEVANCE_LABELS,
        "allowed_review_confidence": TC_CONFIDENCE_LABELS,
        "enum_policy": "Use exact strings only. Do not combine values with | and do not invent synonyms.",
    }


def _build_w1_tc_eligibility_repair_prompt(
    w1_visual_obj: Dict[str, Any],
    previous_review: Dict[str, Any],
    validation: Dict[str, Any],
) -> str:
    prompt_payload = _w1_tc_eligibility_prompt_payload(w1_visual_obj)
    repair_payload = {
        **prompt_payload,
        "previous_review_json": previous_review,
        "validation_errors": validation,
        "repair_policy": (
            "LLM-only structural and semantic re-review. No Python enum "
            "normalization, no partial acceptance, no new W1 evidence."
        ),
    }
    return (
        W1_TC_ELIGIBILITY_REVIEW_REPAIR_PROMPT
        + "\n\nINPUT_JSON=\n"
        + json.dumps(repair_payload, ensure_ascii=False, indent=2)
    )


def _w1_tc_review_ids_requiring_repair(validation: Dict[str, Any]) -> List[str]:
    ids: List[str] = []
    for item in _as_list(_as_dict(validation).get("item_issues")):
        d = _as_dict(item)
        eid = _clean_text(d.get("evidence_id"))
        if eid and eid != "missing":
            ids.append(eid)
        for missing_id in _as_list(d.get("missing_w1_ids")):
            if _clean_text(missing_id):
                ids.append(_clean_text(missing_id))
    return _dedup(ids, max_n=200)


def _build_w1_tc_invalid_record_repair_prompt(
    w1_visual_obj: Dict[str, Any],
    previous_review: Dict[str, Any],
    validation: Dict[str, Any],
    repair_w1_ids: Sequence[str],
) -> str:
    repair_id_set = {_clean_text(x) for x in repair_w1_ids if _clean_text(x)}
    previous_records = [
        _as_dict(x)
        for x in _as_list(_as_dict(previous_review).get("reviewed_w1"))
        if _clean_text(_as_dict(x).get("evidence_id")) in repair_id_set
    ]
    selected_w1 = [
        _as_dict(x)
        for x in _as_list(w1_visual_obj.get("w1_evidence_items"))
        if _clean_text(_as_dict(x).get("evidence_id")) in repair_id_set
    ]
    prompt_payload = {
        **_w1_tc_eligibility_prompt_payload({"w1_evidence_items": selected_w1}),
        "repair_w1_ids": sorted(repair_id_set),
        "previous_invalid_records": previous_records,
        "validation_errors": validation,
        "repair_policy": (
            "LLM-only invalid-record re-review. Python will only merge these "
            "records by exact evidence_id and re-run structural validation."
        ),
    }
    return (
        W1_TC_ELIGIBILITY_INVALID_RECORD_REPAIR_PROMPT
        + "\n\nINPUT_JSON=\n"
        + json.dumps(prompt_payload, ensure_ascii=False, indent=2)
    )


def repair_invalid_w1_tc_review_records_with_llm(
    w1_visual_obj: Dict[str, Any],
    previous_review: Dict[str, Any],
    previous_validation: Dict[str, Any],
    image_url: str = "",
    image_file: str = "",
    model: str = "",
    api_key: str = "",
    temperature: float = 0.05,
    max_retries: int = 1,
) -> Tuple[Dict[str, Any], Dict[str, Any], List[Any]]:
    image_ref = image_file or image_url
    all_w1_ids = [
        _clean_text(x.get("evidence_id"))
        for x in _as_list(w1_visual_obj.get("w1_evidence_items"))
        if _clean_text(_as_dict(x).get("evidence_id"))
    ]
    empty = {"schema_version": "w1_tc_eligibility_review_v1", "reviewed_w1": []}
    repair_ids = _w1_tc_review_ids_requiring_repair(previous_validation)
    if not api_key or not image_ref or not all_w1_ids or not repair_ids:
        validation = validate_w1_tc_eligibility_review(empty, all_w1_ids)
        return empty, validation, ["missing_api_image_or_invalid_record_ids_for_eligibility_repair"]
    try:
        from sotif_teacher_V13_challenge_module import _call_qwen_text, _parse_json_lenient  # type: ignore
    except Exception as exc:
        validation = validate_w1_tc_eligibility_review(empty, all_w1_ids)
        return empty, validation, [repr(exc)]

    previous_records = [
        _as_dict(x)
        for x in _as_list(_as_dict(previous_review).get("reviewed_w1"))
        if _clean_text(_as_dict(x).get("evidence_id"))
    ]
    errors: List[Any] = []
    prompt = _build_w1_tc_invalid_record_repair_prompt(w1_visual_obj, previous_review, previous_validation, repair_ids)
    last_validation = previous_validation
    for _ in range(max(1, int(max_retries or 0) + 1)):
        try:
            raw = _call_qwen_text(
                prompt,
                model=model,
                api_key=api_key,
                temperature=temperature,
                max_tokens=2200,
                image_ref=image_ref,
            )
            patch_obj = _parse_json_lenient(raw)
            patch_records = [_as_dict(x) for x in _as_list(_as_dict(patch_obj).get("reviewed_w1"))]
            patch_by_id = {
                _clean_text(rec.get("evidence_id")): rec
                for rec in patch_records
                if _clean_text(rec.get("evidence_id")) in set(repair_ids)
            }
            merged_by_id = {
                _clean_text(rec.get("evidence_id")): rec
                for rec in previous_records
                if _clean_text(rec.get("evidence_id"))
            }
            merged_by_id.update(patch_by_id)
            merged = {
                "schema_version": "w1_tc_eligibility_review_v1",
                "reviewed_w1": [
                    merged_by_id[eid]
                    for eid in all_w1_ids
                    if eid in merged_by_id
                ],
            }
            validation = validate_w1_tc_eligibility_review(merged, all_w1_ids)
            last_validation = validation
            if validation.get("valid"):
                return merged, validation, errors
            errors.append({
                "invalid_record_repair_validation": validation,
                "patch_review": patch_obj,
            })
            prompt = _build_w1_tc_invalid_record_repair_prompt(w1_visual_obj, merged, validation, _w1_tc_review_ids_requiring_repair(validation))
        except Exception as exc:
            errors.append(repr(exc))
            time.sleep(0.2)
    errors.append({
        "repair_accept": False,
        "policy": "llm_only_invalid_w1_record_repair_failed",
        "last_validation": last_validation,
    })
    validation = validate_w1_tc_eligibility_review(empty, all_w1_ids)
    return empty, validation, errors


def repair_w1_tc_eligibility_review_with_llm(
    w1_visual_obj: Dict[str, Any],
    previous_review: Dict[str, Any],
    previous_validation: Dict[str, Any],
    image_url: str = "",
    image_file: str = "",
    model: str = "",
    api_key: str = "",
    temperature: float = 0.05,
    max_retries: int = 1,
) -> Tuple[Dict[str, Any], Dict[str, Any], List[Any]]:
    image_ref = image_file or image_url
    w1_ids = [
        _clean_text(x.get("evidence_id"))
        for x in _as_list(w1_visual_obj.get("w1_evidence_items"))
        if _clean_text(_as_dict(x).get("evidence_id"))
    ]
    empty = {"schema_version": "w1_tc_eligibility_review_v1", "reviewed_w1": []}
    if not api_key or not image_ref or not w1_ids:
        validation = validate_w1_tc_eligibility_review(empty, w1_ids)
        return empty, validation, ["missing_api_image_or_w1_for_eligibility_repair"]
    try:
        from sotif_teacher_V13_challenge_module import _call_qwen_text, _parse_json_lenient  # type: ignore
    except Exception as exc:
        validation = validate_w1_tc_eligibility_review(empty, w1_ids)
        return empty, validation, [repr(exc)]

    errors: List[Any] = []
    last_obj: Dict[str, Any] = previous_review if isinstance(previous_review, dict) else empty
    last_validation: Dict[str, Any] = previous_validation if isinstance(previous_validation, dict) else validate_w1_tc_eligibility_review(last_obj, w1_ids)
    prompt = _build_w1_tc_eligibility_repair_prompt(w1_visual_obj, last_obj, last_validation)
    for _ in range(max(1, int(max_retries or 0) + 1)):
        try:
            raw = _call_qwen_text(
                prompt,
                model=model,
                api_key=api_key,
                temperature=temperature,
                max_tokens=3400,
                image_ref=image_ref,
            )
            obj = _parse_json_lenient(raw)
            validation = validate_w1_tc_eligibility_review(obj, w1_ids)
            last_obj = obj
            last_validation = validation
            if validation.get("valid"):
                return obj, validation, errors
            errors.append(validation)
            prompt = _build_w1_tc_eligibility_repair_prompt(w1_visual_obj, obj, validation)
        except Exception as exc:
            errors.append(repr(exc))
            time.sleep(0.2)
    errors.append({
        "repair_accept": False,
        "policy": "llm_only_complete_w1_tc_eligibility_repair_failed",
        "last_validation": last_validation,
    })
    validation = validate_w1_tc_eligibility_review(empty, w1_ids)
    return empty, validation, errors


def _direct_w1_obj_to_ledger(
    obj: Dict[str, Any],
    validation: Dict[str, Any],
    meta: Dict[str, Any],
    eligibility_review: Optional[Dict[str, Any]] = None,
    eligibility_validation: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    review_by_id = {
        _clean_text(rec.get("evidence_id")): _as_dict(rec)
        for rec in _as_list(_as_dict(eligibility_review).get("reviewed_w1"))
        if _clean_text(_as_dict(rec).get("evidence_id"))
    }
    visual_items: List[Dict[str, Any]] = []
    review_records: List[Dict[str, Any]] = []
    items: List[Dict[str, Any]] = []
    for raw in _as_list(obj.get("w1_evidence_items")):
        d = dict(_as_dict(raw))
        eid = _clean_text(d.get("evidence_id"))
        review = review_by_id.get(eid, {})
        visual_items.append({
            "evidence_id": eid,
            "region": _clean_text(d.get("region")),
            "visible_anchor": _clean_text(d.get("visible_anchor")),
            "visible_state": _clean_text(d.get("visible_state")),
            "visual_cues": [_clean_text(x) for x in _as_list(d.get("visual_cues")) if _clean_text(x)],
            "object_terms": [_clean_text(x) for x in _as_list(d.get("object_terms")) if _clean_text(x)],
            "evidence_phrase": _clean_text(d.get("evidence_phrase")),
            "confidence": _clean_text(d.get("confidence")),
        })
        if review:
            review_records.append({
                "evidence_id": eid,
                "tc_eligibility": _clean_text(review.get("tc_eligibility")),
                "functional_entity_class": _clean_text(review.get("functional_entity_class")),
                "open_world_label": _clean_text(review.get("open_world_label")),
                "visual_state": _clean_text(review.get("visual_state")),
                "candidate_mechanisms": [_clean_text(x) for x in _as_list(review.get("candidate_mechanisms")) if _clean_text(x)],
                "candidate_functions": [_clean_text(x) for x in _as_list(review.get("candidate_functions")) if _clean_text(x)],
                "driving_relevance": _clean_text(review.get("driving_relevance")),
                "visual_trigger_reason": _clean_text(review.get("visual_trigger_reason")),
                "review_confidence": _clean_text(review.get("review_confidence")),
            })
        eligibility = _clean_text(review.get("tc_eligibility"))
        admissibility = "admissible" if eligibility == "eligible" else ("audit_only" if eligibility == "audit_only" else "rejected")
        element = {
            "area": _clean_text(d.get("region")),
            "anchor_terms": _dedup([_clean_text(d.get("visible_anchor"))] + [_clean_text(x) for x in _as_list(d.get("object_terms"))], max_n=6),
            "state_terms": [_clean_text(d.get("visible_state"))],
            "cue_terms": [_clean_text(x) for x in _as_list(d.get("visual_cues")) if _clean_text(x)],
            "entity_terms": [_clean_text(x) for x in _as_list(d.get("object_terms")) if _clean_text(x)],
        }
        item = {
            "evidence_id": eid,
            "source_ref": f"image_direct_{eid}",
            "source_bucket": "direct_image",
            "region": _clean_text(d.get("region")),
            "raw_visual_claim": _clean_text(d.get("evidence_phrase")),
            "functional_entity_class": _clean_text(review.get("functional_entity_class")),
            "open_world_label": _clean_text(review.get("open_world_label") or d.get("visible_anchor")),
            "visual_state": _clean_text(review.get("visual_state")),
            "degradation_mechanisms": [_clean_text(x) for x in _as_list(review.get("candidate_mechanisms")) if _clean_text(x)],
            "driving_relevance": _clean_text(review.get("driving_relevance")),
            "affected_driving_question_candidates": [
                _clean_text(x) for x in _as_list(review.get("candidate_functions")) if _clean_text(x)
            ],
            "confidence_label": _clean_text(review.get("review_confidence")),
            "w1_visual_evidence": {
                "visible_anchor": _clean_text(d.get("visible_anchor")),
                "visible_state": _clean_text(d.get("visible_state")),
                "visual_cues": [_clean_text(x) for x in _as_list(d.get("visual_cues")) if _clean_text(x)],
                "object_terms": [_clean_text(x) for x in _as_list(d.get("object_terms")) if _clean_text(x)],
                "confidence": _clean_text(d.get("confidence")),
            },
            "w1_tc_eligibility_review": review,
            **element,
            "element_evidence": element,
            "w1_admissibility": admissibility,
            "w1_admissibility_reasons": [_clean_text(review.get("visual_trigger_reason"))],
            "eligible_for_tc": eligibility == "eligible",
            "eligibility_reason": _clean_text(review.get("visual_trigger_reason")),
        }
        items.append(item)

    eligible_items = [x for x in items if bool(x.get("eligible_for_tc"))]
    context_only_items = [x for x in items if _clean_text(x.get("driving_relevance")) == "context_only"]
    admissibility_counts: Dict[str, int] = {}
    for item in items:
        disposition = _clean_text(item.get("w1_admissibility")) or "missing"
        admissibility_counts[disposition] = admissibility_counts.get(disposition, 0) + 1
    w1_admissibility_audit = [
        {
            "evidence_id": _clean_text(item.get("evidence_id")),
            "source_ref": _clean_text(item.get("source_ref")),
            "region": _clean_text(item.get("region")),
            "functional_entity_class": _clean_text(item.get("functional_entity_class")),
            "visual_state": _clean_text(item.get("visual_state")),
            "degradation_mechanisms": _as_list(item.get("degradation_mechanisms")),
            "driving_relevance": _clean_text(item.get("driving_relevance")),
            "affected_driving_question_candidates": _as_list(item.get("affected_driving_question_candidates")),
            "w1_admissibility": _clean_text(item.get("w1_admissibility")),
            "w1_admissibility_reasons": _as_list(item.get("w1_admissibility_reasons")),
            "eligible_for_tc": bool(item.get("eligible_for_tc")),
        }
        for item in items
    ]
    return {
        "schema_version": "w1_evidence_ledger_v3",
        "w1_visual_evidence_items": visual_items,
        "w1_tc_eligibility_review": review_records,
        "reviewed_w1_trace_items": items,
        # Compatibility alias for existing readers during this refactor.
        "w1_evidence_items": items,
        "w1_element_evidence_items": [
            {
                "evidence_id": _clean_text(item.get("evidence_id")),
                **_as_dict(item.get("element_evidence")),
            }
            for item in items
        ],
        "tc_eligible_evidence_items": eligible_items,
        "w1_admissibility_audit": w1_admissibility_audit,
        "ledger_meta": {
            "num_evidence": len(items),
            "num_tc_eligible": len(eligible_items),
            "num_context_only": len(context_only_items),
            "w1_admissibility_distribution": admissibility_counts,
            "created_at_unix": time.time(),
            "source": "direct_vlm_w1_evidence_ledger",
            "primary_source": "image",
            "legacy_python_semantic_conversion": False,
            "w1_output_policy": "pure_visual_w1_plus_llm_tc_eligibility_review",
            "w1_evidence_items_compat_alias": "reviewed_w1_trace_items",
            "validation": validation,
            "eligibility_review_validation": eligibility_validation or {},
            **meta,
        },
    }


def review_w1_for_tc_eligibility_with_llm(
    w1_visual_obj: Dict[str, Any],
    image_url: str = "",
    image_file: str = "",
    model: str = "",
    api_key: str = "",
    temperature: float = 0.05,
    max_retries: int = 3,
) -> Tuple[Dict[str, Any], Dict[str, Any], List[Any]]:
    image_ref = image_file or image_url
    w1_ids = [_clean_text(x.get("evidence_id")) for x in _as_list(w1_visual_obj.get("w1_evidence_items")) if _clean_text(_as_dict(x).get("evidence_id"))]
    empty = {"schema_version": "w1_tc_eligibility_review_v1", "reviewed_w1": []}
    if not api_key or not image_ref or not w1_ids:
        validation = validate_w1_tc_eligibility_review(empty, w1_ids)
        return empty, validation, ["missing_api_image_or_w1_for_eligibility_review"]
    try:
        from sotif_teacher_V13_challenge_module import _call_qwen_text, _parse_json_lenient  # type: ignore
    except Exception as exc:
        validation = validate_w1_tc_eligibility_review(empty, w1_ids)
        return empty, validation, [repr(exc)]

    errors: List[Any] = []
    prompt_payload = _w1_tc_eligibility_prompt_payload(w1_visual_obj)
    prompt = W1_TC_ELIGIBILITY_REVIEW_PROMPT + "\n\nINPUT_JSON=\n" + json.dumps(prompt_payload, ensure_ascii=False, indent=2)
    last_obj: Dict[str, Any] = empty
    last_validation: Dict[str, Any] = validate_w1_tc_eligibility_review(empty, w1_ids)
    for _ in range(max(1, int(max_retries or 0) + 1)):
        try:
            raw = _call_qwen_text(
                prompt,
                model=model,
                api_key=api_key,
                temperature=temperature,
                max_tokens=3200,
                image_ref=image_ref,
            )
            obj = _parse_json_lenient(raw)
            validation = validate_w1_tc_eligibility_review(obj, w1_ids)
            last_obj = obj
            last_validation = validation
            if validation.get("valid"):
                return obj, validation, errors
            errors.append(validation)
            repair_obj, repair_validation, repair_errors = repair_w1_tc_eligibility_review_with_llm(
                w1_visual_obj,
                obj,
                validation,
                image_url=image_url,
                image_file=image_file,
                model=model,
                api_key=api_key,
                temperature=temperature,
                max_retries=2,
            )
            if repair_errors:
                errors.append({"llm_repair_errors": repair_errors})
            last_obj = repair_obj if repair_validation.get("valid") else last_obj
            last_validation = repair_validation if repair_validation.get("valid") else last_validation
            if repair_validation.get("valid"):
                return repair_obj, repair_validation, errors
            invalid_repair_base_obj = repair_obj if _as_list(_as_dict(repair_obj).get("reviewed_w1")) else obj
            invalid_repair_base_validation = repair_validation if _as_list(_as_dict(repair_obj).get("reviewed_w1")) else validation
            invalid_repair_obj, invalid_repair_validation, invalid_repair_errors = repair_invalid_w1_tc_review_records_with_llm(
                w1_visual_obj,
                invalid_repair_base_obj,
                invalid_repair_base_validation,
                image_url=image_url,
                image_file=image_file,
                model=model,
                api_key=api_key,
                temperature=temperature,
                max_retries=1,
            )
            if invalid_repair_errors:
                errors.append({"llm_invalid_record_repair_errors": invalid_repair_errors})
            last_obj = invalid_repair_obj if invalid_repair_validation.get("valid") else last_obj
            last_validation = invalid_repair_validation if invalid_repair_validation.get("valid") else last_validation
            if invalid_repair_validation.get("valid"):
                return invalid_repair_obj, invalid_repair_validation, errors
            prompt = _build_w1_tc_eligibility_repair_prompt(w1_visual_obj, obj, validation)
        except Exception as exc:
            errors.append(repr(exc))
            time.sleep(0.2)
    errors.append({
        "partial_accept": False,
        "policy": "complete_w1_tc_eligibility_review_required_no_partial_acceptance",
        "last_validation": last_validation,
    })
    validation = validate_w1_tc_eligibility_review(empty, w1_ids)
    return empty, validation, errors


def build_evidence_ledger_with_vlm(
    image_url: str = "",
    image_file: str = "",
    model: str = "",
    api_key: str = "",
    temperature: float = 0.05,
    max_retries: int = 1,
) -> Dict[str, Any]:
    """Generate the W1 evidence ledger directly from the driving image.

    Python only validates structure and trace consistency. It does not infer
    mechanisms, entity classes, operational questions, or admissibility labels.
    """
    image_ref = image_file or image_url
    if not api_key:
        return _empty_direct_w1_ledger(
            "llm_disabled_no_legacy_w1_conversion",
            "Direct VLM W1 evidence ledger generation requires DASHSCOPE_API_KEY.",
        )
    if not image_ref:
        return _empty_direct_w1_ledger(
            "missing_image_no_legacy_w1_conversion",
            "Direct VLM W1 evidence ledger generation requires IMAGE_URL or IMAGE_FILE.",
        )
    try:
        from sotif_teacher_V13_challenge_module import _call_qwen_text, _parse_json_lenient  # type: ignore
    except Exception as exc:
        return _empty_direct_w1_ledger(
            "direct_w1_vlm_client_unavailable_no_fallback",
            "Could not import the shared VLM JSON caller.",
            [repr(exc)],
        )

    errors: List[Any] = []
    prompt = DIRECT_W1_EVIDENCE_LEDGER_PROMPT
    for attempt in range(max(1, int(max_retries or 0) + 1)):
        try:
            raw = _call_qwen_text(
                prompt,
                model=model,
                api_key=api_key,
                temperature=temperature,
                max_tokens=4200,
                image_ref=image_ref,
            )
            obj = _parse_json_lenient(raw)
            validation = validate_direct_w1_evidence_ledger(obj)
            if validation.get("valid"):
                eligibility_review, eligibility_validation, eligibility_errors = review_w1_for_tc_eligibility_with_llm(
                    obj,
                    image_url=image_url,
                    image_file=image_file,
                    model=model,
                    api_key=api_key,
                    temperature=temperature,
                    max_retries=max_retries,
                )
                if not eligibility_validation.get("valid"):
                    errors.append({"eligibility_review": eligibility_validation, "errors": eligibility_errors})
                    return _blocked_w1_ledger_from_visual_obj(
                        obj,
                        validation,
                        "direct_vlm_w1_tc_eligibility_review_failed_no_fallback",
                        "Direct VLM W1 visual evidence was generated, but the LLM W1-to-TC eligibility review failed structural validation.",
                        errors,
                    )
                return _direct_w1_obj_to_ledger(
                    obj,
                    validation,
                    {
                        "num_generation_attempts": attempt + 1,
                        "repair_policy": "llm_retry_only_no_python_semantic_fill",
                        "w1_tc_eligibility_review_source": "llm",
                    },
                    eligibility_review=eligibility_review,
                    eligibility_validation=eligibility_validation,
                )
            errors.append(validation)
            prompt = (
                DIRECT_W1_EVIDENCE_LEDGER_PROMPT
                + "\n\nYour previous output failed structural validation. "
                + "Regenerate the complete JSON from the image. Do not ask Python to fill fields. "
                + "Validation errors:\n"
                + json.dumps(validation, ensure_ascii=False, indent=2)
            )
        except Exception as exc:
            errors.append(repr(exc))
            time.sleep(0.2)
    return _empty_direct_w1_ledger(
        "direct_vlm_w1_generation_failed_no_fallback",
        "Direct VLM W1 ledger generation failed structural validation; no legacy conversion was used.",
        errors,
    )


def _region_family(region: str) -> str:
    r = _clean_text(region)
    if r in {"front_left", "front_center", "front_right"}:
        return "front"
    if r in {"left_adjacent_lane", "right_adjacent_lane"}:
        return "adjacent_lane"
    if r in {"left_roadside", "right_roadside"}:
        return "roadside"
    return r or "global_scene"


def _regions_related(a: str, b: str) -> bool:
    if a == b:
        return True
    fa = _region_family(a)
    fb = _region_family(b)
    if fa == fb:
        return True
    return {fa, fb} in [
        {"front", "adjacent_lane"},
        {"front", "roadside"},
        {"adjacent_lane", "roadside"},
    ]


def build_w1_regional_synthesis(evidence_ledger: Dict[str, Any]) -> List[Dict[str, Any]]:
    """Build traceable region summaries from atomic W1 records.

    The summaries are derived context for TC generation. They never replace
    atomic W1 IDs and cannot introduce untraceable entities.
    """
    items = _reviewed_w1_items(evidence_ledger)
    by_region: Dict[str, List[Dict[str, Any]]] = {}
    for item in items:
        region = _clean_text(item.get("region")) or "global_scene"
        by_region.setdefault(region, []).append(item)

    out: List[Dict[str, Any]] = []
    for region, region_items in sorted(by_region.items()):
        source_ids = [_clean_text(x.get("evidence_id")) for x in region_items if _clean_text(x.get("evidence_id"))]
        mentions = []
        for item in region_items:
            mentions.append({
                "entity_class": _clean_text(item.get("functional_entity_class")),
                "source_w1_id": _clean_text(item.get("evidence_id")),
                "mention": _clean_text(item.get("open_world_label") or item.get("raw_visual_claim"))[:160],
                "admissibility": _clean_text(item.get("w1_admissibility")),
            })
        relation_items = []
        for i, left in enumerate(region_items):
            for right in region_items[i + 1:]:
                left_id = _clean_text(left.get("evidence_id"))
                right_id = _clean_text(right.get("evidence_id"))
                if not left_id or not right_id:
                    continue
                relation_items.append({
                    "subject_w1": left_id,
                    "relation": "co_observed_region_context",
                    "object_w1": right_id,
                    "relation_basis": "same_region_trace_pair_no_python_semantic_label",
                })
        entities = _dedup([m["entity_class"] for m in mentions if m.get("entity_class")], max_n=8)
        questions = _dedup([q for item in region_items for q in _as_list(item.get("affected_driving_question_candidates"))], max_n=8)
        mechanisms = _dedup([m for item in region_items for m in _as_list(item.get("degradation_mechanisms"))], max_n=8)
        summary = (
            f"{region}: entities={entities}; questions={questions}; "
            f"mechanisms={mechanisms}; source_w1_ids={source_ids}"
        )
        out.append({
            "region": region,
            "summary": summary,
            "source_w1_ids": source_ids,
            "entity_mentions": mentions,
            "entity_relations": relation_items,
            "sotif_relevant_patterns": [],
            "semantic_policy": "trace_only_no_python_pattern_inference",
            "traceability_status": "fully_traceable" if source_ids else "untraceable",
        })
    return out


def build_w1_interaction_graph(evidence_ledger: Dict[str, Any], max_edges: int = 60) -> List[Dict[str, Any]]:
    items = _reviewed_w1_items(evidence_ledger)
    candidates = [
        item for item in items
        if _clean_text(item.get("w1_admissibility")) in {"admissible", "audit_only"}
        and _clean_text(item.get("functional_entity_class")) not in {"", "background_artifact"}
    ]
    out: List[Dict[str, Any]] = []
    for i, left in enumerate(candidates):
        for right in candidates[i + 1:]:
            left_id = _clean_text(left.get("evidence_id"))
            right_id = _clean_text(right.get("evidence_id"))
            if not left_id or not right_id:
                continue
            if not (
                _clean_text(left.get("w1_admissibility")) == "admissible"
                or _clean_text(right.get("w1_admissibility")) == "admissible"
            ):
                continue
            if not _regions_related(_clean_text(left.get("region")), _clean_text(right.get("region"))):
                continue
            out.append({
                "source_w1": left_id,
                "target_w1": right_id,
                "relation_type": "trace_context_pair",
                "relation_basis": [
                    "same_or_related_region",
                    "no_python_semantic_pair_label",
                ],
                "supports_composite_tc": False,
                "semantic_policy": "LLM_must_judge_composite_TC_from_image_and_W1_trace",
            })
    out.sort(key=lambda edge: (_clean_text(edge.get("source_w1")), _clean_text(edge.get("target_w1"))))
    if max_edges > 0 and len(out) > max_edges:
        for edge in out[max_edges:]:
            edge["not_selected_for_composite_budget"] = True
        return out[:max_edges]
    return out


# ============================================================
# 2. TC normalization and generation wrapper
# ============================================================

def _evidence_by_id(evidence_ledger: Dict[str, Any]) -> Dict[str, Dict[str, Any]]:
    return {
        _clean_text(item.get("evidence_id")): _as_dict(item)
        for item in _reviewed_w1_items(evidence_ledger)
        if _clean_text(_as_dict(item).get("evidence_id"))
    }


def _w1_is_admissible_for_tc(evidence_item: Dict[str, Any]) -> bool:
    disposition = _clean_text(evidence_item.get("w1_admissibility"))
    if disposition:
        return disposition == "admissible"
    return bool(evidence_item.get("eligible_for_tc"))


def _normalize_confidence_label(label: Any) -> str:
    s = _clean_text(label).lower()
    if s in TC_CONFIDENCE_LABELS:
        return s
    if s in {"high", "certain", "clear"}:
        return "confirmed"
    if s in {"medium", "likely"}:
        return "probable"
    if s in {"low", "weak"}:
        return "possible"
    return "possible"


def _normalize_severity_label(label: Any, mechanisms: List[str]) -> str:
    s = _clean_text(label).lower()
    if s in TC_SEVERITY_LABELS:
        return s
    if any(m in mechanisms for m in ["partial_occlusion", "glare", "low_light", "haze_visibility"]):
        return "medium"
    return "low"


def _build_soft_ontology_annotation(
    question: str,
    entity_class: str,
    scope: str,
    mechanisms: Sequence[Any],
    cited_ids: Sequence[Any],
    raw_tc: Dict[str, Any],
) -> Dict[str, Any]:
    """Preserve model-provided SOTIF-chain slots without Python semantic filling."""
    explicit_field_names = [
        "affected_entity_or_scene_element",
        "locality_or_region",
        "perception_function_hint",
        "functional_perception_impact",
        "mechanism_family",
        "triggering_source",
        "influenced_perception_stage",
        "triggering_effect",
    ]
    fields = {
        "affected_entity_or_scene_element": _clean_text(raw_tc.get("affected_entity_or_scene_element")),
        "locality_or_region": _clean_text(raw_tc.get("locality_or_region")),
        "perception_function_hint": _clean_text(raw_tc.get("perception_function_hint")),
        "functional_perception_impact": _clean_text(raw_tc.get("functional_perception_impact") or raw_tc.get("functional_impact")),
    }
    missing = [name for name, value in fields.items() if not _clean_text(value)]
    if not _as_list(raw_tc.get("mechanism_family")):
        missing.append("mechanism_family")
    for name in ["triggering_source", "influenced_perception_stage", "triggering_effect"]:
        if not _clean_text(raw_tc.get(name)):
            missing.append(name)
    joined_annotation = " ".join(
        [_clean_text(raw_tc.get(name)) for name in explicit_field_names if name != "mechanism_family"]
        + [_clean_text(x) for x in _as_list(raw_tc.get("mechanism_family"))]
    )
    invalid_reasons = ["annotation_mentions_pl_name"] if "PL_" in joined_annotation else []
    if invalid_reasons or not cited_ids or missing:
        status = "invalid_or_missing"
    else:
        status = "model_explicit"
    return {
        **fields,
        "mechanism_family": _dedup([_clean_text(x) for x in _as_list(raw_tc.get("mechanism_family"))], max_n=4),
        "ontology_annotations": {
            "triggering_source": _clean_text(raw_tc.get("triggering_source")),
            "influenced_perception_stage": _clean_text(raw_tc.get("influenced_perception_stage")),
            "triggering_effect": _clean_text(raw_tc.get("triggering_effect")),
            "annotation_confidence": status,
        },
        "ontology_annotation_status": status,
        "missing_annotation_fields": _dedup(missing, max_n=12),
        "ontology_annotation_source": status,
        "ontology_annotation_invalid_reasons": invalid_reasons,
    }


def _is_template_tc_statement(text: str) -> bool:
    t = _clean_text(text).lower()
    if not t:
        return True
    return (
        "degradation_evidence" in t
        or re.match(r"^[a-z_, ]+ affects [a-z_]+ for ", t) is not None
        or re.match(r"^[a-z_, ]+ across .* may affect [a-z_]+ for .* through interactions among ", t) is not None
        or " through interactions among " in t
    )


def _tc_text_quality(text: str) -> str:
    if not _clean_text(text):
        return "missing"
    if _is_template_tc_statement(text):
        return "template_like"
    return "image_specific"


def normalize_tc_record(raw_tc: Dict[str, Any], idx: int, evidence_ledger: Dict[str, Any]) -> Dict[str, Any]:
    evidence_lookup = _evidence_by_id(evidence_ledger)
    source_desc = _clean_text(
        raw_tc.get("description")
        or raw_tc.get("challenge_text")
        or raw_tc.get("tc_statement")
        or raw_tc.get("tc_text")
        or raw_tc.get("visible_condition")
    )
    cited = _as_list(
        raw_tc.get("cited_w1_evidence")
        or raw_tc.get("cited_evidence_ids")
        or raw_tc.get("support_w1")
        or raw_tc.get("direct_support_w1")
        or raw_tc.get("evidence_ids")
        or raw_tc.get("evidence_refs")
    )
    cited = _dedup(cited + _as_list(raw_tc.get("direct_support_w1")), max_n=12)
    cited_ids = [_clean_text(x) for x in cited if _clean_text(x) in evidence_lookup]

    # If the old module cites canonical ER/EO/EN refs instead of W1_E IDs, project them to W1_E IDs.
    if not cited_ids:
        source_to_w1 = {
            _clean_text(item.get("source_ref")): _clean_text(item.get("evidence_id"))
            for item in _reviewed_w1_items(evidence_ledger)
        }
        for x in cited:
            mapped = source_to_w1.get(_clean_text(x))
            if mapped:
                cited_ids.append(mapped)
    cited_ids = _dedup(cited_ids, max_n=8)
    non_admissible_context_ids = [
        eid for eid in cited_ids
        if eid in evidence_lookup and not _w1_is_admissible_for_tc(evidence_lookup.get(eid, {}))
    ]
    cited_ids = [
        eid for eid in cited_ids
        if eid in evidence_lookup and _w1_is_admissible_for_tc(evidence_lookup.get(eid, {}))
    ]

    sotif_chain = _as_dict(raw_tc.get("sotif_chain"))
    chain_questions = _primary_function_names(sotif_chain)
    raw_questions = (
        chain_questions
        or _as_list(raw_tc.get("affected_operational_questions") or raw_tc.get("affected_functions") or raw_tc.get("affected_questions"))
    )
    question_candidates = _dedup(
        [_clean_text(q) for q in raw_questions if _clean_text(q)]
        + [_clean_text(raw_tc.get("affected_operational_question"))],
        max_n=8,
    )
    question = next((q for q in question_candidates if q in OPERATIONAL_QUESTIONS), "")
    secondary_questions = [q for q in question_candidates if q in OPERATIONAL_QUESTIONS and q != question]
    entity_class = _clean_text(raw_tc.get("affected_entity_class"))
    if entity_class not in FUNCTIONAL_ENTITY_CLASSES:
        entity_class = ""
    scope = _clean_text(raw_tc.get("scope"))
    if scope not in REGION_SECTORS:
        scope = ""
    mechanisms = _as_list(raw_tc.get("mechanisms") or raw_tc.get("degradation_mechanisms"))
    mechanisms = _dedup([m for m in mechanisms if _clean_text(m) in MECHANISM_TAGS], max_n=4)
    immediacy = _clean_text(raw_tc.get("immediacy"))
    relevance = _clean_text(raw_tc.get("driving_relevance"))

    label = _clean_text(raw_tc.get("open_world_entity_label"))

    tc_statement = _clean_text(raw_tc.get("tc_statement") or raw_tc.get("tc_text") or raw_tc.get("visible_condition")) or source_desc
    tc_text_quality = _clean_text(raw_tc.get("tc_text_quality")) or _tc_text_quality(tc_statement)
    tc_id = _clean_text(raw_tc.get("tc_id") or raw_tc.get("challenge_id")) or f"TC_{idx:02d}"
    if not tc_id.startswith("TC_"):
        tc_id = f"TC_{idx:02d}"

    confidence = _normalize_confidence_label(raw_tc.get("confidence_label") or raw_tc.get("confidence"))
    severity = _normalize_severity_label(raw_tc.get("severity_label") or raw_tc.get("severity"), mechanisms)
    self_consistency = _clip01(float(raw_tc.get("self_consistency_score", raw_tc.get("agreement_rate", 1.0))))
    missing_model_fields: List[str] = []
    if not question:
        missing_model_fields.append("affected_operational_question")
    if not entity_class:
        missing_model_fields.append("affected_entity_class")
    if not scope:
        missing_model_fields.append("scope")
    if not mechanisms:
        missing_model_fields.append("mechanisms")
    if not immediacy:
        missing_model_fields.append("immediacy")
    if relevance not in W1_DRIVING_RELEVANCE_LABELS:
        missing_model_fields.append("driving_relevance")
    if not label:
        missing_model_fields.append("open_world_entity_label")
    soft_ontology = _build_soft_ontology_annotation(
        question=question,
        entity_class=entity_class,
        scope=scope,
        mechanisms=mechanisms,
        cited_ids=cited_ids,
        raw_tc=raw_tc,
    )

    return {
        "tc_id": tc_id,
        "tc_statement": tc_statement,
        "visible_condition": _clean_text(raw_tc.get("visible_condition") or raw_tc.get("tc_text") or tc_statement),
        # Backward-compatible aliases expected by older V13 functions.
        "description": tc_statement,
        "challenge_text": tc_statement,
        "challenge_type": _clean_text(raw_tc.get("challenge_type")),
        "affected_operational_question": question,
        "affected_operational_questions": _dedup([question] + secondary_questions, max_n=8),
        "affected_functions": _dedup([question] + secondary_questions, max_n=8),
        "secondary_questions": secondary_questions,
        "affected_entity_class": entity_class,
        "open_world_entity_label": label[:120],
        "scope": scope,
        "immediacy": immediacy,
        "mechanisms": mechanisms,
        "driving_relevance": relevance,
        "cited_w1_evidence": cited_ids,
        "cited_evidence_ids": cited_ids,
        "support_w1": cited_ids,
        "direct_support_w1": [
            eid for eid in _dedup(_as_list(raw_tc.get("direct_support_w1")), max_n=8)
            if eid in evidence_lookup
        ],
        "context_support_w1": _dedup(non_admissible_context_ids + [
            eid for eid in _dedup(_as_list(raw_tc.get("context_support_w1")), max_n=8)
            if eid in evidence_lookup
        ], max_n=12),
        "w1_support_status": _clean_text(raw_tc.get("w1_support_status")) or ("supported" if cited_ids else "unsupported"),
        "group_id": _clean_text(raw_tc.get("group_id") or raw_tc.get("visual_trigger_group_id")),
        "visual_trigger_group_id": _clean_text(raw_tc.get("visual_trigger_group_id") or raw_tc.get("group_id")),
        "visual_trigger_condition": _clean_text(raw_tc.get("visual_trigger_condition") or raw_tc.get("visible_condition") or raw_tc.get("condition_text") or tc_statement),
        "region_span": _dedup(_as_list(raw_tc.get("region_span")) or _as_list(raw_tc.get("region_scope")), max_n=8),
        "visible_objects": _dedup(_as_list(raw_tc.get("visible_objects")), max_n=8),
        "condition_type": _dedup(_as_list(raw_tc.get("condition_type")), max_n=8),
        "functional_insufficiency_hypothesis": _dedup(
            _as_list(raw_tc.get("functional_insufficiency_hypothesis"))
            or [_clean_text(sotif_chain.get("direct_insufficiency_hypothesis") or sotif_chain.get("functional_insufficiency_hypothesis"))],
            max_n=6,
        ),
        "planning_relevance_hint": _dedup(_as_list(raw_tc.get("planning_relevance_hint")), max_n=6),
        "why_this_is_tc": _clean_text(raw_tc.get("why_this_is_tc")),
        "tc_visual_condition_issues": _tc_visual_condition_issues(raw_tc),
        "confidence_label": confidence,
        "severity_label": severity,
        "severity": severity,
        "self_consistency_score": round(self_consistency, 4),
        "source": _clean_text(raw_tc.get("source")) or "v13_tc_generation",
        "tc_text_quality": tc_text_quality,
        "composition_type": _clean_text(raw_tc.get("composition_type")) or ("multi_w1_same_anchor" if len(cited_ids) >= 2 else "single_w1"),
        "primary_w1_ids": _as_list(raw_tc.get("primary_w1_ids")) or cited_ids[:1],
        "supporting_w1_ids": _as_list(raw_tc.get("supporting_w1_ids")),
        "region_scope": _as_list(raw_tc.get("region_scope")) or ([scope] if scope else []),
        "involved_entities": _as_list(raw_tc.get("involved_entities")) or [entity_class],
        "entity_relations": _as_list(raw_tc.get("entity_relations")),
        "traffic_rule_context": _as_list(raw_tc.get("traffic_rule_context")),
        "sotif_mechanism": _as_list(raw_tc.get("sotif_mechanism")) or mechanisms,
        "perception_failure_hypothesis": _clean_text(raw_tc.get("perception_failure_hypothesis")),
        "expert_rationale_structured": _as_dict(raw_tc.get("expert_rationale_structured")),
        "sotif_chain": sotif_chain,
        "secondary_possible_functions": _secondary_function_records(sotif_chain) or _as_list(raw_tc.get("secondary_possible_functions")),
        "candidate_context_functions": _as_list(raw_tc.get("candidate_context_functions")),
        "iso21448_review": _as_dict(raw_tc.get("iso21448_review")),
        "tc_review_strength": _clean_text(raw_tc.get("tc_review_strength")),
        "merge_source_tc_ids": _as_list(raw_tc.get("merge_source_tc_ids")),
        "semantic_completion_source": "none_python_structural_only",
        "tc_structural_issues": missing_model_fields,
        **soft_ontology,
    }


def generate_tcs_with_existing_module(
    evidence_ledger: Dict[str, Any],
    regional_synthesis: Optional[Sequence[Dict[str, Any]]] = None,
    interaction_graph: Optional[Sequence[Dict[str, Any]]] = None,
    image_url: str = "",
    image_file: str = "",
    model: str = "",
    api_key: str = "",
    num_samples: int = 2,
    temperature: float = 0.3,
    seed: Optional[int] = None,
    include_expert_enumerator: bool = False,
) -> Dict[str, Any]:
    """Call the image-first V13 TC module and normalize its output.

    Rule-generated TC filling and expert-enumerator TC filling are intentionally
    disabled in this wrapper. W1 remains an evidence index; TC prose must come
    from the image-first VLM path.
    """
    raw_result: Dict[str, Any]
    source = "image_first_vlm_tc_generation"
    try:
        from sotif_teacher_V13_challenge_module import generate_challenges_v13  # type: ignore
        raw_result = _call_with_supported_kwargs(
            generate_challenges_v13,
            evidence_ledger=evidence_ledger,
            w1_evidence=evidence_ledger,
            image_url=image_url,
            image_file=image_file,
            model=model,
            api_key=api_key,
            num_samples=num_samples,
            temperature=temperature,
            seed=seed,
        )
        if not isinstance(raw_result, dict):
            raise RuntimeError("generate_challenges_v13 did not return a dict")
        module_meta = _as_dict(raw_result.get("tc_generation_meta"))
        source = _clean_text(module_meta.get("source")) or source
    except Exception as exc:
        raw_result = {
            "schema_version": "tc_generation_v13_evidence_constrained",
            "triggering_conditions": [],
            "challenges": [],
            "reviewed_w1_trace_items": _reviewed_w1_items(evidence_ledger),
            "tc_generation_meta": {
                "source": "tc_module_failed_no_fallback",
                "num_tcs": 0,
                "error": repr(exc),
                "reason": "Image-first VLM TC generation failed; rule-generated TC filling is disabled.",
            },
        }
        source = "tc_module_failed_no_fallback"

    raw_tcs = _as_list(raw_result.get("triggering_conditions")) or _as_list(raw_result.get("challenges"))
    if include_expert_enumerator:
        raw_result.setdefault("tc_generation_meta", {})["ignored_include_expert_enumerator"] = True
        raw_result.setdefault("tc_generation_meta", {})["expert_enumerator_policy"] = "disabled_no_rule_generated_tc"
    norm_tcs = [normalize_tc_record(_as_dict(tc), idx, evidence_ledger) for idx, tc in enumerate(raw_tcs, start=1)]
    # Mark near-duplicates instead of dropping them so boundary examples remain auditable.
    seen_tc_signatures: Dict[Tuple[str, str, str, str, str, str], str] = {}
    for tc in norm_tcs:
        statement_key = re.sub(r"[^a-z0-9 ]", " ", _clean_text(tc.get("tc_statement")).lower())
        statement_key = re.sub(r"\b(detect|detection|observability|visibility)\b", "perception", statement_key)
        statement_key = re.sub(r"\b(boundary|boundaries|lane boundary|road boundary)\b", "road_structure_boundary", statement_key)
        statement_key = re.sub(r"\s+", " ", statement_key.replace("far distance", "far_distance")).strip()
        cited_key = ",".join(sorted(_as_list(tc.get("cited_w1_evidence"))))
        mech_key = ",".join(sorted(_as_list(tc.get("mechanisms"))))
        signature = (
            statement_key[:100],
            _clean_text(tc.get("affected_operational_question")),
            _clean_text(tc.get("affected_entity_class")),
            _clean_text(tc.get("scope")),
            mech_key,
            cited_key,
        )
        if signature in seen_tc_signatures:
            tc["near_duplicate_of"] = seen_tc_signatures[signature]
            tc["duplicate_signature"] = "|".join(signature)
        else:
            seen_tc_signatures[signature] = _clean_text(tc.get("tc_id"))
    for idx, tc in enumerate(norm_tcs, start=1):
        tc["tc_id"] = f"TC_{idx:02d}"
    raw_result["triggering_conditions"] = norm_tcs
    raw_result["challenges"] = norm_tcs
    raw_result["reviewed_w1_trace_items"] = _reviewed_w1_items(evidence_ledger)
    raw_result.setdefault("tc_generation_meta", {})["normalized_count"] = len(norm_tcs)
    raw_result.setdefault("tc_generation_meta", {})["source"] = source
    raw_result.setdefault("tc_generation_meta", {})["include_expert_enumerator"] = bool(include_expert_enumerator)
    return raw_result


# ============================================================
# 3. TC verification and reliability gate
# ============================================================

def _tc_visual_condition_issues(tc: Dict[str, Any]) -> List[str]:
    d = _as_dict(tc)
    text = _clean_text(d.get("tc_statement") or d.get("visible_condition") or d.get("description"))
    issues: List[str] = []
    if not text:
        issues.append("missing_visible_condition")
    functions = _as_list(d.get("affected_functions") or d.get("affected_operational_questions"))
    if not [_clean_text(x) for x in functions if _clean_text(x) in OPERATIONAL_QUESTIONS]:
        issues.append("tc_without_affected_functions")
    if not _as_list(d.get("functional_insufficiency_hypothesis")) and not _clean_text(d.get("why_this_is_tc")):
        issues.append("tc_without_functional_insufficiency_hypothesis")
    return _dedup(issues, max_n=12)


def verify_tcs_against_evidence(
    tcs: Sequence[Dict[str, Any]],
    evidence_ledger: Dict[str, Any],
    llm_verify_fn: Optional[Callable[[Dict[str, Any], List[Dict[str, Any]]], Dict[str, Any]]] = None,
) -> Dict[str, Any]:
    """Verify whether each TC is supported by its cited evidence.

    Deterministic checks run first. An optional llm_verify_fn can be injected later,
    but this module does not force a new LLM dependency.
    """
    evidence_lookup = _evidence_by_id(evidence_ledger)
    reports: List[Dict[str, Any]] = []
    for tc in tcs:
        d = _as_dict(tc)
        tc_id = _clean_text(d.get("tc_id"))
        cited = [_clean_text(x) for x in _as_list(d.get("cited_w1_evidence"))]
        existing = [eid for eid in cited if eid in evidence_lookup]
        missing = [eid for eid in cited if eid not in evidence_lookup]
        tc_source = _clean_text(d.get("source"))
        tc_quality = _clean_text(d.get("tc_text_quality")) or _tc_text_quality(_clean_text(d.get("tc_statement") or d.get("description")))
        tc_questions = _dedup(
            [_clean_text(d.get("affected_operational_question"))]
            + [_clean_text(q) for q in _as_list(d.get("affected_operational_questions"))],
            max_n=8,
        )
        affected_functions = _dedup(
            tc_questions + [_clean_text(q) for q in _as_list(d.get("affected_functions"))],
            max_n=8,
        )
        has_question = any(q in OPERATIONAL_QUESTIONS for q in tc_questions)
        has_affected_function = any(q in OPERATIONAL_QUESTIONS for q in affected_functions)
        has_mechanism = bool(_as_list(d.get("mechanisms")))
        has_functional_hypothesis = bool(_as_list(d.get("functional_insufficiency_hypothesis")) or _clean_text(d.get("why_this_is_tc")))
        no_pl_mention = "PL_" not in _clean_text(d.get("tc_statement") or d.get("description"))
        cited_records = [evidence_lookup[eid] for eid in existing]

        structural_errors: List[str] = []
        if not cited:
            structural_errors.append("missing_w1_citation")
        if missing:
            structural_errors.append("nonexistent_w1_citation")
        if not existing:
            structural_errors.append("no_verified_cited_evidence")
        primary_ids = [_clean_text(x) for x in _as_list(d.get("primary_w1_ids"))] or existing[:1]
        primary_existing = [eid for eid in primary_ids if eid in evidence_lookup]
        primary_non_admissible = [
            eid for eid in primary_existing
            if not _w1_is_admissible_for_tc(evidence_lookup.get(eid, {}))
        ]
        supporting_non_admissible = [
            eid for eid in existing
            if eid not in primary_ids and not _w1_is_admissible_for_tc(evidence_lookup.get(eid, {}))
        ]
        if not any(_w1_is_admissible_for_tc(evidence_lookup.get(eid, {})) for eid in primary_existing):
            structural_errors.append("no_admissible_primary_w1")
        if primary_non_admissible:
            structural_errors.append("primary_w1_not_admissible_for_tc")
        if not has_question:
            structural_errors.append("missing_or_invalid_operational_question")
        if not has_affected_function:
            structural_errors.append("missing_affected_function")
        if not has_functional_hypothesis:
            structural_errors.append("missing_functional_insufficiency_hypothesis")
        if not has_mechanism:
            structural_errors.append("missing_mechanism")
        if not no_pl_mention:
            structural_errors.append("tc_mentions_pl_label")
        if tc_quality in {"missing", "template_like"}:
            structural_errors.append(f"tc_text_{tc_quality}")
        structural_errors.extend(_as_list(d.get("tc_visual_condition_issues")) or _tc_visual_condition_issues(d))
        if tc_source in {"rule_generated_from_evidence_ledger", "rule_generated_tc_fill", "expert_sotif_tc_enumerator"}:
            structural_errors.append("tc_source_not_vlm_generated")

        # Evidence overlap check: TC mechanisms/question should overlap cited evidence.
        cited_mechs = _dedup([m for rec in cited_records for m in _as_list(rec.get("degradation_mechanisms"))])
        tc_mechs = _as_list(d.get("mechanisms"))
        mechanism_overlap = bool(set(cited_mechs).intersection(set(tc_mechs))) if tc_mechs else False
        cited_questions = _dedup([q for rec in cited_records for q in _as_list(rec.get("affected_driving_question_candidates"))])
        question_overlap = bool(set(tc_questions).intersection(set(cited_questions))) if cited_questions else False
        if existing and not mechanism_overlap:
            structural_errors.append("tc_mechanism_not_supported_by_cited_evidence")
        if existing and not question_overlap:
            # This is not always fatal because TC may abstract across evidence, but it indicates partial support.
            structural_errors.append("tc_question_not_directly_supported_by_cited_evidence")

        if not existing or any(e in structural_errors for e in [
            "missing_w1_citation",
            "nonexistent_w1_citation",
            "no_verified_cited_evidence",
            "missing_affected_function",
            "missing_functional_insufficiency_hypothesis",
            "tc_mentions_pl_label",
            "tc_text_missing",
            "tc_text_template_like",
            "tc_source_not_vlm_generated",
            "no_admissible_primary_w1",
            "primary_w1_not_admissible_for_tc",
        ]):
            support_label = "unsupported"
            verification_pass = False
        elif mechanism_overlap and question_overlap and not structural_errors:
            support_label = "fully_supported"
            verification_pass = True
        else:
            support_label = "partially_supported"
            verification_pass = True

        llm_report: Dict[str, Any] = {}
        if llm_verify_fn is not None and verification_pass:
            try:
                llm_report = _as_dict(llm_verify_fn(d, cited_records))
                llm_label = _clean_text(llm_report.get("support_label"))
                if llm_label in {"fully_supported", "partially_supported", "unsupported"}:
                    support_label = llm_label
                    verification_pass = llm_label != "unsupported"
            except Exception as exc:
                llm_report = {"llm_verifier_error": repr(exc)}

        support_score_label = {
            "fully_supported": "high",
            "partially_supported": "medium",
            "unsupported": "none",
        }.get(support_label, "none")

        reports.append({
            "tc_id": tc_id,
            "support_label": support_label,
            "support_score_label": support_score_label,
            "verified_cited_evidence": existing,
            "missing_evidence": missing,
            "primary_non_admissible_cited_evidence": primary_non_admissible,
            "supporting_non_admissible_cited_evidence": supporting_non_admissible,
            "over_claimed_terms": [],
            "structural_errors": structural_errors,
            "conflict_items": [],
            "ignorance_items": [],
            "verification_pass": verification_pass,
            "verification_reason": "; ".join(structural_errors) if structural_errors else "structural evidence checks passed",
            "llm_verifier_report": llm_report,
        })

    return {
        "schema_version": "tc_verification_report_v1",
        "tc_verification": reports,
        "summary": {
            "num_tcs": len(reports),
            "num_verified": sum(1 for r in reports if r.get("verification_pass")),
            "num_unsupported": sum(1 for r in reports if r.get("support_label") == "unsupported"),
        },
    }


def _detect_tc_conflicts(tcs: Sequence[Dict[str, Any]]) -> Dict[str, List[str]]:
    """Simple conflict detector across same/similar TC statements.

    It flags repeated normalized statements with inconsistent scope/entity/question.
    """
    groups: Dict[str, List[Dict[str, Any]]] = {}
    for tc in tcs:
        text = re.sub(r"\s+", " ", _clean_text(tc.get("tc_statement") or tc.get("description")).lower())
        key = re.sub(r"[^a-z0-9 ]", "", text)[:80]
        groups.setdefault(key, []).append(_as_dict(tc))
    conflicts: Dict[str, List[str]] = {}
    for group in groups.values():
        if len(group) < 2:
            continue
        fields = ["scope", "affected_entity_class", "affected_operational_question"]
        for field in fields:
            vals = {_clean_text(g.get(field)) for g in group if _clean_text(g.get(field))}
            if len(vals) > 1:
                for g in group:
                    conflicts.setdefault(_clean_text(g.get("tc_id")), []).append(f"inconsistent_{field}")
    return conflicts


def _functional_impact_assessment(
    tc: Dict[str, Any],
    cited_evidence: Sequence[Dict[str, Any]],
    support_level: str,
    conflict_level: str,
    ignorance_level: str,
) -> Dict[str, Any]:
    """Score whether a TC describes functional perception impact.

    This is deliberately ontology/traceability based rather than scene-keyword
    based. It asks whether a TC is anchored to a perception target, an
    operational question, local W1 evidence, and enough reliable support.
    """
    d = _as_dict(tc)
    entity = _clean_text(d.get("affected_entity_class"))
    question = _clean_text(d.get("affected_operational_question"))
    affected_functions = set(
        _clean_text(x)
        for x in _as_list(d.get("affected_functions") or d.get("affected_operational_questions"))
        if _clean_text(x)
    )
    scope = _clean_text(d.get("scope"))
    mechanisms = _as_list(d.get("mechanisms"))
    relevance = _clean_text(d.get("driving_relevance"))
    conf = _normalize_confidence_label(d.get("confidence_label"))
    severity = _normalize_severity_label(d.get("severity_label") or d.get("severity"), mechanisms)

    target_anchor = 1.0 if entity in FUNCTIONAL_ENTITY_CLASSES and entity not in {"background_artifact"} else 0.0
    if entity in {"visibility_field", "unknown_relevant_object"}:
        target_anchor = 0.65
    question_binding = 1.0 if question in OPERATIONAL_QUESTIONS or affected_functions.intersection(OPERATIONAL_QUESTIONS) else 0.0
    functional_hypothesis = 1.0 if _as_list(d.get("functional_insufficiency_hypothesis")) or _clean_text(d.get("why_this_is_tc")) else 0.0
    mechanism_binding = 1.0 if mechanisms else 0.0
    local_regions = [_clean_text(ev.get("region")) for ev in cited_evidence if _clean_text(ev.get("region"))]
    local_evidence = 1.0 if any(r and r != "global_scene" for r in local_regions) else 0.35 if cited_evidence else 0.0
    evidence_count_score = min(1.0, len(cited_evidence) / 2.0)
    relevance_score = {"critical": 1.0, "supportive": 0.65, "unknown": 0.25, "context_only": 0.0}.get(relevance, 0.25)
    confidence_score = CONFIDENCE_TO_SCORE.get(conf, 0.2)
    severity_score = SEVERITY_TO_SCORE.get(severity, 0.35)
    support_score = {"high": 1.0, "medium": 0.68, "low": 0.35, "none": 0.0}.get(support_level, 0.0)
    uncertainty_penalty = {"low": 0.0, "medium": 0.16, "high": 0.35}.get(ignorance_level, 0.2)
    conflict_penalty = 0.18 if conflict_level != "none" else 0.0

    score = (
        0.16 * target_anchor
        + 0.16 * question_binding
        + 0.12 * mechanism_binding
        + 0.15 * local_evidence
        + 0.12 * evidence_count_score
        + 0.12 * relevance_score
        + 0.09 * confidence_score
        + 0.08 * severity_score
        + 0.10 * support_score
        + 0.08 * functional_hypothesis
        - uncertainty_penalty
        - conflict_penalty
    )
    score = _clip01(score)

    reasons: List[str] = []
    if target_anchor < 0.75:
        reasons.append("weak_target_anchoring")
    if question_binding < 1.0:
        reasons.append("missing_operational_question_binding")
    if functional_hypothesis < 1.0:
        reasons.append("missing_functional_insufficiency_hypothesis")
    if local_evidence < 0.75:
        reasons.append("weak_local_evidence")
    if evidence_count_score < 1.0:
        reasons.append("single_or_sparse_evidence")
    if relevance_score < 0.75:
        reasons.append("supportive_not_critical_relevance")
    if uncertainty_penalty:
        reasons.append(f"{ignorance_level}_ignorance_penalty")
    if conflict_penalty:
        reasons.append("conflict_penalty")

    activation_support = (
        support_level == "high"
        or len(cited_evidence) >= 2
        or relevance == "critical"
        or severity == "high"
    )

    if score >= 0.74 and activation_support and target_anchor >= 0.65 and question_binding and mechanism_binding and functional_hypothesis:
        functional_impact = "strong"
        activation_margin = "active_ready"
    elif score >= 0.56 and activation_support and target_anchor >= 0.55 and question_binding and mechanism_binding and functional_hypothesis:
        functional_impact = "moderate"
        activation_margin = "active_ready"
    elif score >= 0.38:
        functional_impact = "weak"
        activation_margin = "borderline"
    else:
        functional_impact = "none"
        activation_margin = "insufficient"

    return {
        "functional_impact_score": round(score, 4),
        "functional_impact": functional_impact,
        "activation_margin": activation_margin,
        "target_anchoring_score": round(target_anchor, 4),
        "operational_binding_score": round(question_binding, 4),
        "local_evidence_score": round(local_evidence, 4),
        "calibration_reasons": _dedup(reasons, max_n=12),
    }


def apply_support_conflict_ignorance_gate(
    tcs: Sequence[Dict[str, Any]],
    verification_report: Dict[str, Any],
    evidence_ledger: Dict[str, Any],
) -> Dict[str, Any]:
    """Apply a lightweight support/conflict/ignorance reliability gate."""
    verif_by_id = {
        _clean_text(r.get("tc_id")): _as_dict(r)
        for r in _as_list(verification_report.get("tc_verification"))
    }
    evidence_lookup = _evidence_by_id(evidence_ledger)
    conflicts_by_tc = _detect_tc_conflicts(tcs)
    duplicate_of_by_tc: Dict[str, str] = {}
    duplicate_groups: Dict[Tuple[str, str, str, str, str], List[Dict[str, Any]]] = {}
    for tc in tcs:
        d = _as_dict(tc)
        sig = (
            _clean_text(d.get("affected_operational_question")),
            _clean_text(d.get("affected_entity_class")),
            _clean_text(d.get("scope")),
            ",".join(sorted(_clean_text(m) for m in _as_list(d.get("mechanisms")))),
            ",".join(sorted(_clean_text(eid) for eid in _as_list(d.get("cited_w1_evidence")))),
        )
        duplicate_groups.setdefault(sig, []).append(d)
    for group in duplicate_groups.values():
        if len(group) < 2:
            continue
        def _dup_rank(item: Dict[str, Any]) -> Tuple[int, float, float, str]:
            conf_rank = {"confirmed": 3, "probable": 2, "possible": 1, "uncertain": 0}.get(_normalize_confidence_label(item.get("confidence_label")), 0)
            return (
                len(_as_list(item.get("cited_w1_evidence"))),
                float(item.get("self_consistency_score", 0.0) or 0.0),
                float(conf_rank),
                _clean_text(item.get("tc_id")),
            )
        representative = max(group, key=_dup_rank)
        rep_id = _clean_text(representative.get("tc_id"))
        for item in group:
            item_id = _clean_text(item.get("tc_id"))
            if item_id != rep_id:
                duplicate_of_by_tc[item_id] = rep_id
    retained_tcs: List[Dict[str, Any]] = []
    rejected_tcs: List[Dict[str, Any]] = []
    audit_only_tcs: List[Dict[str, Any]] = []
    reliability_records: List[Dict[str, Any]] = []

    for tc in tcs:
        d = dict(_as_dict(tc))
        tc_id = _clean_text(d.get("tc_id"))
        ver = verif_by_id.get(tc_id, {})
        cited = [_clean_text(x) for x in _as_list(d.get("cited_w1_evidence")) if _clean_text(x) in evidence_lookup]
        conf = _normalize_confidence_label(d.get("confidence_label"))
        sc_score = _clip01(float(d.get("self_consistency_score", 1.0)))
        support_label = _clean_text(ver.get("support_label"))

        if support_label == "fully_supported" and sc_score >= 0.75 and len(cited) >= 2:
            support_level = "high"
        elif support_label in {"fully_supported", "partially_supported"} and sc_score >= 0.50 and cited:
            support_level = "medium"
        elif support_label in {"fully_supported", "partially_supported"} and cited:
            support_level = "low"
        else:
            support_level = "none"

        conflict_items = conflicts_by_tc.get(tc_id, []) + _as_list(ver.get("conflict_items"))
        structural_errors = _as_list(ver.get("structural_errors"))
        if any("inconsistent" in x for x in conflict_items):
            conflict_level = "medium"
        else:
            conflict_level = "none"

        ignorance_items: List[str] = list(_as_list(ver.get("ignorance_items")))
        if conf == "uncertain":
            ignorance_items.append("uncertain_tc_confidence")
        if len(cited) == 1:
            ignorance_items.append("single_evidence_support")
        for eid in cited:
            ev = evidence_lookup.get(eid, {})
            if _clean_text(ev.get("visual_state")) in {"low_detail", "ambiguous"}:
                ignorance_items.append("low_detail_or_ambiguous_cited_evidence")
        ignorance_items = _dedup(ignorance_items, max_n=8)
        if conf == "uncertain" or support_level == "none":
            ignorance_level = "high"
        elif len(ignorance_items) >= 2:
            ignorance_level = "medium"
        else:
            ignorance_level = "low"

        functional_record = _functional_impact_assessment(
            d,
            [evidence_lookup[eid] for eid in cited if eid in evidence_lookup],
            support_level,
            conflict_level,
            ignorance_level,
        )

        cited_count = len(cited)
        gate_reasons: List[str] = []
        if structural_errors:
            gate_reasons.extend(_clean_text(x) for x in structural_errors)
        if _clean_text(d.get("driving_relevance")) == "context_only":
            gate_reasons.append("context_only_tc")
        duplicate_of = _clean_text(d.get("near_duplicate_of")) or duplicate_of_by_tc.get(tc_id, "")
        if duplicate_of:
            gate_reasons.append("near_duplicate_tc")
        if support_level == "none":
            gate_reasons.append("insufficient_evidence_support")
        if conflict_level == "medium":
            gate_reasons.append("medium_conflict")
        if ignorance_level == "medium":
            gate_reasons.append("medium_ignorance")
        if ignorance_level == "high":
            gate_reasons.append("high_ignorance")
        if cited_count == 1:
            gate_reasons.append("single_evidence_support")
        if conf == "possible":
            gate_reasons.append("possible_confidence")
        if conf == "uncertain":
            gate_reasons.append("uncertain_confidence")
        if functional_record["activation_margin"] == "borderline":
            gate_reasons.append("borderline_functional_impact")
        elif functional_record["activation_margin"] == "insufficient":
            gate_reasons.append("insufficient_functional_impact")

        fatal_errors = {
            "missing_w1_citation",
            "nonexistent_w1_citation",
            "no_verified_cited_evidence",
            "missing_or_invalid_operational_question",
            "missing_affected_function",
            "missing_functional_insufficiency_hypothesis",
            "missing_mechanism",
            "tc_mentions_pl_label",
            "tc_without_affected_functions",
            "tc_without_functional_insufficiency_hypothesis",
            "tc_mechanism_not_supported_by_cited_evidence",
            "tc_question_not_directly_supported_by_cited_evidence",
            "no_admissible_primary_w1",
            "primary_w1_not_admissible_for_tc",
        }
        if any(err in fatal_errors for err in structural_errors) or support_level == "none" or ignorance_level == "high":
            tc_tier = "reject"
            retain_decision = "reject"
            retain_reason = "TC is unsupported or violates structural evidence constraints"
            d["rejection_reason"] = retain_reason
            rejected_tcs.append(d)
        elif functional_record["activation_margin"] == "insufficient":
            tc_tier = "reject"
            retain_decision = "reject"
            retain_reason = "TC does not establish a functional perception impact"
            d["rejection_reason"] = retain_reason
            rejected_tcs.append(d)
        elif _clean_text(d.get("driving_relevance")) == "context_only" or duplicate_of or conf == "possible" or functional_record["activation_margin"] == "borderline" or (cited_count == 1 and ignorance_level == "medium"):
            tc_tier = "audit_only"
            retain_decision = "audit_only"
            retain_reason = "TC is preserved for audit but not PL activation"
            d["rejection_reason"] = retain_reason
            if duplicate_of:
                d["near_duplicate_of"] = duplicate_of
            audit_only_tcs.append(d)
        elif support_level == "high" and cited_count >= 2 and conf in {"confirmed", "probable"} and ignorance_level == "low" and conflict_level == "none" and not duplicate_of:
            tc_tier = "retain_primary"
            retain_decision = "retain"
            retain_reason = "high-confidence multi-evidence TC retained for PL activation"
            retained_tcs.append(d)
        elif support_level == "medium" and cited_count >= 1 and conf in {"confirmed", "probable"} and ignorance_level in {"low", "medium"} and conflict_level != "high" and not duplicate_of:
            tc_tier = "retain_secondary"
            retain_decision = "retain"
            retain_reason = "medium-support TC retained; PL activation requires strong relevance"
            retained_tcs.append(d)
        elif support_level == "low" or ignorance_level == "medium" or conflict_level == "medium":
            tc_tier = "audit_only"
            retain_decision = "audit_only"
            retain_reason = "TC has partial support or moderate uncertainty; kept for audit but not PL activation"
            d["rejection_reason"] = retain_reason
            audit_only_tcs.append(d)
        else:
            tc_tier = "reject"
            retain_decision = "reject"
            retain_reason = "TC is unsupported or has high ignorance/conflict"
            d["rejection_reason"] = retain_reason
            rejected_tcs.append(d)

        gate_reasons = _dedup([_normalize_tc_reason(x) for x in (gate_reasons or [retain_reason])], max_n=12)
        record = {
            "tc_id": tc_id,
            "support_level": support_level,
            "conflict_level": conflict_level,
            "ignorance_level": ignorance_level,
            "retain_decision": retain_decision,
            "retain_reason": retain_reason,
            "tc_activation_tier": tc_tier,
            "tc_gate_reasons": gate_reasons,
            "cited_evidence_count": cited_count,
            "eligible_for_pl_activation": tc_tier in {"retain_primary", "retain_secondary"},
            "support_label": support_label,
            "confidence_label": conf,
            "self_consistency_score": round(sc_score, 4),
            "conflict_items": conflict_items,
            "ignorance_items": ignorance_items,
            **functional_record,
        }
        d["tc_activation_tier"] = tc_tier
        d["tc_gate_reasons"] = gate_reasons
        d["cited_evidence_count"] = cited_count
        d["eligible_for_pl_activation"] = tc_tier in {"retain_primary", "retain_secondary"}
        d["functional_impact"] = functional_record["functional_impact"]
        d["activation_margin"] = functional_record["activation_margin"]
        d["functional_impact_score"] = functional_record["functional_impact_score"]
        d["calibration_reasons"] = functional_record["calibration_reasons"]
        d["evidence_reliability"] = record
        reliability_records.append(record)

    return {
        "schema_version": "tc_reliability_gate_v1",
        "retained_tcs": retained_tcs,
        "audit_only_tcs": audit_only_tcs,
        "rejected_tcs": rejected_tcs,
        "tc_reliability": reliability_records,
        "summary": {
            "num_input_tcs": len(tcs),
            "num_retained": len(retained_tcs),
            "num_audit_only": len(audit_only_tcs),
            "num_rejected": len(rejected_tcs),
        },
    }


# ============================================================
# 4. PL semantic mapping and precision gate
# ============================================================

def validate_llm_tc_pl_mapping(
    obj: Dict[str, Any],
    tc_ids: Sequence[str],
    w1_ids: Sequence[str],
    use_student_pl_keys: bool = True,
    require_precision_check: bool = True,
) -> Dict[str, Any]:
    issues: List[str] = []
    if _clean_text(obj.get("schema_version")) != "llm_tc_pl_mapping_v1":
        issues.append("invalid_llm_tc_pl_mapping_schema_version")
    allowed_tc_ids = {_clean_text(x) for x in tc_ids if _clean_text(x)}
    allowed_w1_ids = {_clean_text(x) for x in w1_ids if _clean_text(x)}
    allowed_pls = set(STUDENT_VISUAL_PL_KEYS if use_student_pl_keys else PL_DEFS_EVIDENCE_V13.keys())
    link_items = [_as_dict(x) for x in _as_list(obj.get("tc_pl_links"))]
    rejected_items = [_as_dict(x) for x in _as_list(obj.get("rejected_links"))]
    if not isinstance(obj.get("tc_pl_links"), list):
        issues.append("tc_pl_links_not_list")
    if not isinstance(obj.get("rejected_links"), list):
        issues.append("rejected_links_not_list")
    item_issues: List[Dict[str, Any]] = []
    seen_links: set = set()
    for idx, link in enumerate(link_items, 1):
        rec_issues: List[str] = []
        tc_id = _clean_text(link.get("tc_id"))
        pl_key = _clean_text(link.get("pl_key"))
        relevance = _clean_text(link.get("relevance_label"))
        if tc_id not in allowed_tc_ids:
            rec_issues.append("link_references_unknown_tc")
        if pl_key not in allowed_pls:
            rec_issues.append("link_references_unknown_pl")
        if relevance not in RELEVANCE_LABELS:
            rec_issues.append("invalid_relevance_label")
        if relevance in {"strong", "moderate"} and not _clean_text(link.get("semantic_reason")):
            rec_issues.append("missing_semantic_reason")
        if relevance == "strong" and require_precision_check:
            precision = _as_dict(link.get("precision_check"))
            if not precision:
                rec_issues.append("missing_precision_check")
            else:
                for key in (
                    "directly_supported_by_tc_text",
                    "directly_supported_by_image",
                    "uses_primary_affected_function",
                    "not_only_secondary_or_downstream",
                ):
                    if precision.get(key) is not True:
                        rec_issues.append(f"precision_check_{key}_not_true")
                if not _clean_text(precision.get("reason")):
                    rec_issues.append("missing_precision_check_reason")
        for eid in _as_list(link.get("evidence_basis")):
            if _clean_text(eid) not in allowed_w1_ids:
                rec_issues.append("link_references_unknown_w1")
        pair = (tc_id, pl_key)
        if pair in seen_links:
            rec_issues.append("duplicate_tc_pl_link")
        seen_links.add(pair)
        if rec_issues:
            item_issues.append({
                "section": "tc_pl_links",
                "index": idx,
                "tc_id": tc_id or f"index_{idx}",
                "pl_key": pl_key,
                "issues": _dedup(rec_issues, max_n=20),
            })
    for idx, link in enumerate(rejected_items, 1):
        rec_issues = []
        tc_id = _clean_text(link.get("tc_id"))
        pl_key = _clean_text(link.get("pl_key"))
        if tc_id not in allowed_tc_ids:
            rec_issues.append("rejected_link_references_unknown_tc")
        if pl_key not in allowed_pls:
            rec_issues.append("rejected_link_references_unknown_pl")
        if not _clean_text(link.get("reason")):
            rec_issues.append("missing_rejected_link_reason")
        if not _clean_text(link.get("rejection_type")):
            rec_issues.append("missing_rejected_link_type")
        if rec_issues:
            item_issues.append({
                "section": "rejected_links",
                "index": idx,
                "tc_id": tc_id or f"index_{idx}",
                "pl_key": pl_key,
                "issues": _dedup(rec_issues, max_n=20),
            })
    if item_issues:
        issues.append("invalid_llm_tc_pl_mapping_item")
    return {
        "valid": not issues,
        "issues": _dedup(issues, max_n=20),
        "item_issues": item_issues,
        "num_links": len(link_items),
        "num_rejected_links": len(rejected_items),
    }


def _public_mapping_validation_summary(validation: Dict[str, Any]) -> Dict[str, Any]:
    """Expose structural validation status without retaining invalid ontology strings."""
    src = _as_dict(validation)
    public: Dict[str, Any] = {
        "valid": bool(src.get("valid")),
        "issues": _as_list(src.get("issues")),
        "num_links": int(src.get("num_links") or 0),
        "num_rejected_links": int(src.get("num_rejected_links") or 0),
    }
    if "partial_accept" in src:
        public["partial_accept"] = bool(src.get("partial_accept"))
    item_issues: List[Dict[str, Any]] = []
    for raw in _as_list(src.get("item_issues")):
        item = _as_dict(raw)
        issues = _dedup([_clean_text(x) for x in _as_list(item.get("issues")) if _clean_text(x)], max_n=20)
        rec: Dict[str, Any] = {
            "section": _clean_text(item.get("section")),
            "index": int(item.get("index") or 0),
            "tc_id": _clean_text(item.get("tc_id")),
            "issues": issues,
        }
        if any("unknown_pl" in issue for issue in issues):
            rec["pl_key_status"] = "invalid_or_unaccepted"
        item_issues.append(rec)
    if item_issues:
        public["item_issues"] = item_issues
    dropped_items: List[Dict[str, Any]] = []
    for raw in _as_list(src.get("dropped_invalid_items")):
        item = _as_dict(raw)
        issues = _dedup([_clean_text(x) for x in _as_list(item.get("issues")) if _clean_text(x)], max_n=20)
        rec = {
            "section": _clean_text(item.get("section")),
            "index": int(item.get("index") or 0),
            "tc_id": _clean_text(item.get("tc_id")),
            "issues": issues,
        }
        if any("unknown_pl" in issue for issue in issues):
            rec["pl_key_status"] = "invalid_or_unaccepted"
        dropped_items.append(rec)
    if dropped_items:
        public["dropped_invalid_items"] = dropped_items
    if isinstance(src.get("original_validation"), dict):
        public["original_validation"] = _public_mapping_validation_summary(src.get("original_validation"))
    return public


def _partial_valid_llm_tc_pl_mapping(
    obj: Dict[str, Any],
    tc_ids: Sequence[str],
    w1_ids: Sequence[str],
    original_validation: Dict[str, Any],
    use_student_pl_keys: bool = True,
    require_precision_check: bool = True,
) -> Tuple[Dict[str, Any], Dict[str, Any]]:
    """Drop structurally invalid LLM links without repairing their semantics."""
    allowed_tc_ids = {_clean_text(x) for x in tc_ids if _clean_text(x)}
    allowed_w1_ids = {_clean_text(x) for x in w1_ids if _clean_text(x)}
    allowed_pls = set(STUDENT_VISUAL_PL_KEYS if use_student_pl_keys else PL_DEFS_EVIDENCE_V13.keys())
    kept_links: List[Dict[str, Any]] = []
    kept_rejected: List[Dict[str, Any]] = []
    dropped: List[Dict[str, Any]] = []
    seen_links: set = set()

    for idx, raw in enumerate(_as_list(obj.get("tc_pl_links")), 1):
        link = _as_dict(raw)
        tc_id = _clean_text(link.get("tc_id"))
        pl_key = _clean_text(link.get("pl_key"))
        relevance = _clean_text(link.get("relevance_label"))
        rec_issues: List[str] = []
        if tc_id not in allowed_tc_ids:
            rec_issues.append("link_references_unknown_tc")
        if pl_key not in allowed_pls:
            rec_issues.append("link_references_unknown_pl")
        if relevance not in RELEVANCE_LABELS:
            rec_issues.append("invalid_relevance_label")
        if relevance in {"strong", "moderate"} and not _clean_text(link.get("semantic_reason")):
            rec_issues.append("missing_semantic_reason")
        if relevance == "strong" and require_precision_check:
            precision = _as_dict(link.get("precision_check"))
            if not precision:
                rec_issues.append("missing_precision_check")
            else:
                for key in (
                    "directly_supported_by_tc_text",
                    "directly_supported_by_image",
                    "uses_primary_affected_function",
                    "not_only_secondary_or_downstream",
                ):
                    if precision.get(key) is not True:
                        rec_issues.append(f"precision_check_{key}_not_true")
                if not _clean_text(precision.get("reason")):
                    rec_issues.append("missing_precision_check_reason")
        for eid in _as_list(link.get("evidence_basis")):
            if _clean_text(eid) not in allowed_w1_ids:
                rec_issues.append("link_references_unknown_w1")
        pair = (tc_id, pl_key)
        if pair in seen_links:
            rec_issues.append("duplicate_tc_pl_link")
        seen_links.add(pair)
        if rec_issues:
            rec = {
                "section": "tc_pl_links",
                "index": idx,
                "tc_id": tc_id or f"index_{idx}",
                "issues": _dedup(rec_issues, max_n=20),
            }
            if any("unknown_pl" in issue for issue in rec["issues"]):
                rec["pl_key_status"] = "invalid_or_unaccepted"
            dropped.append(rec)
        else:
            kept_links.append(link)

    for idx, raw in enumerate(_as_list(obj.get("rejected_links")), 1):
        link = _as_dict(raw)
        tc_id = _clean_text(link.get("tc_id"))
        pl_key = _clean_text(link.get("pl_key"))
        rec_issues = []
        if tc_id not in allowed_tc_ids:
            rec_issues.append("rejected_link_references_unknown_tc")
        if pl_key not in allowed_pls:
            rec_issues.append("rejected_link_references_unknown_pl")
        if not _clean_text(link.get("reason")):
            rec_issues.append("missing_rejected_link_reason")
        if not _clean_text(link.get("rejection_type")):
            rec_issues.append("missing_rejected_link_type")
        if rec_issues:
            rec = {
                "section": "rejected_links",
                "index": idx,
                "tc_id": tc_id or f"index_{idx}",
                "issues": _dedup(rec_issues, max_n=20),
            }
            if any("unknown_pl" in issue for issue in rec["issues"]):
                rec["pl_key_status"] = "invalid_or_unaccepted"
            dropped.append(rec)
        else:
            kept_rejected.append(link)

    partial = {
        "schema_version": "llm_tc_pl_mapping_v1",
        "tc_pl_links": kept_links,
        "rejected_links": kept_rejected,
    }
    validation = validate_llm_tc_pl_mapping(partial, tc_ids, w1_ids, use_student_pl_keys=use_student_pl_keys)
    validation["partial_accept"] = bool(kept_links or kept_rejected)
    validation["dropped_invalid_items"] = dropped
    validation["original_validation"] = _public_mapping_validation_summary(original_validation)
    return partial, validation


def _empty_llm_tc_pl_mapping_result(source: str, reason: str, errors: Optional[Sequence[Any]] = None) -> Dict[str, Any]:
    return {
        "schema_version": "tc_pl_mapping_llm_only_v1",
        "tc_pl_mappings": [],
        "tc_pl_links": [],
        "rejected_tc_pl_links": [],
        "mapping_meta": {
            "source": source,
            "num_links": 0,
            "num_rejected_links": 0,
            "reason": reason,
            "errors": [_clean_text(x) for x in _as_list(errors) if _clean_text(x)],
            "semantic_fallback": False,
        },
    }


def map_tcs_to_pls_with_llm_only(
    retained_tcs: Sequence[Dict[str, Any]],
    evidence_ledger: Dict[str, Any],
    image_url: str = "",
    image_file: str = "",
    model: str = "",
    api_key: str = "",
    temperature: float = 0.05,
    max_retries: int = 1,
    use_student_pl_keys: bool = True,
    require_precision_check: bool = True,
) -> Dict[str, Any]:
    """Map retained TCs to fixed PL keys with an LLM-only semantic stage."""
    tcs = [_as_dict(x) for x in _as_list(retained_tcs)]
    if not tcs:
        return _empty_llm_tc_pl_mapping_result(
            "llm_tc_pl_mapping_skipped_no_retained_tcs",
            "No retained TC requires PL mapping.",
        )
    image_ref = image_file or image_url
    if not api_key or not image_ref:
        return _empty_llm_tc_pl_mapping_result(
            "llm_tc_pl_mapping_unavailable_no_fallback",
            "LLM TC-PL mapping requires an API key and image reference.",
        )
    try:
        from sotif_teacher_V13_challenge_module import _call_qwen_text, _parse_json_lenient  # type: ignore
    except Exception as exc:
        return _empty_llm_tc_pl_mapping_result(
            "llm_tc_pl_mapping_client_unavailable_no_fallback",
            "Could not import the shared VLM JSON caller.",
            [repr(exc)],
        )

    evidence_items = _reviewed_w1_items(evidence_ledger)
    tc_ids = [_clean_text(tc.get("tc_id")) for tc in tcs if _clean_text(tc.get("tc_id"))]
    w1_ids = [_clean_text(item.get("evidence_id")) for item in evidence_items if _clean_text(item.get("evidence_id"))]
    pl_defs = {
        _student_pl_key(key, use_student_pl_key=use_student_pl_keys): value
        for key, value in PL_DEFS_EVIDENCE_V13.items()
    }
    payload = {
        "retained_tcs": tcs,
        "w1_visual_evidence": [
            {
                "evidence_id": _clean_text(item.get("evidence_id")),
                "region": _clean_text(item.get("region")),
                "visual_phrase": _clean_text(item.get("raw_visual_claim")),
                "visual_evidence": _as_dict(item.get("w1_visual_evidence")),
                "eligibility_review": _as_dict(item.get("w1_tc_eligibility_review")),
            }
            for item in evidence_items
        ],
        "pl_ontology": pl_defs,
        "allowed_pl_keys": list(pl_defs.keys()),
        "allowed_relevance_labels": RELEVANCE_LABELS,
    }
    base_prompt = _tc_pl_mapping_prompt(require_precision_check=require_precision_check)
    prompt = base_prompt + "\n\nINPUT_JSON=\n" + json.dumps(payload, ensure_ascii=False, indent=2)
    errors: List[Any] = []
    last_obj: Dict[str, Any] = {"schema_version": "llm_tc_pl_mapping_v1", "tc_pl_links": [], "rejected_links": []}
    last_validation: Dict[str, Any] = validate_llm_tc_pl_mapping(
        last_obj,
        tc_ids,
        w1_ids,
        use_student_pl_keys=use_student_pl_keys,
        require_precision_check=require_precision_check,
    )
    for _ in range(max(1, int(max_retries or 0) + 1)):
        try:
            raw = _call_qwen_text(
                prompt,
                model=model,
                api_key=api_key,
                temperature=temperature,
                max_tokens=3600,
                image_ref=image_ref,
            )
            obj = _parse_json_lenient(raw)
            validation = validate_llm_tc_pl_mapping(
                obj,
                tc_ids,
                w1_ids,
                use_student_pl_keys=use_student_pl_keys,
                require_precision_check=require_precision_check,
            )
            last_obj = obj
            last_validation = validation
            if validation.get("valid"):
                links: List[Dict[str, Any]] = []
                rejected_links: List[Dict[str, Any]] = []
                for raw_link in _as_list(obj.get("tc_pl_links")):
                    link = _as_dict(raw_link)
                    relevance = _clean_text(link.get("relevance_label"))
                    pl_key = _clean_text(link.get("pl_key"))
                    canonical = _canonical_pl_key(pl_key)
                    if relevance != "strong":
                        rejected_links.append({
                            "tc_id": _clean_text(link.get("tc_id")),
                            "pl_key": pl_key,
                            "canonical_pl_key": canonical,
                            "relevance_label": relevance or "none",
                            "role": "audit_only" if relevance == "moderate" else "rejected",
                            "semantic_reason": _clean_text(link.get("semantic_reason")),
                            "evidence_basis": _as_list(link.get("evidence_basis")),
                            "rejection_reason": "not_strong_direct_tc_pl_link",
                            "rejection_type": "not_strong_direct_tc_pl_link",
                            "precision_check": _as_dict(link.get("precision_check")),
                            "mapping_source": "llm_semantic_mapping",
                        })
                        continue
                    links.append({
                        "tc_id": _clean_text(link.get("tc_id")),
                        "pl_key": pl_key,
                        "canonical_pl_key": canonical,
                        "relevance_label": relevance,
                        "role": "primary",
                        "semantic_reason": _clean_text(link.get("semantic_reason")),
                        "reasoning": _clean_text(link.get("semantic_reason")),
                        "evidence_basis": _as_list(link.get("evidence_basis")),
                        "precision_check": _as_dict(link.get("precision_check")),
                        "mapping_source": "llm_semantic_mapping",
                    })
                for raw_link in _as_list(obj.get("rejected_links")):
                    link = _as_dict(raw_link)
                    pl_key = _clean_text(link.get("pl_key"))
                    rejected_links.append({
                        "tc_id": _clean_text(link.get("tc_id")),
                        "pl_key": pl_key,
                        "canonical_pl_key": _canonical_pl_key(pl_key),
                        "relevance_label": "none",
                        "role": "rejected",
                        "rejection_reason": _clean_text(link.get("reason")),
                        "rejection_type": _clean_text(link.get("rejection_type")) or "uncertain",
                        "mapping_source": "llm_semantic_mapping",
                    })
                tcs_by_id = {_clean_text(tc.get("tc_id")): tc for tc in tcs}
                mapped_by_tc: Dict[str, List[Dict[str, Any]]] = {}
                for link in links:
                    mapped_by_tc.setdefault(_clean_text(link.get("tc_id")), []).append({
                        "pl_key": _clean_text(link.get("pl_key")),
                        "relevance_label": _clean_text(link.get("relevance_label")),
                        "reasoning": _clean_text(link.get("semantic_reason")),
                        "role": _clean_text(link.get("role")),
                    })
                mappings = [
                    {
                        "tc_id": tc_id,
                        "tc_description": _clean_text(tcs_by_id.get(tc_id, {}).get("tc_statement")),
                        "tc_confidence": _clean_text(tcs_by_id.get(tc_id, {}).get("confidence_label")),
                        "mapped_pls": mapped_by_tc.get(tc_id, []),
                    }
                    for tc_id in tc_ids
                ]
                return {
                    "schema_version": "tc_pl_mapping_llm_only_v1",
                    "tc_pl_mappings": mappings,
                    "tc_pl_links": links,
                    "rejected_tc_pl_links": rejected_links,
                    "mapping_meta": {
                        "source": "llm_tc_pl_mapping_v1",
                        "num_links": len(links),
                        "num_rejected_links": len(rejected_links),
                        "validation": validation,
                        "pl_precision_required": bool(require_precision_check),
                        "semantic_fallback": False,
                    },
                }
            errors.append(validation)
            prompt = (
                base_prompt
                + "\n\nYour previous output failed structural validation. "
                + "Regenerate only the complete JSON. Do not use keyword rules. "
                + "If an error says link_references_unknown_pl or rejected_link_references_unknown_pl, "
                + "use only exact allowed_pl_keys from INPUT_JSON or omit that rejected audit item. "
                + "There is no PL_free_space_occupancy_limitation key. If your pl_key contains separators such as |, "
                + "split it into separate link objects, each with exactly one allowed PL key. Validation errors:\n"
                + json.dumps(validation, ensure_ascii=False, indent=2)
                + "\n\nINPUT_JSON=\n"
                + json.dumps(payload, ensure_ascii=False, indent=2)
            )
        except Exception as exc:
            errors.append(repr(exc))
            time.sleep(0.2)
    partial_obj, partial_validation = _partial_valid_llm_tc_pl_mapping(
        last_obj,
        tc_ids,
        w1_ids,
        last_validation,
        use_student_pl_keys=use_student_pl_keys,
        require_precision_check=require_precision_check,
    )
    if partial_validation.get("valid") and partial_validation.get("partial_accept"):
        errors.append({
            "partial_accept": True,
            "policy": "accepted_only_structurally_valid_llm_tc_pl_records_no_python_repair",
            "partial_validation": partial_validation,
        })
        links = []
        rejected_links = []
        for raw_link in _as_list(partial_obj.get("tc_pl_links")):
            link = _as_dict(raw_link)
            relevance = _clean_text(link.get("relevance_label"))
            pl_key = _clean_text(link.get("pl_key"))
            canonical = _canonical_pl_key(pl_key)
            if relevance != "strong":
                rejected_links.append({
                    "tc_id": _clean_text(link.get("tc_id")),
                    "pl_key": pl_key,
                    "canonical_pl_key": canonical,
                    "relevance_label": relevance or "none",
                    "role": "audit_only" if relevance == "moderate" else "rejected",
                    "semantic_reason": _clean_text(link.get("semantic_reason")),
                    "evidence_basis": _as_list(link.get("evidence_basis")),
                    "rejection_reason": "not_strong_direct_tc_pl_link",
                    "rejection_type": "not_strong_direct_tc_pl_link",
                    "precision_check": _as_dict(link.get("precision_check")),
                    "mapping_source": "llm_semantic_mapping",
                })
                continue
            links.append({
                "tc_id": _clean_text(link.get("tc_id")),
                "pl_key": pl_key,
                "canonical_pl_key": canonical,
                "relevance_label": relevance,
                "role": "primary",
                "semantic_reason": _clean_text(link.get("semantic_reason")),
                "reasoning": _clean_text(link.get("semantic_reason")),
                "evidence_basis": _as_list(link.get("evidence_basis")),
                "precision_check": _as_dict(link.get("precision_check")),
                "mapping_source": "llm_semantic_mapping",
            })
        for raw_link in _as_list(partial_obj.get("rejected_links")):
            link = _as_dict(raw_link)
            pl_key = _clean_text(link.get("pl_key"))
            rejected_links.append({
                "tc_id": _clean_text(link.get("tc_id")),
                "pl_key": pl_key,
                "canonical_pl_key": _canonical_pl_key(pl_key),
                "relevance_label": "none",
                "role": "rejected",
                "rejection_reason": _clean_text(link.get("reason")),
                "rejection_type": _clean_text(link.get("rejection_type")) or "uncertain",
                "mapping_source": "llm_semantic_mapping",
            })
        tcs_by_id = {_clean_text(tc.get("tc_id")): tc for tc in tcs}
        mapped_by_tc: Dict[str, List[Dict[str, Any]]] = {}
        for link in links:
            mapped_by_tc.setdefault(_clean_text(link.get("tc_id")), []).append({
                "pl_key": _clean_text(link.get("pl_key")),
                "relevance_label": _clean_text(link.get("relevance_label")),
                "reasoning": _clean_text(link.get("semantic_reason")),
                "role": _clean_text(link.get("role")),
            })
        mappings = [
            {
                "tc_id": tc_id,
                "tc_description": _clean_text(tcs_by_id.get(tc_id, {}).get("tc_statement")),
                "tc_confidence": _clean_text(tcs_by_id.get(tc_id, {}).get("confidence_label")),
                "mapped_pls": mapped_by_tc.get(tc_id, []),
            }
            for tc_id in tc_ids
        ]
        return {
            "schema_version": "tc_pl_mapping_llm_only_v1",
            "tc_pl_mappings": mappings,
            "tc_pl_links": links,
            "rejected_tc_pl_links": rejected_links,
            "mapping_meta": {
                "source": "llm_tc_pl_mapping_partial_structural_accept_v1",
                "num_links": len(links),
                "num_rejected_links": len(rejected_links),
                "validation": partial_validation,
                "pl_precision_required": bool(require_precision_check),
                "semantic_fallback": False,
            },
        }
    return _empty_llm_tc_pl_mapping_result(
        "llm_tc_pl_mapping_failed_validation_no_fallback",
        "LLM TC-PL mapping failed structural validation; no rule-based links were generated.",
        errors,
    )


def generate_pl_hypotheses_from_links(tc_pl_links: Sequence[Dict[str, Any]], tcs: Sequence[Dict[str, Any]]) -> List[Dict[str, Any]]:
    tcs_by_id = {_clean_text(tc.get("tc_id")): _as_dict(tc) for tc in tcs}
    by_pl: Dict[str, Dict[str, Any]] = {}
    for link in tc_pl_links:
        ld = _as_dict(link)
        pl_key = _clean_text(ld.get("pl_key"))
        if not pl_key:
            continue
        rec = by_pl.setdefault(pl_key, {
            "pl_key": pl_key,
            "supporting_tcs": [],
            "primary_tcs": [],
            "secondary_tcs": [],
        })
        tc_id = _clean_text(ld.get("tc_id"))
        tc = tcs_by_id.get(tc_id, {})
        tc_rec = {
            "tc_id": tc_id,
            "tc_description": _clean_text(tc.get("tc_statement") or tc.get("description")),
            "tc_confidence": _clean_text(tc.get("confidence_label")),
            "relevance_label": _clean_text(ld.get("relevance_label")),
        }
        rec["supporting_tcs"].append(tc_rec)
        if _clean_text(ld.get("relevance_label")) == "strong":
            rec["primary_tcs"].append(tc_rec)
        elif _clean_text(ld.get("relevance_label")) == "moderate":
            rec["secondary_tcs"].append(tc_rec)

    out: List[Dict[str, Any]] = []
    for pl_key, rec in by_pl.items():
        strong = _as_list(rec.get("primary_tcs"))
        moderate = _as_list(rec.get("secondary_tcs"))
        activated = bool(strong)
        if not activated:
            continue
        scores = [CONFIDENCE_TO_SCORE.get(_clean_text(tc.get("tc_confidence")), 0.5) for tc in _as_list(rec.get("supporting_tcs"))]
        rec["activation_reason"] = f"{len(strong)} strong and {len(moderate)} moderate relevance TC(s)"
        rec["tc_count"] = len(_as_list(rec.get("supporting_tcs")))
        rec["average_tc_confidence"] = round(statistics.mean(scores), 4) if scores else 0.0
        out.append(rec)
    out.sort(key=lambda x: (-float(x.get("average_tc_confidence", 0.0)), x.get("pl_key", "")))
    return out


def _ablation_raw_tcs_without_iso_review(tc_generation: Dict[str, Any]) -> Tuple[Dict[str, Any], List[Dict[str, Any]]]:
    """Route raw image-first TCs past ISO review for ablation only."""
    out = dict(_as_dict(tc_generation))
    image_first = dict(_as_dict(out.get("image_first_tc_generation")))
    raw_records = _as_list(image_first.get("raw_tc_candidates")) or _as_list(image_first.get("tc_candidates"))
    generated: List[Dict[str, Any]] = []
    for idx, raw in enumerate(raw_records, 1):
        rec = dict(_as_dict(raw))
        statement = _clean_text(
            rec.get("tc_statement")
            or rec.get("tc_text")
            or rec.get("visible_condition")
            or rec.get("description")
            or rec.get("challenge_text")
        )
        if not statement:
            continue
        tc_id = _clean_text(rec.get("tc_id")) or f"TC_RAW_{idx:02d}"
        rec["tc_id"] = tc_id
        rec["tc_statement"] = statement
        rec.setdefault("visible_condition", statement)
        rec.setdefault("description", statement)
        rec.setdefault("challenge_text", statement)
        rec["source"] = "ablation_no_iso_review_raw_tc"
        rec["tc_text_quality"] = "image_specific"
        rec["ablation_no_iso_review"] = True
        generated.append(rec)
    image_first["tc_candidates"] = generated
    image_first["iso21448_tc_review"] = {
        "schema_version": "iso21448_tc_review_v1",
        "review_contract": {
            "input_candidate_count": len(raw_records),
            "partitioned_source_tc_ids": [_clean_text(tc.get("tc_id")) for tc in generated],
            "unassigned_source_tc_ids": [],
            "all_candidates_partitioned": True,
            "empty_review_reason": "",
        },
        "reviewed_tcs": generated,
        "audit_only_tcs": [],
        "dropped_tcs": [],
        "review_meta": {
            "source": "ablation_no_iso_review_skipped",
            "note": "Raw image-first TC candidates bypass ISO21448 review for ablation only.",
            "python_semantic_fallback": False,
        },
    }
    out["image_first_tc_generation"] = image_first
    out["triggering_conditions"] = generated
    meta = dict(_as_dict(out.get("generation_meta")))
    meta["source"] = "ablation_no_iso_review_raw_tc"
    meta["ablation_mode"] = "no_iso_review"
    out["generation_meta"] = meta
    return out, generated


def _tc_abstraction_prelabel(tc: Dict[str, Any], verification_record: Dict[str, Any], reliability_record: Dict[str, Any]) -> str:
    errors = {_normalize_tc_reason(x) for x in _as_list(verification_record.get("structural_errors"))}
    reasons = {_normalize_tc_reason(x) for x in _as_list(reliability_record.get("tc_gate_reasons"))}
    if "pl_label_leakage" in errors:
        return "unsupported"
    if {"missing_w1_citation", "nonexistent_w1_citation", "no_verified_cited_evidence"}.intersection(errors):
        return "unsupported"
    if {"unsupported_mechanism", "unsupported_operational_question", "no_admissible_primary_w1", "primary_w1_not_admissible"}.intersection(errors):
        return "over_abstracted"
    has_question = _clean_text(tc.get("affected_operational_question")) in OPERATIONAL_QUESTIONS
    has_entity = _clean_text(tc.get("affected_entity_class")) in FUNCTIONAL_ENTITY_CLASSES
    has_scope = bool(_clean_text(tc.get("scope")))
    has_mechanism = bool(_as_list(tc.get("mechanisms")))
    if not (has_question and has_entity and has_scope and has_mechanism):
        return "too_vague"
    if not _as_list(tc.get("cited_w1_evidence")):
        return "too_caption_like"
    if "borderline_functional_impact" in reasons or "single_evidence_support" in reasons:
        return "acceptable"
    return "valid"


def build_tc_candidate_lifecycle(
    generated_tcs: Sequence[Dict[str, Any]],
    verification_report: Dict[str, Any],
    reliability_gate: Dict[str, Any],
    tc_pl_mapping_policy: Dict[str, Any],
    mapping_result: Dict[str, Any],
) -> List[Dict[str, Any]]:
    """Build one audit record per TC candidate from generation through PL mapping."""
    ver_by_id = {
        _clean_text(r.get("tc_id")): _as_dict(r)
        for r in _as_list(verification_report.get("tc_verification"))
    }
    rel_by_id = {
        _clean_text(r.get("tc_id")): _as_dict(r)
        for r in _as_list(reliability_gate.get("tc_reliability"))
    }
    stage_by_id: Dict[str, str] = {}
    for name, stage in [
        ("retained_tcs", "retained"),
        ("audit_only_tcs", "audit_only"),
        ("rejected_tcs", "rejected"),
    ]:
        for tc in _as_list(reliability_gate.get(name)):
            stage_by_id[_clean_text(_as_dict(tc).get("tc_id"))] = stage
    policy_by_id = {
        _clean_text(r.get("tc_id")): _as_list(r.get("candidate_pls"))
        for r in _as_list(tc_pl_mapping_policy.get("mapping_policy_by_tc"))
    }
    accepted_by_id: Dict[str, List[Dict[str, Any]]] = {}
    rejected_by_id: Dict[str, List[Dict[str, Any]]] = {}
    for link in _as_list(mapping_result.get("tc_pl_links")):
        ld = _as_dict(link)
        accepted_by_id.setdefault(_clean_text(ld.get("tc_id")), []).append(ld)
    for link in _as_list(mapping_result.get("rejected_tc_pl_links")):
        ld = _as_dict(link)
        rejected_by_id.setdefault(_clean_text(ld.get("tc_id")), []).append(ld)

    out: List[Dict[str, Any]] = []
    for tc in generated_tcs:
        d = _as_dict(tc)
        tc_id = _clean_text(d.get("tc_id"))
        rel = rel_by_id.get(tc_id, {})
        stage = stage_by_id.get(tc_id, "generated")
        failure_reasons = [_normalize_tc_reason(x) for x in _as_list(rel.get("tc_gate_reasons"))]
        if stage == "retained":
            failure_reasons = []
        out.append({
            "schema_version": "v13_tc_candidate_pool_record_v1",
            "tc_id": tc_id,
            "tc_statement": _clean_text(d.get("tc_statement") or d.get("description")),
            "generated_record": d,
            "candidate_stage": stage,
            "tc_activation_tier": _clean_text(rel.get("tc_activation_tier") or d.get("tc_activation_tier") or stage),
            "failure_reasons": failure_reasons,
            "cited_w1_evidence": _as_list(d.get("cited_w1_evidence")),
            "primary_w1_ids": _as_list(d.get("primary_w1_ids")),
            "supporting_w1_ids": _as_list(d.get("supporting_w1_ids")),
            "composition_type": _clean_text(d.get("composition_type")) or "single_w1",
            "affected_entity_or_scene_element": _clean_text(d.get("affected_entity_or_scene_element")),
            "locality_or_region": _clean_text(d.get("locality_or_region")),
            "perception_function_hint": _clean_text(d.get("perception_function_hint")),
            "functional_perception_impact": _clean_text(d.get("functional_perception_impact")),
            "mechanism_family": _as_list(d.get("mechanism_family")),
            "ontology_annotations": _as_dict(d.get("ontology_annotations")),
            "ontology_annotation_status": _clean_text(d.get("ontology_annotation_status")),
            "missing_annotation_fields": _as_list(d.get("missing_annotation_fields")),
            "ontology_annotation_source": _clean_text(d.get("ontology_annotation_source")),
            "ontology_annotation_invalid_reasons": _as_list(d.get("ontology_annotation_invalid_reasons")),
            "tc_abstraction_prelabel": _tc_abstraction_prelabel(d, ver_by_id.get(tc_id, {}), rel),
            "verification_record": ver_by_id.get(tc_id, {}),
            "reliability_record": rel,
            "functional_impact_record": {
                "functional_impact": _clean_text(rel.get("functional_impact")),
                "functional_impact_score": rel.get("functional_impact_score"),
                "activation_margin": _clean_text(rel.get("activation_margin")),
                "calibration_reasons": _as_list(rel.get("calibration_reasons")),
            },
            "tc_pl_mapping_policy": policy_by_id.get(tc_id, []),
            "accepted_tc_pl_links": accepted_by_id.get(tc_id, []),
            "rejected_tc_pl_links": rejected_by_id.get(tc_id, []),
        })
    return out


def build_w1_tc_consumption(
    evidence_ledger: Dict[str, Any],
    generated_tcs: Sequence[Dict[str, Any]],
    retained_tcs: Sequence[Dict[str, Any]],
    audit_only_tcs: Sequence[Dict[str, Any]],
    rejected_tcs: Sequence[Dict[str, Any]],
) -> List[Dict[str, Any]]:
    all_tcs = [*_as_list(generated_tcs)]
    disposition_by_id: Dict[str, str] = {}
    for collection, disposition in [
        (retained_tcs, "retained"),
        (audit_only_tcs, "audit_only"),
        (rejected_tcs, "rejected"),
    ]:
        for tc in _as_list(collection):
            disposition_by_id[_clean_text(_as_dict(tc).get("tc_id"))] = disposition

    role_records: Dict[str, List[Dict[str, Any]]] = {}
    for tc in all_tcs:
        d = _as_dict(tc)
        tc_id = _clean_text(d.get("tc_id"))
        if not tc_id:
            continue
        primary = {_clean_text(x) for x in _as_list(d.get("primary_w1_ids")) if _clean_text(x)}
        supporting = {_clean_text(x) for x in _as_list(d.get("supporting_w1_ids")) if _clean_text(x)}
        cited = {_clean_text(x) for x in _as_list(d.get("cited_w1_evidence")) if _clean_text(x)}
        for eid in cited:
            if eid in primary:
                role = "primary"
            elif eid in supporting:
                role = "supporting"
            elif _clean_text(d.get("composition_type")) == "composite":
                role = "merged_into_composite"
            else:
                role = "primary"
            role_records.setdefault(eid, []).append({
                "tc_id": tc_id,
                "role": role,
                "tc_disposition": disposition_by_id.get(tc_id, "generated"),
                "composition_type": _clean_text(d.get("composition_type")) or "single_w1",
                "reason": "W1 cited by traceable TC candidate",
            })

    out: List[Dict[str, Any]] = []
    for item in _reviewed_w1_items(evidence_ledger):
        d = _as_dict(item)
        eid = _clean_text(d.get("evidence_id"))
        if _clean_text(d.get("w1_admissibility")) != "admissible":
            continue
        roles = role_records.get(eid, [])
        active_roles = [r for r in roles if _clean_text(_as_dict(r).get("tc_disposition")) == "retained"]
        audit_only_roles = [r for r in roles if _clean_text(_as_dict(r).get("tc_disposition")) == "audit_only"]
        rejected_roles = [r for r in roles if _clean_text(_as_dict(r).get("tc_disposition")) == "rejected"]
        generated_only_roles = [r for r in roles if _clean_text(_as_dict(r).get("tc_disposition")) == "generated"]

        def has_role(records: Sequence[Dict[str, Any]], role_name: str) -> bool:
            return any(_clean_text(_as_dict(r).get("role")) == role_name for r in records)

        if roles:
            if active_roles and has_role(active_roles, "primary"):
                status = "primary_in_active_tc"
                paper_trace_status = "active_evidence_support"
            elif active_roles:
                status = "supporting_in_active_tc"
                paper_trace_status = "active_context_support"
            elif audit_only_roles and has_role(audit_only_roles, "primary"):
                status = "primary_in_audit_only_tc"
                paper_trace_status = "boundary_evidence_preserved"
            elif rejected_roles and has_role(rejected_roles, "primary"):
                status = "primary_in_rejected_tc"
                paper_trace_status = "rejected_boundary_preserved"
            elif audit_only_roles or rejected_roles:
                status = "supporting_context_only"
                paper_trace_status = "boundary_context_preserved"
            elif generated_only_roles:
                status = "supporting_context_only"
                paper_trace_status = "generated_candidate_only"
            else:
                status = "supporting_context_only"
                paper_trace_status = "traceable_non_active_context"
            suppression_reason = ""
        else:
            status = "suppressed_with_reason"
            suppression_reason = "admissible_w1_not_selected_by_tc_enumerator"
            paper_trace_status = "suppressed_with_explanation"
        out.append({
            "w1_id": eid,
            "consumption_status": status,
            "tc_ids": _dedup([r.get("tc_id") for r in roles]),
            "active_tc_ids": _dedup([r.get("tc_id") for r in active_roles]),
            "audit_only_tc_ids": _dedup([r.get("tc_id") for r in audit_only_roles]),
            "rejected_tc_ids": _dedup([r.get("tc_id") for r in rejected_roles]),
            "generated_only_tc_ids": _dedup([r.get("tc_id") for r in generated_only_roles]),
            "role_details": roles,
            "suppression_reason": suppression_reason,
            "paper_trace_status": paper_trace_status,
        })
    return out


def build_w1_admissibility_review_report(evidence_ledger: Dict[str, Any]) -> Dict[str, Any]:
    """Review whether non-admissible W1 items may be structurally over-filtered.

    This does not activate any W1. It only surfaces candidates for expert audit
    using mechanism-level fields required by the methodology guide.
    """
    records: List[Dict[str, Any]] = []
    for item in _reviewed_w1_items(evidence_ledger):
        d = _as_dict(item)
        eid = _clean_text(d.get("evidence_id"))
        current = _clean_text(d.get("w1_admissibility"))
        if current == "admissible" or not eid:
            continue
        entity = _clean_text(d.get("functional_entity_class"))
        region = _clean_text(d.get("region"))
        mechanisms = _as_list(d.get("degradation_mechanisms"))
        questions = _as_list(d.get("affected_driving_question_candidates"))
        relevance = _clean_text(d.get("driving_relevance"))
        visual_claim = _clean_text(d.get("raw_visual_claim") or d.get("open_world_label"))
        has_specific_visual_anchor = bool(visual_claim and entity and entity != "background_artifact")
        has_locality = bool(region and region != "global_scene")
        has_mechanism = bool(mechanisms)
        has_operational_question = bool(set(questions).intersection(OPERATIONAL_QUESTIONS))
        has_driving_relevance = relevance in {"critical", "supportive"}
        structural_score = sum([
            has_specific_visual_anchor,
            has_locality,
            has_mechanism,
            has_operational_question,
            has_driving_relevance,
        ])
        candidate_false_negative = current in {"audit_only", "rejected"} and structural_score >= 4
        missing = []
        if not has_specific_visual_anchor:
            missing.append("specific_visual_anchor")
        if not has_locality:
            missing.append("locality")
        if not has_mechanism:
            missing.append("mechanism")
        if not has_operational_question:
            missing.append("operational_question")
        if not has_driving_relevance:
            missing.append("driving_relevance")
        records.append({
            "w1_id": eid,
            "current_admissibility": current,
            "has_specific_visual_anchor": has_specific_visual_anchor,
            "has_locality": has_locality,
            "has_mechanism": has_mechanism,
            "has_operational_question": has_operational_question,
            "has_driving_relevance": has_driving_relevance,
            "structural_review_score": structural_score,
            "candidate_false_negative_w1": candidate_false_negative,
            "missing_structural_fields": missing,
            "review_reason": (
                "non_admissible_w1_has_most_required_structure"
                if candidate_false_negative
                else "non_admissible_w1_missing_required_structure"
            ),
            "w1_admissibility_reasons": _as_list(d.get("w1_admissibility_reasons")),
            "entity_class": entity,
            "region": region,
            "affected_driving_question_candidates": questions,
            "degradation_mechanisms": mechanisms,
            "driving_relevance": relevance,
            "visual_claim": visual_claim[:240],
        })
    summary = {
        "num_reviewed_non_admissible_w1": len(records),
        "num_candidate_false_negative_w1": sum(1 for r in records if r.get("candidate_false_negative_w1")),
        "candidate_false_negative_w1_ids": [
            _clean_text(r.get("w1_id")) for r in records if r.get("candidate_false_negative_w1")
        ],
    }
    return {
        "schema_version": "v13_w1_admissibility_review_report_v1",
        "records": records,
        "summary": summary,
        "note": "Review report only; it does not change W1 admissibility or activate PLs.",
    }


def build_open_pl_candidate_audit(
    retained_tcs: Sequence[Dict[str, Any]],
    audit_only_tcs: Sequence[Dict[str, Any]],
    mapping_result: Dict[str, Any],
) -> Dict[str, Any]:
    records: List[Dict[str, Any]] = []
    fixed_active_links = {
        (_clean_text(_as_dict(link).get("tc_id")), _canonical_pl_key(_clean_text(_as_dict(link).get("pl_key"))))
        for link in _as_list(mapping_result.get("tc_pl_links"))
    }
    for tc in list(_as_list(retained_tcs)) + list(_as_list(audit_only_tcs)):
        d = _as_dict(tc)
        contexts = set(_as_list(d.get("traffic_rule_context")))
        entities = set(_as_list(d.get("involved_entities")))
        composition = _clean_text(d.get("composition_type"))
        if composition != "composite":
            continue
        candidate = ""
        if contexts.intersection({"traffic_management_context", "traffic_control_context"}) and entities.intersection({"vru", "vehicle", "road_structure", "obstruction"}):
            candidate = "temporary_traffic_management_interpretation_limitation"
        elif "vru_interaction_context" in contexts:
            candidate = "vru_interaction_interpretation_limitation"
        if not candidate:
            continue
        tc_id = _clean_text(d.get("tc_id"))
        if any(link[0] == tc_id for link in fixed_active_links):
            continue
        records.append({
            "open_pl_candidate": candidate,
            "supporting_tc_ids": [tc_id],
            "reason_fixed_pl_insufficient": "Composite TC expresses an interaction/context boundary that is broader than one fixed PL.",
            "status": "audit_only_for_future_ontology",
            "not_used_for_student_positive_label": True,
        })
    return {
        "schema_version": "v13_open_pl_candidate_audit_v1",
        "records": records,
        "summary": {
            "num_open_pl_candidates": len(records),
            "not_used_for_student_positive_label": True,
        },
    }


# ============================================================
# 5. Enhanced student and audit export
# ============================================================

def _build_evidence_graph(active_tcs: Sequence[Dict[str, Any]], tc_pl_links: Sequence[Dict[str, Any]]) -> Dict[str, List[str]]:
    graph: Dict[str, List[str]] = {}
    for tc in active_tcs:
        tc_id = _clean_text(tc.get("tc_id"))
        for eid in _as_list(tc.get("cited_w1_evidence")):
            eid = _clean_text(eid)
            if eid:
                graph.setdefault(eid, [])
                if tc_id not in graph[eid]:
                    graph[eid].append(tc_id)
    for link in tc_pl_links:
        tc_id = _clean_text(_as_dict(link).get("tc_id"))
        pl_key = _clean_text(_as_dict(link).get("pl_key"))
        if tc_id and pl_key:
            graph.setdefault(tc_id, [])
            if pl_key not in graph[tc_id]:
                graph[tc_id].append(pl_key)
    return graph


def _determine_scene_status_enhanced(
    evidence_ledger: Dict[str, Any],
    generated_tcs: Sequence[Dict[str, Any]],
    retained_tcs: Sequence[Dict[str, Any]],
    audit_only_tcs: Sequence[Dict[str, Any]],
    pl_hypotheses: Sequence[Dict[str, Any]],
    teacher_full: Dict[str, Any],
    rejected_tcs: Sequence[Dict[str, Any]],
    tc_pl_links: Sequence[Dict[str, Any]] = (),
    tc_generation_meta: Optional[Dict[str, Any]] = None,
) -> Tuple[str, bool, str, str]:
    num_eligible = int(_as_dict(evidence_ledger.get("ledger_meta")).get("num_tc_eligible", 0))
    ledger_meta = _as_dict(evidence_ledger.get("ledger_meta"))
    generation_meta = _as_dict(tc_generation_meta)
    if ledger_meta.get("semantic_generation_blocked") or ledger_meta.get("not_for_training"):
        reason = _clean_text(ledger_meta.get("blocked_reason") or ledger_meta.get("reason")) or "W1 semantic review failed closed"
        return "uncertain", True, "blocked_w1_generation_failed", reason
    if not retained_tcs:
        if num_eligible == 0:
            return "clean", True, "clean_scene", "No TC-eligible degraded driving-relevant W1 evidence was detected"
        if not generated_tcs:
            generation_source = _clean_text(generation_meta.get("source"))
            raw_count = int(generation_meta.get("num_raw_aggregated_candidates", 0) or generation_meta.get("num_raw_valid_candidates", 0) or 0)
            if raw_count > 0 and generation_source == "iso_review_contract_failed_no_fallback":
                return "uncertain", True, "iso_review_contract_failed", f"{raw_count} raw TC candidate(s) existed, but ISO21448 review failed its structural partition contract"
            if raw_count > 0 and generation_source == "image_first_review_all_audit_or_dropped":
                return "uncertain", True, "all_raw_tcs_audit_or_dropped_by_iso_review", f"{raw_count} raw TC candidate(s) were generated, but ISO21448 review assigned all to audit/drop"
            if raw_count > 0 and generation_source:
                return "uncertain", True, "raw_tc_exists_but_no_reviewed_tc", f"{raw_count} raw TC candidate(s) existed, but no reviewed TC survived; generation_source={generation_source}"
            return "uncertain", True, "no_generated_tc", f"W1 has {num_eligible} TC-eligible evidence item(s), but no TC candidate was generated"
        if len(audit_only_tcs) + len(rejected_tcs) >= len(generated_tcs):
            return (
                "uncertain",
                True,
                "all_tcs_audit_only_or_rejected",
                f"{len(generated_tcs)} TC candidate(s) were generated, but all were preserved as audit-only or rejected by evidence gates",
            )
        if rejected_tcs:
            return "uncertain", True, "tc_verification_failed", f"{len(rejected_tcs)} TC(s) were generated but rejected by evidence verification"
        return "uncertain", True, "no_retained_tc", f"W1 has {num_eligible} TC-eligible evidence item(s), but no TC passed reliability gates for PL activation"
    if not pl_hypotheses:
        if not tc_pl_links:
            return "non_clean", True, "no_accepted_tc_pl_link", f"{len(retained_tcs)} retained TC(s), but no TC-PL link passed LLM semantic mapping and activation rules"
        return "non_clean", True, "no_active_pl_after_final_gate", f"{len(retained_tcs)} retained TC(s) produced link candidates, but no final PL hypothesis survived"

    # Preserve compatibility with existing teacher quality gate when present.
    distillation_seed = _as_dict(teacher_full.get("distillation_seed"))
    quality_gate = _as_dict(distillation_seed.get("quality_gate"))
    if quality_gate and quality_gate.get("grounding_pass") is False:
        return "non_clean", True, "verification_failed", f"{len(pl_hypotheses)} PL(s) proposed but teacher quality gate reports grounding_pass=False"
    return "non_clean", False, "none", f"{len(retained_tcs)} retained TC(s) activated {len(pl_hypotheses)} PL(s)"


def _most_common_nonempty(values: Sequence[Any]) -> str:
    counts: Dict[str, int] = {}
    for value in values:
        s = _clean_text(value)
        if not s:
            continue
        counts[s] = counts.get(s, 0) + 1
    if not counts:
        return ""
    return sorted(counts.items(), key=lambda x: (-x[1], x[0]))[0][0]


def _ledger_evidence_by_id(evidence_ledger: Dict[str, Any]) -> Dict[str, Dict[str, Any]]:
    return {
        _clean_text(item.get("evidence_id")): _as_dict(item)
        for item in _as_list(evidence_ledger.get("w1_evidence_items"))
        if _clean_text(_as_dict(item).get("evidence_id"))
    }


def _tc_trace_regions(tc: Dict[str, Any], evidence_by_id: Dict[str, Dict[str, Any]]) -> List[str]:
    """Collect region fields already present in TC/W1 trace; never infer from text."""
    regions: List[str] = []
    for value in [tc.get("scope"), *_as_list(tc.get("region_scope")), *_as_list(tc.get("region_span"))]:
        region = _clean_text(value)
        if region in REGION_SECTORS:
            regions.append(region)
    for eid in _as_list(tc.get("cited_w1_evidence")) or _as_list(tc.get("cited_evidence_ids")):
        evidence = evidence_by_id.get(_clean_text(eid), {})
        for field in ("region", "area"):
            region = _clean_text(evidence.get(field))
            if region in REGION_SECTORS:
                regions.append(region)
    return _dedup(regions, max_n=8)


def _build_export_tuples_enhanced(
    pl_hypotheses: Sequence[Dict[str, Any]],
    teacher_full: Dict[str, Any],
    retained_tcs: Sequence[Dict[str, Any]] = (),
    tc_pl_links: Sequence[Dict[str, Any]] = (),
    evidence_ledger: Optional[Dict[str, Any]] = None,
) -> List[Dict[str, Any]]:
    tcs_by_id = {_clean_text(tc.get("tc_id")): _as_dict(tc) for tc in retained_tcs}
    evidence_by_id = _ledger_evidence_by_id(_as_dict(evidence_ledger))
    active_pls = [_clean_text(pl.get("pl_key")) for pl in pl_hypotheses if _clean_text(pl.get("pl_key"))]
    out: List[Dict[str, Any]] = []

    for pl_key in active_pls:
        links = [
            _as_dict(link) for link in tc_pl_links
            if _clean_text(_as_dict(link).get("pl_key")) == pl_key
            and _clean_text(_as_dict(link).get("relevance_label")) in {"strong", "moderate"}
        ]
        if not links:
            continue
        strong_links = [link for link in links if _clean_text(link.get("relevance_label")) == "strong"]
        source_links = strong_links or links
        source_tc_ids = _dedup([link.get("tc_id") for link in source_links])
        source_tcs = [tcs_by_id.get(tc_id, {}) for tc_id in source_tc_ids]
        mechanisms = _dedup([m for tc in source_tcs for m in _as_list(tc.get("mechanisms"))])
        evidence_ids = _dedup([eid for tc in source_tcs for eid in _as_list(tc.get("cited_w1_evidence"))])
        scopes = _dedup([region for tc in source_tcs for region in _tc_trace_regions(tc, evidence_by_id)], max_n=8)
        roles = _dedup([link.get("role") for link in source_links])
        relevance_labels = [_clean_text(link.get("relevance_label")) for link in source_links]
        scores = [CONFIDENCE_TO_SCORE.get(_normalize_confidence_label(tc.get("confidence_label")), 0.5) for tc in source_tcs]
        target = _most_common_nonempty([tc.get("affected_entity_class") for tc in source_tcs])
        scope = _most_common_nonempty(scopes)
        immediacy = _most_common_nonempty([tc.get("immediacy") for tc in source_tcs])
        complete = bool(target and scope and immediacy and mechanisms and evidence_ids)
        out.append({
            "pl_key": pl_key,
            "source_tc_ids": source_tc_ids,
            "target": target,
            "scope": scope,
            "supporting_scopes": scopes,
            "immediacy": immediacy,
            "mechanisms": mechanisms,
            "supporting_w1_evidence": evidence_ids,
            "link_roles": roles,
            "mean_relevance": "strong" if "strong" in relevance_labels else "moderate",
            "confidence": round(statistics.mean(scores), 3) if scores else 0.0,
            "export_quality": "complete" if complete else "incomplete",
            "export_note": "derived_from_tc_pl_links",
        })
    if out:
        return out

    distillation_seed = _as_dict(teacher_full.get("distillation_seed"))
    retained_exports = _as_list(distillation_seed.get("retained_exports"))
    active_pl_set = set(active_pls)
    for export in retained_exports:
        ed = _as_dict(export)
        pl_key = _clean_text(ed.get("pl_key"))
        if pl_key and active_pl_set and pl_key not in active_pl_set and _canonical_pl_key(pl_key) not in {_canonical_pl_key(x) for x in active_pl_set}:
            continue
        out.append({
            "pl_key": pl_key,
            "target": ed.get("export_target", ed.get("target", "")),
            "scope": ed.get("export_scope", ed.get("scope", "")),
            "immediacy": ed.get("export_immediacy", ed.get("immediacy", "")),
            "mechanisms": ed.get("export_mechanisms", ed.get("mechanisms", [])),
            "confidence": ed.get("export_confidence", ed.get("confidence", 0.0)),
            "export_quality": "partial",
            "export_note": "derived_from_teacher_retained_export",
        })
    return out


def export_student_structured_v13_enhanced(
    evidence_ledger: Dict[str, Any],
    generated_tcs: Sequence[Dict[str, Any]],
    retained_tcs: Sequence[Dict[str, Any]],
    rejected_tcs: Sequence[Dict[str, Any]],
    audit_only_tcs: Sequence[Dict[str, Any]],
    tc_pl_links: Sequence[Dict[str, Any]],
    rejected_tc_pl_links: Sequence[Dict[str, Any]],
    pl_hypotheses: Sequence[Dict[str, Any]],
    teacher_full: Dict[str, Any],
    image_url: str = "",
    image_file: str = "",
    tc_generation_meta: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    scene_status, abstain, abstain_reason, abstain_details = _determine_scene_status_enhanced(
        evidence_ledger=evidence_ledger,
        generated_tcs=generated_tcs,
        retained_tcs=retained_tcs,
        audit_only_tcs=audit_only_tcs,
        pl_hypotheses=pl_hypotheses,
        teacher_full=teacher_full,
        rejected_tcs=rejected_tcs,
        tc_pl_links=tc_pl_links,
        tc_generation_meta=tc_generation_meta,
    )

    active_tcs: List[Dict[str, Any]] = []
    for tc in retained_tcs:
        d = _as_dict(tc)
        active_tcs.append({
            "tc_id": _clean_text(d.get("tc_id")),
            "description": _clean_text(d.get("tc_statement") or d.get("description")),
            "visible_condition": _clean_text(d.get("visible_condition") or d.get("tc_statement") or d.get("description")),
            "visible_objects": _as_list(d.get("visible_objects")),
            "condition_type": _as_list(d.get("condition_type")),
            "functional_insufficiency_hypothesis": _as_list(d.get("functional_insufficiency_hypothesis")),
            "affected_functions": _as_list(d.get("affected_functions") or d.get("affected_operational_questions")),
            "sotif_chain": _as_dict(d.get("sotif_chain")),
            "iso21448_review": _as_dict(d.get("iso21448_review")),
            "semantic_verdict": _as_dict(d.get("semantic_verdict")),
            "tc_review_strength": _clean_text(d.get("tc_review_strength")),
            "merge_source_tc_ids": _as_list(d.get("merge_source_tc_ids")),
            "planning_relevance_hint": _as_list(d.get("planning_relevance_hint")),
            "why_this_is_tc": _clean_text(d.get("why_this_is_tc")),
            "w1_support_status": _clean_text(d.get("w1_support_status")),
            "direct_support_w1": _as_list(d.get("direct_support_w1")),
            "context_support_w1": _as_list(d.get("context_support_w1")),
            "tc_visual_condition_issues": _as_list(d.get("tc_visual_condition_issues")),
            "affected_operational_question": _clean_text(d.get("affected_operational_question")),
            "affected_entity_class": _clean_text(d.get("affected_entity_class")),
            "open_world_entity_label": _clean_text(d.get("open_world_entity_label")),
            "scope": _clean_text(d.get("scope")),
            "immediacy": _clean_text(d.get("immediacy")),
            "mechanisms": _as_list(d.get("mechanisms")),
            "driving_relevance": _clean_text(d.get("driving_relevance")),
            "confidence": _clean_text(d.get("confidence_label")),
            "severity": _clean_text(d.get("severity_label") or d.get("severity")),
            "cited_w1_evidence": _as_list(d.get("cited_w1_evidence")),
            "self_consistency_score": d.get("self_consistency_score", 1.0),
            "tc_activation_tier": _clean_text(d.get("tc_activation_tier")),
            "tc_gate_reasons": _as_list(d.get("tc_gate_reasons")),
            "eligible_for_pl_activation": bool(d.get("eligible_for_pl_activation")),
            "group_id": _clean_text(d.get("group_id") or d.get("visual_trigger_group_id")),
            "visual_trigger_group_id": _clean_text(d.get("visual_trigger_group_id") or d.get("group_id")),
            "visual_trigger_condition": _clean_text(d.get("visual_trigger_condition")),
            "affected_operational_questions": _as_list(d.get("affected_operational_questions")),
            "secondary_questions": _as_list(d.get("secondary_questions")),
            "secondary_possible_functions": _as_list(d.get("secondary_possible_functions")),
            "candidate_context_functions": _as_list(d.get("candidate_context_functions")),
            "region_span": _as_list(d.get("region_span")),
            "functional_impact": _clean_text(d.get("functional_impact")),
            "activation_margin": _clean_text(d.get("activation_margin")),
            "functional_impact_score": d.get("functional_impact_score", 0.0),
            "calibration_reasons": _as_list(d.get("calibration_reasons")),
            "composition_type": _clean_text(d.get("composition_type")) or "single_w1",
            "primary_w1_ids": _as_list(d.get("primary_w1_ids")),
            "supporting_w1_ids": _as_list(d.get("supporting_w1_ids")),
            "region_scope": _as_list(d.get("region_scope")),
            "involved_entities": _as_list(d.get("involved_entities")),
            "entity_relations": _as_list(d.get("entity_relations")),
            "traffic_rule_context": _as_list(d.get("traffic_rule_context")),
            "expert_rationale_structured": _as_dict(d.get("expert_rationale_structured")),
            "affected_entity_or_scene_element": _clean_text(d.get("affected_entity_or_scene_element")),
            "locality_or_region": _clean_text(d.get("locality_or_region")),
            "perception_function_hint": _clean_text(d.get("perception_function_hint")),
            "functional_perception_impact": _clean_text(d.get("functional_perception_impact")),
            "mechanism_family": _as_list(d.get("mechanism_family")),
            "ontology_annotations": _as_dict(d.get("ontology_annotations")),
            "ontology_annotation_status": _clean_text(d.get("ontology_annotation_status")),
            "missing_annotation_fields": _as_list(d.get("missing_annotation_fields")),
        })

    active_pls = [_clean_text(pl.get("pl_key")) for pl in pl_hypotheses if _clean_text(pl.get("pl_key"))]
    primary_pls: List[str] = []
    secondary_pls: List[str] = []
    for pl in pl_hypotheses:
        pl_key = _clean_text(_as_dict(pl).get("pl_key"))
        if not pl_key:
            continue
        if _as_list(_as_dict(pl).get("primary_tcs")):
            primary_pls.append(pl_key)
        else:
            secondary_pls.append(pl_key)

    evidence_graph = _build_evidence_graph(active_tcs, tc_pl_links)
    export_tuples = [] if abstain else _build_export_tuples_enhanced(
        pl_hypotheses,
        teacher_full,
        retained_tcs,
        tc_pl_links,
        evidence_ledger=evidence_ledger,
    )

    if pl_hypotheses:
        overall_confidence = statistics.mean(float(_as_dict(pl).get("average_tc_confidence", 0.0)) for pl in pl_hypotheses)
    elif retained_tcs:
        overall_confidence = statistics.mean(CONFIDENCE_TO_SCORE.get(_normalize_confidence_label(tc.get("confidence_label")), 0.5) for tc in retained_tcs)
    else:
        overall_confidence = 0.0

    reliability_summary = {
        "support_levels": {},
        "conflict_levels": {},
        "ignorance_levels": {},
    }
    for tc in retained_tcs:
        rel = _as_dict(tc.get("evidence_reliability"))
        for field, bucket in [
            ("support_level", "support_levels"),
            ("conflict_level", "conflict_levels"),
            ("ignorance_level", "ignorance_levels"),
        ]:
            val = _clean_text(rel.get(field)) or "unknown"
            reliability_summary[bucket][val] = reliability_summary[bucket].get(val, 0) + 1
    admissibility_summary = _as_dict(_as_dict(evidence_ledger.get("ledger_meta")).get("w1_admissibility_distribution"))

    return {
        "image_url": image_url or "",
        "image_path": image_file or "",
        "scene_status": scene_status,
        "active_tcs": active_tcs,
        "tc_count": len(active_tcs),
        "active_pls": active_pls,
        "primary_pls": _dedup(primary_pls),
        "secondary_pls": _dedup(secondary_pls),
        "pl_count": len(_dedup(active_pls)),
        "tc_pl_links": list(tc_pl_links),
        "export_tuples": export_tuples,
        "evidence_graph": evidence_graph,
        "evidence_admissibility": admissibility_summary,
        "evidence_reliability": reliability_summary,
        "rejected_tcs": [
            {
                "tc_id": _clean_text(tc.get("tc_id")),
                "description": _clean_text(tc.get("tc_statement") or tc.get("description")),
                "rejection_reason": _clean_text(tc.get("rejection_reason")) or _clean_text(_as_dict(tc.get("evidence_reliability")).get("retain_reason")),
                "tc_activation_tier": _clean_text(tc.get("tc_activation_tier")),
                "failure_reasons": _as_list(tc.get("tc_gate_reasons")),
                "cited_w1_evidence": _as_list(tc.get("cited_w1_evidence")),
                "functional_impact": _clean_text(tc.get("functional_impact")),
                "activation_margin": _clean_text(tc.get("activation_margin")),
                "functional_impact_score": tc.get("functional_impact_score", 0.0),
                "composition_type": _clean_text(tc.get("composition_type")) or "single_w1",
                "primary_w1_ids": _as_list(tc.get("primary_w1_ids")),
                "supporting_w1_ids": _as_list(tc.get("supporting_w1_ids")),
                "ontology_annotations": _as_dict(tc.get("ontology_annotations")),
                "ontology_annotation_status": _clean_text(tc.get("ontology_annotation_status")),
                "missing_annotation_fields": _as_list(tc.get("missing_annotation_fields")),
                "functional_perception_impact": _clean_text(tc.get("functional_perception_impact")),
                "semantic_verdict": _as_dict(tc.get("semantic_verdict")),
            }
            for tc in rejected_tcs
        ],
        "audit_only_tcs": [
            {
                "tc_id": _clean_text(tc.get("tc_id")),
                "description": _clean_text(tc.get("tc_statement") or tc.get("description")),
                "audit_reason": _clean_text(_as_dict(tc.get("evidence_reliability")).get("retain_reason")),
                "tc_activation_tier": _clean_text(tc.get("tc_activation_tier")),
                "failure_reasons": _as_list(tc.get("tc_gate_reasons")),
                "cited_w1_evidence": _as_list(tc.get("cited_w1_evidence")),
                "functional_impact": _clean_text(tc.get("functional_impact")),
                "activation_margin": _clean_text(tc.get("activation_margin")),
                "functional_impact_score": tc.get("functional_impact_score", 0.0),
                "composition_type": _clean_text(tc.get("composition_type")) or "single_w1",
                "primary_w1_ids": _as_list(tc.get("primary_w1_ids")),
                "supporting_w1_ids": _as_list(tc.get("supporting_w1_ids")),
                "ontology_annotations": _as_dict(tc.get("ontology_annotations")),
                "ontology_annotation_status": _clean_text(tc.get("ontology_annotation_status")),
                "missing_annotation_fields": _as_list(tc.get("missing_annotation_fields")),
                "functional_perception_impact": _clean_text(tc.get("functional_perception_impact")),
                "semantic_verdict": _as_dict(tc.get("semantic_verdict")),
            }
            for tc in audit_only_tcs
        ],
        "rejected_tc_pl_links": list(rejected_tc_pl_links),
        "abstain": abstain,
        "abstain_reason": abstain_reason,
        "abstain_details": abstain_details,
        "not_for_training": bool(_as_dict(evidence_ledger.get("ledger_meta")).get("not_for_training"))
        or abstain_reason == "blocked_w1_generation_failed",
        "blocked_reason": abstain_reason if abstain_reason == "blocked_w1_generation_failed" else "",
        "overall_confidence": round(float(overall_confidence), 3),
        "schema_version": "student_structured_v13",
        "schema_variant": "evidence_enhanced",
    }


def export_student_reasoning_light_v13_enhanced(
    student_structured: Dict[str, Any],
    image_url: str = "",
    image_file: str = "",
    sample_id: str = "",
) -> List[Dict[str, Any]]:
    """Build compact per-unit rationales for a small student model."""
    records: List[Dict[str, Any]] = []
    links_by_pl: Dict[str, List[Dict[str, Any]]] = {}
    tcs_by_id = {_clean_text(tc.get("tc_id")): _as_dict(tc) for tc in _as_list(student_structured.get("active_tcs"))}
    for link in _as_list(student_structured.get("tc_pl_links")):
        ld = _as_dict(link)
        links_by_pl.setdefault(_clean_text(ld.get("pl_key")), []).append(ld)

    def _base(unit_type: str, unit_id: str, target: str, rationale: str) -> Dict[str, Any]:
        return {
            "sample_id": sample_id,
            "image_url": image_url or "",
            "image_path": image_file or "",
            "unit_type": unit_type,
            "unit_id": unit_id,
            "target": target,
            "rationale": rationale[:360],
            "rationale_type": unit_type,
            "schema_version": "student_reasoning_light_v13",
            "schema_variant": "evidence_enhanced",
        }

    if not student_structured.get("abstain"):
        for pl in _as_list(student_structured.get("active_pls")):
            pl_key = _clean_text(pl)
            links = links_by_pl.get(pl_key, [])
            tc_ids = _dedup([_clean_text(link.get("tc_id")) for link in links])
            cited = _dedup([
                eid
                for tc_id in tc_ids
                for eid in _as_list(tcs_by_id.get(tc_id, {}).get("cited_w1_evidence"))
            ])
            tc_desc = _clean_text(tcs_by_id.get(tc_ids[0], {}).get("description")) if tc_ids else ""
            rationale = (
                f"Activate {pl_key}: retained TC(s) {tc_ids} cite W1 evidence {cited}; "
                f"main condition: {tc_desc}"
            )
            records.append(_base("active_pl", pl_key, "activate", rationale))
    else:
        rationale = f"Abstain because {student_structured.get('abstain_reason')}: {student_structured.get('abstain_details')}"
        records.append(_base("abstention", _clean_text(student_structured.get("abstain_reason")), "abstain", rationale))

    boundary_parts: List[str] = []
    audit_only = _as_list(student_structured.get("audit_only_tcs"))
    rejected = _as_list(student_structured.get("rejected_tcs"))
    rejected_links = _as_list(student_structured.get("rejected_tc_pl_links"))
    if audit_only:
        boundary_parts.append(f"{len(audit_only)} audit-only TC(s)")
    if rejected:
        boundary_parts.append(f"{len(rejected)} rejected TC(s)")
    if rejected_links:
        boundary_parts.append(f"{len(rejected_links)} rejected TC-PL link(s)")
    if boundary_parts:
        examples = []
        for tc in audit_only[:2]:
            examples.append(f"{_clean_text(_as_dict(tc).get('tc_id'))}:{','.join(_as_list(_as_dict(tc).get('failure_reasons'))[:3])}")
        for tc in rejected[:2]:
            examples.append(f"{_clean_text(_as_dict(tc).get('tc_id'))}:{','.join(_as_list(_as_dict(tc).get('failure_reasons'))[:3])}")
        rationale = "Boundary signals preserved: " + "; ".join(boundary_parts)
        if examples:
            rationale += ". Examples: " + "; ".join(examples)
        records.append(_base("boundary_summary", "boundary_summary", "boundary", rationale))

    if not records:
        records.append(_base("abstention", "empty_student_record", "abstain", "Abstain because no active PL or boundary unit was available."))
    return records


def export_student_boundary_v13_enhanced(
    student_structured: Dict[str, Any],
    sample_id: str = "",
    image_url: str = "",
    image_file: str = "",
    max_rejected_links: int = 40,
) -> List[Dict[str, Any]]:
    """Create real boundary-unit records without fabricating TC/link units."""
    records: List[Dict[str, Any]] = []

    def _record(unit_type: str, unit_id: str, target: str, reason: str, failure_reasons: Sequence[Any], evidence: Sequence[Any], input_summary: str) -> Dict[str, Any]:
        return {
            "sample_id": sample_id,
            "image_url": image_url or "",
            "image_path": image_file or "",
            "unit_type": unit_type,
            "unit_id": unit_id,
            "input_summary": input_summary[:300],
            "target": target,
            "failure_reasons": [_clean_text(x) for x in failure_reasons if _clean_text(x)],
            "supporting_w1_evidence": [_clean_text(x) for x in evidence if _clean_text(x)],
            "reason": reason[:300],
            "schema_version": "student_boundary_v13",
            "schema_variant": "evidence_enhanced",
        }

    for tc in _as_list(student_structured.get("audit_only_tcs")):
        d = _as_dict(tc)
        records.append(_record(
            "audit_only_tc",
            _clean_text(d.get("tc_id")),
            "boundary",
            _clean_text(d.get("audit_reason")) or "TC is preserved for audit but not activation",
            _as_list(d.get("failure_reasons")),
            _as_list(d.get("cited_w1_evidence")),
            _clean_text(d.get("description")),
        ))
    for tc in _as_list(student_structured.get("rejected_tcs")):
        d = _as_dict(tc)
        records.append(_record(
            "rejected_tc",
            _clean_text(d.get("tc_id")),
            "reject",
            _clean_text(d.get("rejection_reason")) or "TC rejected by reliability gate",
            _as_list(d.get("failure_reasons")),
            _as_list(d.get("cited_w1_evidence")),
            _clean_text(d.get("description")),
        ))
    for link in _as_list(student_structured.get("rejected_tc_pl_links"))[:max_rejected_links]:
        d = _as_dict(link)
        unit_id = f"{_clean_text(d.get('tc_id'))}->{_clean_text(d.get('pl_key'))}"
        records.append(_record(
            "rejected_tc_pl_link",
            unit_id,
            "not_activate",
            _clean_text(d.get("rejection_reason")) or "TC-PL link rejected",
            [_clean_text(d.get("rejection_reason")), _clean_text(d.get("gate_reason"))],
            [],
            f"{unit_id} relevance={_clean_text(d.get('relevance_label'))}",
        ))
    if student_structured.get("abstain"):
        records.append(_record(
            "abstention_negative",
            _clean_text(student_structured.get("abstain_reason")),
            "abstain",
            _clean_text(student_structured.get("abstain_details")) or _clean_text(student_structured.get("abstain_reason")),
            [_clean_text(student_structured.get("abstain_reason"))],
            [],
            "sample-level abstention negative",
        ))
    return records


def _compact_reason_class(reasons: Sequence[Any]) -> str:
    reason_set = {_clean_text(x) for x in reasons if _clean_text(x)}
    if not reason_set:
        return "unspecified_boundary"
    if "near_duplicate_tc" in reason_set:
        return "duplicate_boundary"
    if "single_evidence_support" in reason_set or "borderline_functional_impact" in reason_set:
        return "weak_evidence_boundary"
    if "possible_confidence" in reason_set or "medium_ignorance" in reason_set or "high_ignorance" in reason_set:
        return "uncertainty_boundary"
    if any("not_supported" in x or "unsupported" in x for x in reason_set):
        return "unsupported_boundary"
    if any("anchor" in x or "requires" in x for x in reason_set):
        return "ontology_boundary"
    if any("admissibility" in x or "candidate" in x or "entity_class" in x for x in reason_set):
        return "ontology_boundary"
    return sorted(reason_set)[0]


def export_student_decision_compact_v13(
    student_structured: Dict[str, Any],
    sample_id: str = "",
    image_url: str = "",
    image_file: str = "",
) -> Dict[str, Any]:
    """Sample-level compact target for small 2B student models."""
    active_tcs = _as_list(student_structured.get("active_tcs"))
    audit_only = _as_list(student_structured.get("audit_only_tcs"))
    rejected = _as_list(student_structured.get("rejected_tcs"))
    rejected_links = _as_list(student_structured.get("rejected_tc_pl_links"))
    supporting_tc_ids = _dedup([_clean_text(tc.get("tc_id")) for tc in active_tcs])
    supporting_w1 = _dedup([eid for tc in active_tcs for eid in _as_list(_as_dict(tc).get("cited_w1_evidence"))])
    decision = "abstain" if student_structured.get("abstain") else "activate"
    active_pls = _as_list(student_structured.get("active_pls"))
    reason = _clean_text(student_structured.get("abstain_reason")) if decision == "abstain" else "accepted_tc_pl_link"
    if decision == "activate":
        short_reason = f"Activate {active_pls} from retained TC(s) {supporting_tc_ids} with accepted TC-PL links."
    else:
        short_reason = f"Abstain because {reason}: {_clean_text(student_structured.get('abstain_details'))}"
    return {
        "sample_id": sample_id,
        "image_url": image_url or "",
        "image_path": image_file or "",
        "decision": decision,
        "active_pls": active_pls,
        "abstain_reason": reason if decision == "abstain" else "none",
        "supporting_tc_ids": supporting_tc_ids,
        "supporting_w1_evidence": supporting_w1,
        "boundary_summary": {
            "audit_only_tcs": len(audit_only),
            "rejected_tcs": len(rejected),
            "rejected_tc_pl_links": len(rejected_links),
        },
        "short_reason": short_reason[:360],
        "schema_version": "student_decision_compact_v13",
        "schema_variant": "evidence_enhanced",
    }


def export_student_boundary_compact_v13(
    boundary_records: Sequence[Dict[str, Any]],
    max_records: int = 80,
) -> List[Dict[str, Any]]:
    """Compact boundary targets, suitable for downsampling before SFT."""
    out: List[Dict[str, Any]] = []
    for rec in boundary_records[:max_records]:
        d = _as_dict(rec)
        reasons = _as_list(d.get("failure_reasons"))
        out.append({
            "sample_id": _clean_text(d.get("sample_id")),
            "image_url": _clean_text(d.get("image_url")),
            "image_path": _clean_text(d.get("image_path")),
            "unit_type": _clean_text(d.get("unit_type")),
            "unit_id": _clean_text(d.get("unit_id")),
            "decision": _clean_text(d.get("target")),
            "reason_class": _compact_reason_class(reasons or [_clean_text(d.get("reason"))]),
            "short_reason": _clean_text(d.get("reason"))[:240],
            "schema_version": "student_boundary_compact_v13",
            "schema_variant": "evidence_enhanced",
        })
    return out


def export_student_tc_composition_compact_v13(
    student_structured: Dict[str, Any],
    sample_id: str = "",
    image_url: str = "",
    image_file: str = "",
) -> List[Dict[str, Any]]:
    records: List[Dict[str, Any]] = []
    for unit_type, target in [("active_tcs", "activate"), ("audit_only_tcs", "audit_only"), ("rejected_tcs", "reject")]:
        for tc in _as_list(student_structured.get(unit_type)):
            d = _as_dict(tc)
            tc_id = _clean_text(d.get("tc_id"))
            if not tc_id:
                continue
            evidence_roles: List[Dict[str, str]] = []
            for eid in _as_list(d.get("primary_w1_ids")):
                if _clean_text(eid):
                    evidence_roles.append({"w1_id": _clean_text(eid), "role": "primary"})
            for eid in _as_list(d.get("supporting_w1_ids")):
                if _clean_text(eid):
                    evidence_roles.append({"w1_id": _clean_text(eid), "role": "supporting"})
            if not evidence_roles:
                for eid in _as_list(d.get("cited_w1_evidence")):
                    if _clean_text(eid):
                        evidence_roles.append({"w1_id": _clean_text(eid), "role": "cited"})
            records.append({
                "sample_id": sample_id,
                "image_url": image_url or "",
                "image_path": image_file or "",
                "tc_id": tc_id,
                "tc_composition_type": _clean_text(d.get("composition_type")) or "single_w1",
                "compact_evidence_roles": evidence_roles,
                "decision": target,
                "active_pls": _as_list(student_structured.get("active_pls")) if target == "activate" else [],
                "boundary_reason": ",".join(_as_list(d.get("failure_reasons")))[:240] if target != "activate" else "",
                "schema_version": "student_tc_composition_compact_v13",
                "schema_variant": "evidence_enhanced",
            })
    return records


def _score_student_vlm_w1(
    w1: Dict[str, Any],
    used_by_active_tc: bool = False,
    used_by_boundary: bool = False,
) -> float:
    score = 0.0
    if used_by_active_tc:
        score += 6.0
    if used_by_boundary:
        score += 2.0
    if _clean_text(w1.get("w1_admissibility")) == "admissible":
        score += 3.0
    elif _clean_text(w1.get("w1_admissibility")) == "audit_only":
        score += 1.0
    if _clean_text(w1.get("driving_relevance")) == "critical":
        score += 2.0
    elif _clean_text(w1.get("driving_relevance")) == "supportive":
        score += 1.0
    if _clean_text(w1.get("functional_entity_class")) in {"vru", "road_structure", "traffic_control", "obstruction"}:
        score += 1.0
    if _as_list(w1.get("degradation_mechanisms")):
        score += 1.0
    if _clean_text(w1.get("confidence_label")) in {"confirmed", "probable"}:
        score += 1.0
    return score


def _compact_w1_alias(index: int) -> str:
    return f"E{index}"


def _compact_tc_alias(index: int) -> str:
    return f"T{index}"


def _compact_tc_text(tc: Dict[str, Any], max_len: int = 180) -> str:
    text = _clean_text(
        tc.get("visible_condition")
        or tc.get("tc_statement")
        or tc.get("description")
        or tc.get("challenge_text")
        or tc.get("functional_perception_impact")
    )
    text = re.sub(r"\s+", " ", text).strip()
    return text


def _student_link_rank(link: Dict[str, Any], tc: Dict[str, Any]) -> Tuple[Any, ...]:
    reliability = _as_dict(tc.get("evidence_reliability"))
    support_level = _clean_text(reliability.get("support_level"))
    conflict_level = _clean_text(reliability.get("conflict_level"))
    ignorance_level = _clean_text(reliability.get("ignorance_level"))
    return (
        {"strong": 0, "moderate": 1}.get(_clean_text(link.get("relevance_label")), 9),
        {"retain_primary": 0, "retain_secondary": 1}.get(_clean_text(tc.get("tc_activation_tier")), 9),
        -CONFIDENCE_TO_SCORE.get(_normalize_confidence_label(tc.get("confidence_label") or tc.get("confidence")), 0.2),
        {"high": 0, "medium": 1, "low": 2, "none": 3}.get(support_level, 9),
        {"none": 0, "medium": 1, "high": 2}.get(conflict_level, 9),
        {"low": 0, "medium": 1, "high": 2}.get(ignorance_level, 9),
        -len(_as_list(tc.get("cited_w1_evidence"))),
        -float(tc.get("functional_impact_score", 0.0) or 0.0),
        -float(tc.get("self_consistency_score", 0.0) or 0.0),
        _clean_text(tc.get("tc_id")),
    )


def _student_w1_visual_salience_score(w: Dict[str, Any]) -> float:
    region = _clean_text(w.get("region"))
    entity = _clean_text(w.get("functional_entity_class"))
    mechanisms = set(_as_list(w.get("degradation_mechanisms")))
    questions = set(_as_list(w.get("affected_driving_question_candidates")))
    score = 0.0
    score += {
        "front_center": 3.0,
        "front_left": 2.5,
        "front_right": 2.5,
        "left_adjacent_lane": 2.0,
        "right_adjacent_lane": 2.0,
        "left_roadside": 1.5,
        "right_roadside": 1.5,
        "far_ahead": 1.0,
    }.get(region, 0.3)
    score += {
        "traffic_control": 2.5,
        "vru": 2.4,
        "road_structure": 2.2,
        "obstruction": 2.0,
        "vehicle": 1.7,
        "visibility_field": 1.0,
    }.get(entity, 0.0)
    if mechanisms.intersection({"partial_occlusion", "roadside_screening"}):
        score += 1.5
    if mechanisms.intersection({"haze", "haze_visibility", "low_contrast", "far_distance"}):
        score += 0.7
    if questions.intersection({"road_structure_boundary", "free_space_occupancy", "traffic_control_recognition", "observability"}):
        score += 1.0
    if w.get("salient_tc_coverage_candidate"):
        score += 1.0
    return score


def _student_tc_visual_salience_score(tc: Dict[str, Any], w1_lookup: Dict[str, Dict[str, Any]]) -> float:
    cited = [_clean_text(x) for x in _as_list(tc.get("cited_w1_evidence")) if _clean_text(x)]
    if not cited:
        return 0.0
    return max((_student_w1_visual_salience_score(w1_lookup.get(eid, {})) for eid in cited), default=0.0)


def _student_tc_merge_signature(tc: Dict[str, Any]) -> Tuple[Any, ...]:
    d = _as_dict(tc)
    group_id = _clean_text(d.get("group_id") or d.get("visual_trigger_group_id"))
    if group_id:
        return ("visual_trigger_group", group_id)
    cited = _dedup([_clean_text(x) for x in _as_list(d.get("cited_w1_evidence")) if _clean_text(x)], max_n=8)
    primary = _dedup([_clean_text(x) for x in _as_list(d.get("primary_w1_ids")) if _clean_text(x)], max_n=8)
    cited_key = tuple(cited[:4] or primary[:2])
    mechanism_key = tuple(sorted(_dedup([_clean_text(x) for x in _as_list(d.get("mechanisms")) if _clean_text(x)], max_n=6)))
    region_key = tuple(sorted(_dedup([_clean_text(x) for x in _as_list(d.get("region_scope")) if _clean_text(x)], max_n=6)))
    if not region_key:
        region_key = (_clean_text(d.get("scope")) or "global_scene",)
    entity_key = _clean_text(d.get("affected_entity_class")) or "unknown_relevant_object"
    scope_key = _clean_text(d.get("scope")) or "global_scene"
    question_key = _clean_text(d.get("affected_operational_question"))
    if cited_key:
        return (entity_key, scope_key, region_key, question_key, cited_key)
    return (entity_key, scope_key, region_key, mechanism_key, cited_key)


def _student_tc_merge_rank(tc: Dict[str, Any]) -> Tuple[Any, ...]:
    d = _as_dict(tc)
    tier = _clean_text(d.get("tc_activation_tier"))
    tier_rank = {"retain_primary": 3, "retain_secondary": 2, "audit_only": 1, "reject": 0}.get(tier, 0)
    cited_count = len(_as_list(d.get("cited_w1_evidence")))
    quality_rank = {"image_specific": 2, "missing": 0, "template_like": -2}.get(_clean_text(d.get("tc_text_quality")), 1)
    conf_rank = {"confirmed": 3, "probable": 2, "possible": 1, "uncertain": 0}.get(_clean_text(d.get("confidence")), 0)
    return (
        tier_rank,
        cited_count,
        quality_rank,
        conf_rank,
        _clean_text(d.get("tc_id")),
    )


def _merge_student_active_tcs(active_tcs: Sequence[Dict[str, Any]]) -> Tuple[List[Dict[str, Any]], Dict[str, str]]:
    groups: Dict[Tuple[Any, ...], List[Dict[str, Any]]] = {}
    for raw in active_tcs:
        d = _as_dict(raw)
        groups.setdefault(_student_tc_merge_signature(d), []).append(d)

    merged: List[Dict[str, Any]] = []
    source_to_canonical: Dict[str, str] = {}
    for group in groups.values():
        if not group:
            continue
        ranked = sorted(group, key=_student_tc_merge_rank, reverse=True)
        rep = dict(ranked[0])
        source_ids = _dedup([
            sid
            for tc in group
            for sid in (
                [_clean_text(x) for x in _as_list(tc.get("merged_tc_ids")) if _clean_text(x)]
                or [_clean_text(tc.get("tc_id"))]
            )
            if sid
        ], max_n=12)
        merged_evidence = _dedup([_clean_text(eid) for tc in group for eid in _as_list(tc.get("cited_w1_evidence")) if _clean_text(eid)], max_n=12)
        merged_primary = _dedup([_clean_text(eid) for tc in group for eid in _as_list(tc.get("primary_w1_ids")) if _clean_text(eid)], max_n=8)
        merged_supporting = _dedup([_clean_text(eid) for tc in group for eid in _as_list(tc.get("supporting_w1_ids")) if _clean_text(eid)], max_n=8)
        merged_regions = _dedup([_clean_text(x) for tc in group for x in _as_list(tc.get("region_scope")) if _clean_text(x)], max_n=8)
        merged_entities = _dedup([_clean_text(x) for tc in group for x in _as_list(tc.get("involved_entities")) if _clean_text(x)], max_n=8)
        merged_mechanisms = _dedup([_clean_text(x) for tc in group for x in _as_list(tc.get("mechanisms")) if _clean_text(x)], max_n=8)
        merged_visible_objects = _dedup([_clean_text(x) for tc in group for x in _as_list(tc.get("visible_objects")) if _clean_text(x)], max_n=8)
        merged_condition_type = _dedup([_clean_text(x) for tc in group for x in _as_list(tc.get("condition_type")) if _clean_text(x)], max_n=8)
        merged_functional_hypotheses = _dedup([
            _clean_text(x)
            for tc in group
            for x in _as_list(tc.get("functional_insufficiency_hypothesis"))
            if _clean_text(x)
        ], max_n=8)
        merged_affected_functions = _dedup([
            _clean_text(x)
            for tc in group
            for x in _as_list(tc.get("affected_functions"))
            if _clean_text(x)
        ], max_n=8)
        rep_question = _clean_text(rep.get("affected_operational_question"))
        rep_impact = _clean_text(rep.get("functional_perception_impact") or rep.get("functional_impact") or rep.get("description"))
        merged_questions = _dedup(
            [rep_question]
            + [_clean_text(tc.get("affected_operational_question")) for tc in group if _clean_text(tc.get("affected_operational_question"))]
            + [_clean_text(x) for tc in group for x in _as_list(tc.get("affected_operational_questions")) if _clean_text(x)]
            + merged_affected_functions
            + [_clean_text(x) for tc in group for x in _as_list(tc.get("secondary_questions")) if _clean_text(x)],
            max_n=8,
        )
        merged_impacts = _dedup([
            rep_impact
        ] + [
            _clean_text(tc.get("functional_perception_impact") or tc.get("functional_impact") or tc.get("description"))
            for tc in group
            if _clean_text(tc.get("functional_perception_impact") or tc.get("functional_impact") or tc.get("description"))
        ] + [
            _clean_text(x)
            for tc in group
            for x in _as_list(tc.get("secondary_impacts"))
            if _clean_text(x)
        ], max_n=8)
        rep_id = _clean_text(rep.get("tc_id")) or (source_ids[0] if source_ids else "")
        if not rep_id:
            rep_id = f"TC_{len(merged) + 1:02d}"
        canonical = dict(rep)
        canonical["tc_id"] = rep_id
        canonical["source_tc_id"] = rep_id
        canonical["merged_tc_ids"] = source_ids
        canonical["merged_tc_count"] = max(len(source_ids), len(group))
        canonical["cited_w1_evidence"] = merged_evidence
        canonical["cited_evidence_ids"] = merged_evidence
        canonical["primary_w1_ids"] = merged_primary or merged_evidence[:1]
        canonical["supporting_w1_ids"] = merged_supporting
        canonical["region_scope"] = merged_regions or [_clean_text(rep.get("scope")) or "global_scene"]
        canonical["involved_entities"] = merged_entities or _as_list(rep.get("involved_entities"))
        canonical["mechanisms"] = merged_mechanisms or _as_list(rep.get("mechanisms"))
        canonical["visible_objects"] = merged_visible_objects or _as_list(rep.get("visible_objects"))
        canonical["condition_type"] = merged_condition_type or _as_list(rep.get("condition_type")) or canonical["mechanisms"]
        canonical["functional_insufficiency_hypothesis"] = merged_functional_hypotheses or _as_list(rep.get("functional_insufficiency_hypothesis"))
        rep_chain = _as_dict(rep.get("sotif_chain"))
        chain_functions = _primary_function_names(rep_chain)
        canonical["sotif_chain"] = rep_chain
        canonical["affected_functions"] = _dedup(chain_functions or (merged_affected_functions + merged_questions), max_n=8)
        canonical["secondary_possible_functions"] = _as_list(rep.get("secondary_possible_functions"))
        canonical["candidate_context_functions"] = _dedup(
            [
                _clean_text(x)
                for tc in group
                for x in _as_list(tc.get("candidate_context_functions"))
                if _clean_text(x)
            ],
            max_n=8,
        )
        canonical["planning_relevance_hint"] = _dedup([_clean_text(x) for tc in group for x in _as_list(tc.get("planning_relevance_hint")) if _clean_text(x)], max_n=8)
        canonical["why_this_is_tc"] = _clean_text(rep.get("why_this_is_tc"))
        canonical["w1_support_status"] = _clean_text(rep.get("w1_support_status"))
        canonical["direct_support_w1"] = _dedup([_clean_text(x) for tc in group for x in _as_list(tc.get("direct_support_w1")) if _clean_text(x)], max_n=8)
        canonical["context_support_w1"] = _dedup([_clean_text(x) for tc in group for x in _as_list(tc.get("context_support_w1")) if _clean_text(x)], max_n=8)
        canonical["visible_condition"] = _clean_text(rep.get("visible_condition") or rep.get("description") or rep.get("tc_statement"))
        canonical["affected_operational_question"] = merged_questions[0] if merged_questions else rep_question
        canonical["affected_operational_questions"] = merged_questions
        canonical["secondary_questions"] = merged_questions[1:] if len(merged_questions) > 1 else []
        canonical["functional_perception_impact"] = merged_impacts[0] if merged_impacts else rep_impact
        canonical["secondary_impacts"] = merged_impacts[1:] if len(merged_impacts) > 1 else []
        canonical["description"] = _clean_text(canonical.get("description") or canonical.get("tc_statement") or rep.get("description"))
        canonical["tc_statement"] = _clean_text(canonical.get("tc_statement") or canonical.get("description"))
        canonical["group_id"] = _clean_text(rep.get("group_id") or rep.get("visual_trigger_group_id"))
        canonical["visual_trigger_group_id"] = canonical["group_id"]
        canonical["visual_trigger_condition"] = _clean_text(rep.get("visual_trigger_condition") or canonical.get("tc_statement"))
        canonical["region_span"] = _dedup([_clean_text(x) for tc in group for x in _as_list(tc.get("region_span")) if _clean_text(x)], max_n=8) or canonical["region_scope"]
        merged.append(canonical)
        for sid in source_ids:
            if sid:
                source_to_canonical[sid] = rep_id

    return merged, source_to_canonical


def _merge_student_structured_for_exports(student_structured: Dict[str, Any]) -> Dict[str, Any]:
    merged_active_tcs, source_to_canonical = _merge_student_active_tcs(_as_list(student_structured.get("active_tcs")))
    merged_links: List[Dict[str, Any]] = []
    seen_link_signatures = set()
    for raw in _as_list(student_structured.get("tc_pl_links")):
        d = dict(_as_dict(raw))
        src_tc_id = _clean_text(d.get("tc_id"))
        if src_tc_id in source_to_canonical:
            d["source_tc_id"] = src_tc_id
            d["tc_id"] = source_to_canonical[src_tc_id]
        sig = (
            _clean_text(d.get("pl_key")),
            _clean_text(d.get("tc_id")),
            _clean_text(d.get("relevance_label")),
            _clean_text(d.get("role")),
        )
        if sig in seen_link_signatures:
            continue
        seen_link_signatures.add(sig)
        merged_links.append(d)
    merged = dict(student_structured)
    merged["active_tcs"] = merged_active_tcs
    merged["tc_pl_links"] = merged_links
    return merged


def _compact_sotif_chain_text(tc: Dict[str, Any]) -> str:
    chain = _as_dict(tc.get("sotif_chain"))
    visible_node = _clean_text(chain.get("visible_condition_node"))
    hypothesis = _clean_text(chain.get("direct_insufficiency_hypothesis") or chain.get("functional_insufficiency_hypothesis"))
    affected = _primary_function_names(chain, fallback=_as_list(tc.get("affected_functions")))
    if visible_node and affected:
        return f"{visible_node} -> {', '.join(_clean_text(x) for x in affected if _clean_text(x))} insufficiency"
    if hypothesis and affected:
        return f"{hypothesis} -> {', '.join(_clean_text(x) for x in affected if _clean_text(x))}"
    if affected:
        return f"visible condition -> {', '.join(_clean_text(x) for x in affected if _clean_text(x))} insufficiency"
    return _clean_text(tc.get("why_this_is_tc") or tc.get("perception_failure_hypothesis"))


def _compact_phrase_join(values: Sequence[Any], max_n: int = 4) -> str:
    return "; ".join(_dedup([_term_phrase(x, max_words=5, max_chars=64) for x in values], max_n=max_n))


def _lite_v6_tc_funcs(tc: Dict[str, Any]) -> List[str]:
    return _primary_function_names(_as_dict(tc.get("sotif_chain")), fallback=_as_list(tc.get("affected_functions")))


def _lite_v6_link_pls_for_tc(links: Sequence[Dict[str, Any]], tc_id: str, relevance: str = "") -> List[str]:
    out: List[str] = []
    for raw in links:
        link = _as_dict(raw)
        if _clean_text(link.get("tc_id")) != tc_id:
            continue
        if relevance and _clean_text(link.get("relevance_label")) != relevance:
            continue
        pl = _clean_text(link.get("pl_key"))
        if pl:
            out.append(pl)
    return _dedup(out, max_n=8)


def _lite_v6_rank_order(
    active_tcs: Sequence[Dict[str, Any]],
    student_tc_rank: Optional[Dict[str, Any]] = None,
) -> Tuple[List[Dict[str, Any]], str, Dict[str, Dict[str, Any]]]:
    tcs = [_as_dict(x) for x in active_tcs]
    by_id = {_clean_text(tc.get("tc_id")): tc for tc in tcs if _clean_text(tc.get("tc_id"))}
    rank_records = [
        _as_dict(x)
        for x in _as_list(_as_dict(student_tc_rank).get("ranked_tcs"))
        if _clean_text(_as_dict(x).get("tc_id")) in by_id
    ]
    rank_by_id = {_clean_text(x.get("tc_id")): x for x in rank_records}
    if rank_records:
        ordered = [
            by_id[_clean_text(x.get("tc_id"))]
            for x in sorted(
                rank_records,
                key=lambda x: (
                    int(x.get("student_priority_rank", 999) or 999),
                    _clean_text(x.get("tc_id")),
                ),
            )
        ]
        source = _clean_text(_as_dict(_as_dict(student_tc_rank).get("ranking_meta")).get("source")) or "llm_student_tc_priority_rank"
        return ordered, source, rank_by_id
    return [], "student_tc_rank_unavailable_no_python_fallback", {}


def _lite_v6_select_tcs(
    active_tcs: Sequence[Dict[str, Any]],
    links: Sequence[Dict[str, Any]],
    student_tc_rank: Optional[Dict[str, Any]] = None,
    tc_budget: int = 3,
    tc_budget_with_unique_pl: int = 4,
    keep_salient_overlap: bool = True,
) -> Dict[str, Any]:
    ordered, ranking_source, rank_by_id = _lite_v6_rank_order(active_tcs, student_tc_rank)
    if _clean_text(ranking_source) == "student_tc_rank_unavailable_no_python_fallback":
        active_ids = {_clean_text(_as_dict(tc).get("tc_id")) for tc in active_tcs if _clean_text(_as_dict(tc).get("tc_id"))}
        return {
            "kept_tcs": [],
            "kept_tc_ids": [],
            "dropped_tcs": [
                {"tc_id": tc_id, "priority_reason": ""}
                for tc_id in sorted(active_ids)
            ],
            "dropped_unique_pl": [],
            "ranking_source": ranking_source,
            "tc_budget_exception_reason": "",
            "rank_by_id": rank_by_id,
            "blocked_reason": "student_tc_rank_unavailable_no_python_fallback",
            "not_for_training": bool(active_ids),
        }
    linked_tc_ids = {
        _clean_text(_as_dict(link).get("tc_id"))
        for link in links
        if _clean_text(_as_dict(link).get("tc_id")) and _clean_text(_as_dict(link).get("pl_key"))
    }
    ordered = [tc for tc in ordered if _clean_text(tc.get("tc_id")) in linked_tc_ids]
    default_budget = max(1, int(tc_budget or 3))
    exception_budget = max(default_budget, int(tc_budget_with_unique_pl or 4))
    all_pls = {
        _clean_text(link.get("pl_key"))
        for link in [_as_dict(x) for x in links]
        if _clean_text(link.get("pl_key")) and _clean_text(link.get("tc_id")) in {
            _clean_text(tc.get("tc_id")) for tc in ordered if _clean_text(tc.get("tc_id"))
        }
    }
    kept: List[Dict[str, Any]] = []
    covered_any: set = set()
    for tc in ordered:
        tc_id = _clean_text(tc.get("tc_id"))
        tc_pls = set(_lite_v6_link_pls_for_tc(links, tc_id))
        adds_coverage = bool(tc_pls - covered_any)
        rank_rec = _as_dict(rank_by_id.get(tc_id))
        explicit_student_keep = keep_salient_overlap and rank_rec.get("student_keep") is True
        if not kept or adds_coverage or explicit_student_keep:
            kept.append(tc)
            covered_any.update(tc_pls)
        if len(kept) >= default_budget:
            break
        if not keep_salient_overlap and all_pls and all_pls.issubset(covered_any):
            break
    strong_covered = {
        pl
        for tc in kept
        for pl in _lite_v6_link_pls_for_tc(links, _clean_text(tc.get("tc_id")), relevance="strong")
    }
    exception_reason = ""
    if len(kept) < exception_budget:
        kept_now = {_clean_text(tc.get("tc_id")) for tc in kept if _clean_text(tc.get("tc_id"))}
        for tc in ordered:
            tc_id = _clean_text(tc.get("tc_id"))
            if not tc_id or tc_id in kept_now:
                continue
            strong_pls = set(_lite_v6_link_pls_for_tc(links, tc_id, relevance="strong"))
            unique = sorted(strong_pls - strong_covered)
            if unique:
                kept.append(tc)
                kept_now.add(tc_id)
                strong_covered.update(unique)
                exception_reason = f"{tc_id} covers unique strong PL(s): {', '.join(unique)}"
                break
    kept_now = {_clean_text(tc.get("tc_id")) for tc in kept if _clean_text(tc.get("tc_id"))}
    covered_any = {
        pl
        for tc in kept
        for pl in _lite_v6_link_pls_for_tc(links, _clean_text(tc.get("tc_id")))
    }
    if len(kept) < exception_budget:
        missing_any = sorted(all_pls - covered_any)
        for tc in ordered:
            tc_id = _clean_text(tc.get("tc_id"))
            if not tc_id or tc_id in kept_now:
                continue
            tc_pls = set(_lite_v6_link_pls_for_tc(links, tc_id))
            unique = sorted(tc_pls.intersection(missing_any))
            if unique:
                kept.append(tc)
                kept_now.add(tc_id)
                covered_any.update(unique)
                if exception_reason:
                    exception_reason += f"; {tc_id} covers remaining active PL(s): {', '.join(unique)}"
                else:
                    exception_reason = f"{tc_id} covers remaining active PL(s): {', '.join(unique)}"
                break
    kept_ids = {_clean_text(tc.get("tc_id")) for tc in kept if _clean_text(tc.get("tc_id"))}
    active_ids = {_clean_text(_as_dict(tc).get("tc_id")) for tc in active_tcs if _clean_text(_as_dict(tc).get("tc_id"))}
    active_pls = {
        _clean_text(link.get("pl_key"))
        for link in [_as_dict(x) for x in links]
        if _clean_text(link.get("pl_key")) and _clean_text(link.get("tc_id")) in active_ids
    }
    kept_pls = {
        _clean_text(link.get("pl_key"))
        for link in [_as_dict(x) for x in links]
        if _clean_text(link.get("pl_key")) and _clean_text(link.get("tc_id")) in kept_ids
    }
    dropped_tcs = [
        {
            "tc_id": tc_id,
            "priority_reason": _clean_text(_as_dict(rank_by_id.get(tc_id)).get("priority_reason")),
        }
        for tc_id in sorted(active_ids - kept_ids)
    ]
    dropped_unique_pl = sorted(active_pls - kept_pls)
    return {
        "kept_tcs": kept,
        "kept_tc_ids": sorted(kept_ids),
        "dropped_tcs": dropped_tcs,
        "dropped_unique_pl": dropped_unique_pl,
        "ranking_source": ranking_source,
        "tc_budget_exception_reason": exception_reason,
        "rank_by_id": rank_by_id,
        "blocked_reason": "student_lite_dropped_active_pl_no_python_coverage_fallback" if dropped_unique_pl else "",
        "not_for_training": bool(dropped_unique_pl),
        "keep_salient_overlap": bool(keep_salient_overlap),
    }


def build_student_visual_tc_pl_lite_target_v6(
    student_structured: Dict[str, Any],
    evidence_ledger: Dict[str, Any],
    student_tc_rank: Optional[Dict[str, Any]] = None,
    sample_id: str = "",
    evidence_budget: int = 3,
    tc_budget: int = 3,
    tc_budget_with_unique_pl: int = 4,
    pl_budget: int = 6,
    keep_salient_overlap: bool = True,
) -> Dict[str, Any]:
    active_tcs = [_as_dict(x) for x in _as_list(student_structured.get("active_tcs"))]
    active_pl_set = {
        _clean_text(x)
        for x in _as_list(student_structured.get("active_pls"))
        if _clean_text(x)
    }
    links = [
        _as_dict(x)
        for x in _as_list(student_structured.get("tc_pl_links"))
        if _clean_text(_as_dict(x).get("relevance_label")) == "strong"
        and _clean_text(_as_dict(x).get("pl_key")) in active_pl_set
    ]
    selection = _lite_v6_select_tcs(
        active_tcs,
        links,
        student_tc_rank,
        tc_budget,
        tc_budget_with_unique_pl,
        keep_salient_overlap=keep_salient_overlap,
    )
    if bool(selection.get("not_for_training")):
        return {"v": "stc6", "decision": "abstain", "ve": [], "tc": [], "pl": []}
    if _as_list(selection.get("dropped_unique_pl")):
        return {"v": "stc6", "decision": "abstain", "ve": [], "tc": [], "pl": []}
    kept_tcs = [_as_dict(x) for x in _as_list(selection.get("kept_tcs"))]
    w1_lookup = {
        _clean_text(w.get("evidence_id")): _as_dict(w)
        for w in _reviewed_w1_items(evidence_ledger)
        if _clean_text(_as_dict(w).get("evidence_id"))
    }
    allow_ev_budget = max(int(evidence_budget or 3), len(kept_tcs) if selection.get("tc_budget_exception_reason") else int(evidence_budget or 3))
    visual_evidence: List[Dict[str, Any]] = []
    tc_source_to_alias: Dict[str, str] = {}
    tc_alias_to_funcs: Dict[str, List[str]] = {}
    evidence_source_to_alias: Dict[str, str] = {}
    compact_tcs: List[Dict[str, Any]] = []
    for tc in kept_tcs:
        source_tc_id = _clean_text(tc.get("tc_id"))
        if not source_tc_id:
            continue
        source_evidence_ids = (
            _as_list(tc.get("primary_w1_ids"))
            or _as_list(tc.get("direct_support_w1"))
            or _as_list(tc.get("cited_w1_evidence"))
        )
        source_evidence_ids = [_clean_text(x) for x in source_evidence_ids if _clean_text(x)]
        source_w1 = [w1_lookup.get(eid, {}) for eid in source_evidence_ids if eid in w1_lookup]
        ev_source_key = source_evidence_ids[0] if source_evidence_ids else source_tc_id
        if ev_source_key in evidence_source_to_alias:
            ev_alias = evidence_source_to_alias[ev_source_key]
        else:
            if len(visual_evidence) >= allow_ev_budget:
                continue
            ev_alias = _compact_w1_alias(len(visual_evidence) + 1)
            evidence_source_to_alias[ev_source_key] = ev_alias
            visual_evidence.append({
                "id": ev_alias,
                "area": _compact_phrase_join(
                    [_clean_text(w.get("region")) for w in source_w1 if _clean_text(w.get("region"))]
                    or _as_list(tc.get("region_span"))
                    or [_clean_text(tc.get("scope"))],
                    max_n=2,
                ),
                "obj": _compact_phrase_join(
                    [
                        _clean_text(x)
                        for w in source_w1
                        for x in (_as_list(w.get("anchor_terms")) or _as_list(w.get("entity_terms")))
                        if _clean_text(x)
                    ]
                    or [_clean_text(x) for x in _as_list(tc.get("visible_objects")) if _clean_text(x)]
                    or [_clean_text(tc.get("open_world_entity_label") or tc.get("affected_entity_class"))],
                    max_n=4,
                ),
                "cue": _compact_phrase_join(
                    [
                        _clean_text(x)
                        for w in source_w1
                        for x in (_as_list(w.get("cue_terms")) or _as_list(w.get("degradation_mechanisms")))
                        if _clean_text(x)
                    ]
                    or [_clean_text(x) for x in _as_list(tc.get("mechanisms")) if _clean_text(x)],
                    max_n=3,
                ),
            })
        tc_alias = _compact_tc_alias(len(compact_tcs) + 1)
        funcs = _lite_v6_tc_funcs(tc)
        tc_source_to_alias[source_tc_id] = tc_alias
        tc_alias_to_funcs[tc_alias] = funcs
        compact_tcs.append({
            "id": tc_alias,
            "ve": [ev_alias],
            "text": _compact_tc_text(tc),
            "func": funcs,
        })

    valid_tc_aliases = {_clean_text(tc.get("id")) for tc in compact_tcs}
    compact_pl: List[Dict[str, Any]] = []
    for pl in _dedup([_clean_text(x) for x in _as_list(student_structured.get("active_pls")) if _clean_text(x)], max_n=pl_budget):
        aliases = _dedup([
            tc_source_to_alias[_clean_text(link.get("tc_id"))]
            for link in links
            if _clean_text(link.get("pl_key")) == pl
            and _clean_text(link.get("tc_id")) in tc_source_to_alias
            and tc_source_to_alias[_clean_text(link.get("tc_id"))] in valid_tc_aliases
        ])
        if aliases:
            compact_pl.append({"key": pl, "tc": aliases})
        if len(compact_pl) >= int(pl_budget or 6):
            break

    produced_pls = {_clean_text(pl.get("key")) for pl in compact_pl if _clean_text(_as_dict(pl).get("key"))}
    missing_active_pl = sorted(active_pl_set - produced_pls)
    decision = (
        "activate"
        if compact_tcs and compact_pl and not bool(student_structured.get("abstain")) and not missing_active_pl
        else "abstain"
    )
    if decision == "abstain":
        return {"v": "stc6", "decision": "abstain", "ve": [], "tc": [], "pl": []}
    return {
        "v": "stc6",
        "decision": "activate",
        "ve": visual_evidence,
        "tc": compact_tcs,
        "pl": compact_pl,
    }


def validate_student_visual_tc_pl_lite_target_v6(
    target: Dict[str, Any],
    manifest: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    issues: List[str] = []
    if set(target.keys()) != {"v", "decision", "ve", "tc", "pl"}:
        issues.append("invalid_top_level_keys")
    if _clean_text(target.get("v")) != "stc6":
        issues.append("invalid_schema_version")
    decision = _clean_text(target.get("decision"))
    if decision not in {"activate", "abstain"}:
        issues.append("invalid_decision")
    ve = [_as_dict(x) for x in _as_list(target.get("ve"))]
    tcs = [_as_dict(x) for x in _as_list(target.get("tc"))]
    pls = [_as_dict(x) for x in _as_list(target.get("pl"))]
    manifest_d = _as_dict(manifest)
    allow_four = bool(_clean_text(manifest_d.get("tc_budget_exception_reason")))
    if len(ve) > (4 if allow_four else 3):
        issues.append("too_many_ve")
    if len(tcs) > (4 if allow_four else 3):
        issues.append("too_many_tc")
    if len(pls) > 6:
        issues.append("too_many_pl")
    ve_ids = {_clean_text(x.get("id")) for x in ve if _clean_text(x.get("id"))}
    tc_ids = {_clean_text(x.get("id")) for x in tcs if _clean_text(x.get("id"))}
    for ev in ve:
        if set(ev.keys()) != {"id", "area", "obj", "cue"}:
            issues.append("invalid_ve_keys")
        if not _clean_text(ev.get("id")) or not _clean_text(ev.get("obj")):
            issues.append("invalid_ve_content")
    for tc in tcs:
        if set(tc.keys()) != {"id", "ve", "text", "func"}:
            issues.append("invalid_tc_keys")
        if not _clean_text(tc.get("id")):
            issues.append("tc_without_id")
        if not _as_list(tc.get("ve")):
            issues.append("tc_without_ve")
        for ev_id in _as_list(tc.get("ve")):
            if _clean_text(ev_id) not in ve_ids:
                issues.append("tc_references_missing_ve")
        text = _clean_text(tc.get("text"))
        if not text:
            issues.append("tc_without_text")
        if "..." in text or "\u2026" in text:
            issues.append("tc_text_contains_ellipsis")
        if not _as_list(tc.get("func")):
            issues.append("tc_without_func")
        for fn in _as_list(tc.get("func")):
            if _clean_text(fn) not in OPERATIONAL_QUESTIONS:
                issues.append("invalid_func")
    for pl in pls:
        if set(pl.keys()) != {"key", "tc"}:
            issues.append("invalid_pl_keys")
        key = _clean_text(pl.get("key"))
        if key not in STUDENT_VISUAL_PL_KEYS:
            issues.append("invalid_pl_key")
        refs = [_clean_text(x) for x in _as_list(pl.get("tc")) if _clean_text(x)]
        if not refs:
            issues.append("pl_without_tc")
        for tid in refs:
            if tid not in tc_ids:
                issues.append("pl_references_missing_tc")
    if decision == "activate" and (not tcs or not pls):
        issues.append("activate_without_tc_or_pl")
    if decision == "abstain" and (tcs or pls or ve):
        issues.append("abstain_with_trace_units")
    return {
        "valid": not issues,
        "issues": _dedup(issues),
        "num_ve": len(ve),
        "num_tc": len(tcs),
        "num_pl": len(pls),
    }


def build_student_answer_only_target_v13(student_structured: Dict[str, Any]) -> Dict[str, Any]:
    decision = "abstain" if student_structured.get("abstain") else "activate"
    if decision == "abstain":
        return {"v": "ans1", "decision": "abstain", "pl": []}
    pls = _dedup([
        _clean_text(x)
        for x in _as_list(student_structured.get("active_pls"))
        if _clean_text(x)
    ], max_n=6)
    return {"v": "ans1", "decision": "activate", "pl": pls}


def validate_student_answer_only_target_v13(target: Dict[str, Any]) -> Dict[str, Any]:
    issues: List[str] = []
    if set(target.keys()) != {"v", "decision", "pl"}:
        issues.append("invalid_top_level_keys")
    if _clean_text(target.get("v")) != "ans1":
        issues.append("invalid_version")
    decision = _clean_text(target.get("decision"))
    if decision not in {"activate", "abstain"}:
        issues.append("invalid_decision")
    if not isinstance(target.get("pl"), list):
        issues.append("pl_not_list")
    pls = [_clean_text(x) for x in _as_list(target.get("pl")) if _clean_text(x)]
    for pl_key in pls:
        if pl_key not in STUDENT_VISUAL_PL_KEYS:
            issues.append("unknown_pl_key")
    if decision == "activate" and not pls:
        issues.append("activate_without_pl")
    if decision == "abstain" and pls:
        issues.append("abstain_with_pl")
    return {"valid": not issues, "issues": _dedup(issues, max_n=20), "num_pl": len(pls)}


def estimate_student_target_size(target: Dict[str, Any]) -> Dict[str, Any]:
    compact = json.dumps(target, ensure_ascii=False, separators=(",", ":"))
    pretty = json.dumps(target, ensure_ascii=False, indent=2)
    return {
        "compact_chars": len(compact),
        "pretty_chars": len(pretty),
    }


def build_student_visual_tc_pl_lite_sft_record_v6(
    target: Dict[str, Any],
    sample_id: str = "",
    image_url: str = "",
    image_file: str = "",
    source_run_dir: str = "",
    label_source: str = "assistant_expert_gold",
) -> Dict[str, Any]:
    image_ref = image_file or image_url or ""
    system = (
        "You are a compact SOTIF visual trace model. "
        "TC means SOTIF Trigger Condition: a visible scenario condition that may trigger perception or planning insufficiency. "
        "PL means Perception Limitation. ve means visual evidence. func means directly affected perception/planning function. "
        "Keep only compact region, object/category, visible trigger cue, direct functions, and PL links. "
        "Output JSON only."
    )
    prompt = (
        "From the driving image, output one compact JSON with keys v,decision,ve,tc,pl. "
        "ve is phrase-level visual evidence with area,obj,cue. "
        "tc.text is a visible triggering condition only; tc.func lists directly affected functions. "
        "pl links PL keys to TC ids. Cover every active PL given by the teacher trace; if the teacher trace "
        "cannot be covered, the sample is blocked outside this prompt and must not be completed from memory. "
        "Omit irrelevant exact identifiers, random OCR, license plate strings, license plate areas, "
        "phone numbers, QR contents, brand/model names, advertisement text or graphics, decorative text, long background "
        "labels, and non-driving details. If a non-driving mark physically changes visibility, describe only the "
        "driving-relevant physical condition such as obscured taillights, hidden curb, blocked outline, or degraded marking. "
        "Preserve compact traffic-control rule semantics when they are the "
        "driving-relevant content of a sign, signal, lane marking, or road-rule plate, such as speed-limit-30, "
        "no-right-turn, bus restriction, lane-use, green arrow, or crosswalk semantics. Do not output actions, crash "
        "predictions, risk scores, or extra keys."
    )
    return {
        "schema_version": "student_visual_tc_pl_lite_sft_v6",
        "sample_id": sample_id,
        "messages": [
            {"role": "system", "content": system},
            {"role": "user", "content": [{"type": "image", "image": image_ref}, {"type": "text", "text": prompt}]},
            {"role": "assistant", "content": json.dumps(target, ensure_ascii=False, separators=(",", ":"))},
        ],
        "metadata": {
            "source_run_dir": source_run_dir,
            "teacher_trace_schema": "v13",
            "label_source": label_source,
            "verification_status": "assistant_expert_gold_prefilled",
            "task": "image_to_lite_visual_evidence_tc_pl_trace",
            "schema_target": "student_visual_tc_pl_lite_v6",
            "budgets": {"ve": 3, "tc": 3, "tc_unique_pl_exception": 4, "pl": 6},
            "student_compaction_policy": {
                "omit_irrelevant_identifiers": True,
                "preserve_tc_core": True,
                "no_new_tc_or_pl": True,
                "tc_text_visible_condition_only": True,
            },
        },
    }


def build_student_visual_tc_pl_lite_manifest_v6(
    target_v6: Dict[str, Any],
    student_structured: Dict[str, Any],
    student_tc_rank: Dict[str, Any],
    quality_v6: Dict[str, Any],
) -> Dict[str, Any]:
    links = [_as_dict(x) for x in _as_list(student_structured.get("tc_pl_links"))]
    selection = _lite_v6_select_tcs(
        _as_list(student_structured.get("active_tcs")),
        links,
        student_tc_rank,
    )
    reference_target = {
        "schema_version": "student_structured_reference_for_v6",
        "active_tcs": _as_list(student_structured.get("active_tcs")),
        "active_pls": _as_list(student_structured.get("active_pls")),
        "tc_pl_links": _as_list(student_structured.get("tc_pl_links")),
    }
    reference_size = estimate_student_target_size(reference_target)
    v6_size = estimate_student_target_size(target_v6)
    ratio = round(v6_size["compact_chars"] / reference_size["compact_chars"], 4) if reference_size["compact_chars"] else 0.0
    kept_pl = [_clean_text(pl.get("key")) for pl in _as_list(target_v6.get("pl")) if _clean_text(_as_dict(pl).get("key"))]
    abstain_reason = _clean_text(student_structured.get("abstain_reason"))
    incomplete_teacher_trace = (
        bool(student_structured.get("abstain"))
        and abstain_reason not in {"", "clean_scene"}
    )
    blocked_reason = (
        _clean_text(student_structured.get("blocked_reason"))
        or ("incomplete_teacher_trace_for_student_training" if incomplete_teacher_trace else "")
        or _clean_text(selection.get("blocked_reason"))
    )
    not_for_training = (
        bool(selection.get("not_for_training"))
        or bool(student_structured.get("not_for_training"))
        or incomplete_teacher_trace
        or bool(_as_list(selection.get("dropped_unique_pl")))
    )
    manifest = {
        "schema_version": "student_visual_tc_pl_lite_manifest_v6",
        "ranking_source": _clean_text(selection.get("ranking_source")),
        "student_target_status": (
            "blocked_semantic_generation"
            if bool(student_structured.get("not_for_training"))
            else "blocked_incomplete_teacher_trace"
            if incomplete_teacher_trace
            else "blocked_no_llm_rank"
            if bool(selection.get("not_for_training"))
            else ("eligible_for_training" if bool(quality_v6.get("valid")) else "invalid_target")
        ),
        "not_for_training": not_for_training,
        "blocked_reason": blocked_reason,
        "ranking_required": True,
        "budgets": {"ve": 3, "tc": 3, "tc_unique_pl_exception": 4, "pl": 6},
        "quality": quality_v6,
        "dropped_tcs": _as_list(selection.get("dropped_tcs")),
        "dropped_unique_pl": _as_list(selection.get("dropped_unique_pl")),
        "kept_active_pl": kept_pl,
        "tc_budget_exception_reason": _clean_text(selection.get("tc_budget_exception_reason")),
        "compression": {
            "reference_schema": _clean_text(reference_target.get("schema_version")) or "student_structured_reference_for_v6",
            "reference_chars": reference_size["compact_chars"],
            "v6_chars": v6_size["compact_chars"],
            "ratio": ratio,
        },
    }
    manifest["quality"] = validate_student_visual_tc_pl_lite_target_v6(target_v6, manifest)
    return manifest


def build_student_training_manifest_v13(
    student_structured: Dict[str, Any],
    reasoning_records: Sequence[Dict[str, Any]],
    boundary_records: Sequence[Dict[str, Any]],
    boundary_compact_records: Sequence[Dict[str, Any]] = (),
    tc_composition_compact_records: Sequence[Dict[str, Any]] = (),
) -> Dict[str, Any]:
    return {
        "schema_version": "student_train_manifest_v13",
        "num_samples": 1,
        "num_structured_records": 1,
        "num_reasoning_records": len(reasoning_records),
        "num_boundary_records": len(boundary_records),
        "num_active_pl_units": len(_as_list(student_structured.get("active_pls"))),
        "num_abstention_units": 1 if student_structured.get("abstain") else 0,
        "num_boundary_units": len(boundary_records),
        "num_decision_compact_records": 1,
        "num_boundary_compact_records": len(boundary_compact_records),
        "num_tc_composition_compact_records": len(tc_composition_compact_records),
        "sampling_note": "Downsample rejected links for 2B training if boundary units dominate positives.",
        "recommended_use": "2B SFT/evaluation auxiliary validation",
    }


def build_student_sampling_manifest_v13(
    student_structured: Dict[str, Any],
    boundary_records: Sequence[Dict[str, Any]],
) -> Dict[str, Any]:
    active_count = len(_as_list(student_structured.get("active_pls")))
    boundary_count = len(boundary_records)
    return {
        "schema_version": "student_train_sampling_manifest_v13",
        "positive_active_pl_units": active_count,
        "abstention_units": 1 if student_structured.get("abstain") else 0,
        "boundary_units": boundary_count,
        "recommended_positive_weight": 1.0,
        "recommended_abstention_weight": 1.0,
        "recommended_boundary_sampling": "cap_or_downsample_rejected_links" if boundary_count > max(active_count, 1) * 4 else "use_all",
        "student_scope": "2B model learns compact activate/abstain/boundary decisions; it does not reproduce W1 or full TC generation.",
    }


def build_assistant_expert_gold_fields(student_structured: Dict[str, Any]) -> Dict[str, Any]:
    active_tcs = _as_list(student_structured.get("active_tcs"))
    active_pls = _as_list(student_structured.get("active_pls"))
    audit_only = _as_list(student_structured.get("audit_only_tcs"))
    rejected_tcs = _as_list(student_structured.get("rejected_tcs"))
    rejected_links = _as_list(student_structured.get("rejected_tc_pl_links"))
    abstain = bool(student_structured.get("abstain"))
    abstain_reason = _clean_text(student_structured.get("abstain_reason"))
    if active_pls:
        final_pl_correctness = "partially_correct"
        tc_validity = "valid" if active_tcs else "unclear"
        tc_abstraction_quality = "acceptable"
        tc_pl_relevance = "strong"
        abstention_correctness = "not_applicable"
    elif abstain and abstain_reason == "clean_scene":
        final_pl_correctness = "not_applicable"
        tc_validity = "not_applicable"
        tc_abstraction_quality = "not_applicable"
        tc_pl_relevance = "not_applicable"
        abstention_correctness = "correct_abstain"
    elif abstain:
        final_pl_correctness = "unclear"
        tc_validity = "unsupported" if rejected_tcs else "not_applicable"
        tc_abstraction_quality = "acceptable" if audit_only else "not_applicable"
        tc_pl_relevance = "weak" if rejected_links else "not_applicable"
        abstention_correctness = "correct_abstain"
    else:
        final_pl_correctness = "unclear"
        tc_validity = "unclear"
        tc_abstraction_quality = "unclear"
        tc_pl_relevance = "unclear"
        abstention_correctness = "not_applicable"
    return {
        "label_source": "assistant_expert_gold",
        "expert_annotator_id": "assistant_expert_gold_0",
        "w1_groundedness": "partially_correct",
        "tc_validity": tc_validity,
        "tc_abstraction_quality": tc_abstraction_quality,
        "tc_pl_relevance": tc_pl_relevance,
        "final_pl_correctness": final_pl_correctness,
        "abstention_correctness": abstention_correctness,
        "notes": (
            f"Assistant prefill from structured trace; active_pls={active_pls}; "
            f"active_tcs={len(active_tcs)}; audit_only_tcs={len(audit_only)}; "
            f"rejected_tcs={len(rejected_tcs)}; rejected_links={len(rejected_links)}; "
            f"abstain={abstain}:{abstain_reason or 'none'}"
        ),
        "verification_status": "verified_by_assistant_expert",
        "human_verify_label": "verified_by_assistant_expert",
        "human_override_reason": "not_overridden",
        "human_reviewer_id": "assistant_expert_gold_0",
        "human_review_timestamp": datetime.now().isoformat(timespec="seconds"),
        "reviewer_notes": "Gold-like assistant expert label for workflow continuity; later reviewers may override visually with rationale.",
    }


def build_audit_record_v13(
    sample_id: str,
    image_url: str,
    image_file: str,
    evidence_ledger: Dict[str, Any],
    tc_generation: Dict[str, Any],
    verification_report: Dict[str, Any],
    reliability_gate: Dict[str, Any],
    tc_pl_mapping_policy: Dict[str, Any],
    mapping_result: Dict[str, Any],
    student_structured: Dict[str, Any],
    tc_candidate_lifecycle: Optional[Sequence[Dict[str, Any]]] = None,
    w1_regional_synthesis: Optional[Sequence[Dict[str, Any]]] = None,
    w1_interaction_graph: Optional[Sequence[Dict[str, Any]]] = None,
    w1_tc_consumption: Optional[Sequence[Dict[str, Any]]] = None,
    open_pl_candidate_audit: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    return {
        "schema_version": "audit_export_v13_evidence_v1",
        "sample_id": sample_id,
        "image_url": image_url or "",
        "image_path": image_file or "",
        "w1_visual_evidence_items": _visual_w1_items(evidence_ledger),
        "w1_tc_eligibility_review": _as_list(evidence_ledger.get("w1_tc_eligibility_review")),
        "reviewed_w1_trace_items": _reviewed_w1_items(evidence_ledger),
        "w1_admissibility_audit": _as_list(evidence_ledger.get("w1_admissibility_audit")),
        "w1_regional_synthesis": list(w1_regional_synthesis or []),
        "w1_interaction_graph": list(w1_interaction_graph or []),
        "w1_tc_consumption": list(w1_tc_consumption or []),
        "generated_tcs": _as_list(tc_generation.get("triggering_conditions")),
        "tc_verification": _as_list(verification_report.get("tc_verification")),
        "tc_reliability": _as_list(reliability_gate.get("tc_reliability")),
        "tc_pl_mapping_policy": _as_list(tc_pl_mapping_policy.get("mapping_policy_by_tc")),
        "tc_pl_links": _as_list(mapping_result.get("tc_pl_links")),
        "rejected_tcs": _as_list(reliability_gate.get("rejected_tcs")),
        "rejected_tc_pl_links": _as_list(mapping_result.get("rejected_tc_pl_links")),
        "tc_candidate_lifecycle": list(tc_candidate_lifecycle or []),
        "open_pl_candidate_audit": open_pl_candidate_audit or {},
        "student_structured": student_structured,
        "human_label_fields": build_assistant_expert_gold_fields(student_structured),
    }


# ============================================================
# 6. Main enhanced pipeline
# ============================================================

def run_sotif_v13_evidence_pipeline(
    w1_norm: Optional[Dict[str, Any]] = None,
    teacher_full: Optional[Dict[str, Any]] = None,
    image_url: str = "",
    image_file: str = "",
    output_dir: str = ".",
    model: str = "",
    api_key: str = "",
    seed: Optional[int] = None,
    num_samples: int = 2,
    tc_temperature: float = 0.3,
    mapping_temperature: float = 0.05,
    use_student_pl_keys: bool = True,
    write_outputs: bool = True,
    ablation_mode: str = "full",
) -> Dict[str, Any]:
    """Run the evidence-enhanced V13 SOTIF teacher pipeline."""
    w1_norm = _as_dict(w1_norm)
    teacher_full = _as_dict(teacher_full)
    sample_source = image_url or image_file or "sample"
    sample_id = re.sub(r"[^A-Za-z0-9]+", "_", os.path.basename(sample_source))[:80] or "sample"
    ablation = _ablation_config(ablation_mode)

    evidence_ledger = build_evidence_ledger_with_vlm(
        image_url=image_url,
        image_file=image_file,
        model=model,
        api_key=api_key,
        temperature=0.05,
        max_retries=2,
    )
    w1_admissibility_audit = _as_list(evidence_ledger.get("w1_admissibility_audit"))
    w1_regional_synthesis = build_w1_regional_synthesis(evidence_ledger)
    w1_interaction_graph = build_w1_interaction_graph(evidence_ledger)

    tc_generation = generate_tcs_with_existing_module(
        evidence_ledger=evidence_ledger,
        regional_synthesis=w1_regional_synthesis,
        interaction_graph=w1_interaction_graph,
        image_url=image_url,
        image_file=image_file,
        model=model,
        api_key=api_key,
        num_samples=num_samples,
        temperature=tc_temperature,
        seed=seed,
    )
    if _clean_text(ablation.get("ablation_mode")) == "no_iso_review":
        tc_generation, generated_tcs = _ablation_raw_tcs_without_iso_review(tc_generation)
    else:
        generated_tcs = _as_list(tc_generation.get("triggering_conditions"))
    visual_trigger_groups = _as_dict(tc_generation.get("visual_trigger_groups"))

    verification_report = verify_tcs_against_evidence(generated_tcs, evidence_ledger)
    reliability_gate = apply_support_conflict_ignorance_gate(generated_tcs, verification_report, evidence_ledger)
    retained_tcs = _as_list(reliability_gate.get("retained_tcs"))
    audit_only_tcs = _as_list(reliability_gate.get("audit_only_tcs"))
    rejected_tcs = _as_list(reliability_gate.get("rejected_tcs"))

    tc_pl_mapping_policy = {
        "schema_version": "tc_pl_mapping_policy_v1",
        "mapping_policy_by_tc": [],
        "summary": {
            "num_tcs": len(retained_tcs),
            "num_candidate_links": 0,
            "num_rejected_links": 0,
        },
        "note": "TC-PL mapping is performed by the LLM semantic mapping stage; Python only records policy boundaries and structural counts.",
    }
    mapping_result = map_tcs_to_pls_with_llm_only(
        retained_tcs=retained_tcs,
        evidence_ledger=evidence_ledger,
        image_url=image_url,
        image_file=image_file,
        model=model,
        api_key=api_key,
        temperature=mapping_temperature,
        use_student_pl_keys=use_student_pl_keys,
        require_precision_check=bool(ablation.get("use_pl_precision")),
        max_retries=2,
    )

    # Activate PL hypotheses only from LLM-accepted TC-PL semantic links.
    pl_hypotheses = generate_pl_hypotheses_from_links(
        _as_list(mapping_result.get("tc_pl_links")),
        retained_tcs,
    )
    tc_candidate_lifecycle = build_tc_candidate_lifecycle(
        generated_tcs=generated_tcs,
        verification_report=verification_report,
        reliability_gate=reliability_gate,
        tc_pl_mapping_policy=tc_pl_mapping_policy,
        mapping_result=mapping_result,
    )
    w1_tc_consumption = build_w1_tc_consumption(
        evidence_ledger=evidence_ledger,
        generated_tcs=generated_tcs,
        retained_tcs=retained_tcs,
        audit_only_tcs=audit_only_tcs,
        rejected_tcs=rejected_tcs,
    )
    w1_admissibility_review_report = build_w1_admissibility_review_report(evidence_ledger)
    open_pl_candidate_audit = build_open_pl_candidate_audit(
        retained_tcs=retained_tcs,
        audit_only_tcs=audit_only_tcs,
        mapping_result=mapping_result,
    )

    student_structured = export_student_structured_v13_enhanced(
        evidence_ledger=evidence_ledger,
        generated_tcs=generated_tcs,
        retained_tcs=retained_tcs,
        rejected_tcs=rejected_tcs,
        audit_only_tcs=audit_only_tcs,
        tc_pl_links=_as_list(mapping_result.get("tc_pl_links")),
        rejected_tc_pl_links=_as_list(mapping_result.get("rejected_tc_pl_links")),
        pl_hypotheses=pl_hypotheses,
        teacher_full=teacher_full,
        image_url=image_url,
        image_file=image_file,
        tc_generation_meta=_as_dict(tc_generation.get("generation_meta")),
    )
    student_structured_export = _merge_student_structured_for_exports(student_structured)
    student_reasoning = export_student_reasoning_light_v13_enhanced(
        student_structured_export,
        image_url=image_url,
        image_file=image_file,
        sample_id=sample_id,
    )
    student_boundary = export_student_boundary_v13_enhanced(
        student_structured_export,
        sample_id=sample_id,
        image_url=image_url,
        image_file=image_file,
    )
    student_decision_compact = export_student_decision_compact_v13(
        student_structured_export,
        sample_id=sample_id,
        image_url=image_url,
        image_file=image_file,
    )
    student_boundary_compact = export_student_boundary_compact_v13(student_boundary)
    student_tc_composition_compact = export_student_tc_composition_compact_v13(
        student_structured_export,
        sample_id=sample_id,
        image_url=image_url,
        image_file=image_file,
    )
    try:
        from sotif_teacher_V13_challenge_module import rank_student_tcs_with_llm_v13  # type: ignore
        student_tc_priority_rank = _call_with_supported_kwargs(
            rank_student_tcs_with_llm_v13,
            student_structured=student_structured,
            evidence_ledger=evidence_ledger,
            image_url=image_url,
            image_file=image_file,
            model=model,
            api_key=api_key,
            temperature=0.05,
        )
    except Exception as exc:
        student_tc_priority_rank = {
            "schema_version": "student_tc_priority_rank_v13",
            "ranked_tcs": [],
            "ranking_notes": "",
            "ranking_meta": {
                "source": "llm_rank_failed_no_semantic_fallback",
                "llm_error": repr(exc),
            },
        }
    student_visual_tc_pl_lite_target = build_student_visual_tc_pl_lite_target_v6(
        student_structured=student_structured,
        evidence_ledger=evidence_ledger,
        student_tc_rank=student_tc_priority_rank,
        sample_id=sample_id,
        keep_salient_overlap=bool(ablation.get("student_salient_overlap")),
    )
    student_visual_tc_pl_lite_quality = validate_student_visual_tc_pl_lite_target_v6(student_visual_tc_pl_lite_target)
    student_visual_tc_pl_lite_manifest = build_student_visual_tc_pl_lite_manifest_v6(
        target_v6=student_visual_tc_pl_lite_target,
        student_structured=student_structured,
        student_tc_rank=student_tc_priority_rank,
        quality_v6=student_visual_tc_pl_lite_quality,
    )
    student_visual_tc_pl_lite_quality = _as_dict(student_visual_tc_pl_lite_manifest.get("quality")) or student_visual_tc_pl_lite_quality
    student_visual_tc_pl_lite_sft = build_student_visual_tc_pl_lite_sft_record_v6(
        target=student_visual_tc_pl_lite_target,
        sample_id=sample_id,
        image_url=image_url,
        image_file=image_file,
        source_run_dir=output_dir,
        label_source="assistant_expert_gold",
    )
    student_ablation_target = (
        build_student_answer_only_target_v13(student_structured)
        if _clean_text(ablation.get("student_target_family")) == "answer_only"
        else student_visual_tc_pl_lite_target
    )
    student_ablation_quality = (
        validate_student_answer_only_target_v13(student_ablation_target)
        if _clean_text(ablation.get("student_target_family")) == "answer_only"
        else student_visual_tc_pl_lite_quality
    )
    student_manifest = build_student_training_manifest_v13(
        student_structured_export,
        student_reasoning,
        student_boundary,
        student_boundary_compact,
        student_tc_composition_compact,
    )
    student_sampling_manifest = build_student_sampling_manifest_v13(student_structured_export, student_boundary)

    audit_record = build_audit_record_v13(
        sample_id=sample_id,
        image_url=image_url,
        image_file=image_file,
        evidence_ledger=evidence_ledger,
        tc_generation=tc_generation,
        verification_report=verification_report,
        reliability_gate=reliability_gate,
        tc_pl_mapping_policy=tc_pl_mapping_policy,
        mapping_result=mapping_result,
        student_structured=student_structured,
        tc_candidate_lifecycle=tc_candidate_lifecycle,
        w1_regional_synthesis=w1_regional_synthesis,
        w1_interaction_graph=w1_interaction_graph,
        w1_tc_consumption=w1_tc_consumption,
        open_pl_candidate_audit=open_pl_candidate_audit,
    )

    result = {
        "schema_version": SCHEMA_VERSION,
        "sample_id": sample_id,
        "ablation_config": ablation,
        "evidence_ledger": evidence_ledger,
        "tc_generation": tc_generation,
        "visual_trigger_groups": visual_trigger_groups,
        "tc_verification_report": verification_report,
        "tc_reliability_gate": reliability_gate,
        "tc_pl_mapping_policy": tc_pl_mapping_policy,
        "tc_pl_mapping": mapping_result,
        "pl_hypotheses": pl_hypotheses,
        "tc_candidate_lifecycle": tc_candidate_lifecycle,
        "tc_candidate_pool": tc_candidate_lifecycle,
        "w1_regional_synthesis": w1_regional_synthesis,
        "w1_interaction_graph": w1_interaction_graph,
        "w1_tc_consumption": w1_tc_consumption,
        "w1_admissibility_review_report": w1_admissibility_review_report,
        "open_pl_candidate_audit": open_pl_candidate_audit,
        "student_structured": student_structured_export,
        "student_structured_raw": student_structured,
        "student_reasoning_light": student_reasoning,
        "student_boundary": student_boundary,
        "student_decision_compact": student_decision_compact,
        "student_boundary_compact": student_boundary_compact,
        "student_tc_composition_compact": student_tc_composition_compact,
        "student_tc_priority_rank": student_tc_priority_rank,
        "student_visual_tc_pl_lite_target": student_visual_tc_pl_lite_target,
        "student_visual_tc_pl_lite_sft": student_visual_tc_pl_lite_sft,
        "student_visual_tc_pl_lite_quality": student_visual_tc_pl_lite_quality,
        "student_visual_tc_pl_lite_manifest": student_visual_tc_pl_lite_manifest,
        "student_ablation_target": student_ablation_target,
        "student_ablation_quality": student_ablation_quality,
        "student_train_manifest": student_manifest,
        "student_sampling_manifest": student_sampling_manifest,
        "audit_record": audit_record,
        "w1_admissibility_audit": w1_admissibility_audit,
        "pipeline_summary": {
            "num_w1_evidence": len(_reviewed_w1_items(evidence_ledger)),
            "num_tc_eligible_evidence": len(_as_list(evidence_ledger.get("tc_eligible_evidence_items"))),
            "w1_admissibility_distribution": _as_dict(_as_dict(evidence_ledger.get("ledger_meta")).get("w1_admissibility_distribution")),
            "num_w1_regional_synthesis": len(w1_regional_synthesis),
            "num_w1_interactions": len(w1_interaction_graph),
            "num_visual_trigger_groups": len(_as_list(visual_trigger_groups.get("groups"))),
            "num_multi_w1_trigger_groups": sum(1 for g in _as_list(visual_trigger_groups.get("groups")) if len(_as_list(_as_dict(g).get("support_w1"))) >= 2),
            "num_w1_consumption_records": len(w1_tc_consumption),
            "num_candidate_false_negative_w1": int(_as_dict(w1_admissibility_review_report.get("summary")).get("num_candidate_false_negative_w1", 0) or 0),
            "num_generated_tcs": len(generated_tcs),
            "num_retained_tcs": len(retained_tcs),
            "num_audit_only_tcs": len(audit_only_tcs),
            "num_rejected_tcs": len(rejected_tcs),
            "num_tc_pl_links": len(_as_list(mapping_result.get("tc_pl_links"))),
            "num_pl_hypotheses": len(pl_hypotheses),
            "student_lite_v6_valid": bool(student_visual_tc_pl_lite_quality.get("valid")),
            "student_lite_v6_compression_ratio": _as_dict(student_visual_tc_pl_lite_manifest.get("compression")).get("ratio"),
            "student_lite_v6_dropped_unique_pl": len(_as_list(student_visual_tc_pl_lite_manifest.get("dropped_unique_pl"))),
            "ablation_mode": _clean_text(ablation.get("ablation_mode")),
            "student_ablation_valid": bool(student_ablation_quality.get("valid")),
            "abstain": bool(student_structured.get("abstain")),
            "abstain_reason": _clean_text(student_structured.get("abstain_reason")),
        },
    }

    if write_outputs:
        _ensure_dir(output_dir)
        unified_only = os.getenv("VLM0525_UNIFIED_ONLY", "1").strip().lower() not in {"0", "false", "no"}
        jsonl_names = [
            "v13_w1_regional_synthesis.jsonl",
            "v13_w1_tc_consumption.jsonl",
            "v13_w1_admissibility_audit.jsonl",
            "v13_tc_candidate_pool.jsonl",
            "v13_iso21448_tc_review.jsonl",
            "v13_w1_element_evidence.jsonl",
            "student_visual_tc_pl_lite_sft_v6.jsonl",
            "audit_export_v13.jsonl",
        ]
        if not unified_only:
            jsonl_names.extend([
            "student_train_structured_v13.jsonl",
            "student_train_reasoning_light_v13.jsonl",
            "student_train_boundary_v13.jsonl",
            "student_train_decision_compact_v13.jsonl",
            "student_train_boundary_compact_v13.jsonl",
            "student_train_tc_composition_compact_v13.jsonl",
            ])
        for jsonl_name in jsonl_names:
            _touch_jsonl(os.path.join(output_dir, jsonl_name))
        _safe_json_dump(os.path.join(output_dir, "v13_evidence_ledger.json"), evidence_ledger)
        _safe_json_dump(os.path.join(output_dir, "v13_ablation_config.json"), ablation)
        _safe_json_dump(os.path.join(output_dir, "v13_ablation_trace.json"), {
            "schema_version": "v13_ablation_trace_v1",
            "sample_id": sample_id,
            "image_url": image_url,
            "image_file": image_file,
            "ablation_mode": _clean_text(ablation.get("ablation_mode")),
            "evidence_ledger": evidence_ledger,
            "tc_generation": tc_generation,
            "tc_verification_report": verification_report,
            "tc_reliability_gate": reliability_gate,
            "tc_pl_mapping": mapping_result,
            "student_structured": student_structured,
            "student_tc_priority_rank": student_tc_priority_rank,
            "semantic_hardcoding": False,
            "python_semantic_fallback": False,
        })
        _safe_json_dump(os.path.join(output_dir, "v13_w1_visual_evidence.json"), {
            "schema_version": "v13_w1_visual_evidence_v1",
            "sample_id": sample_id,
            "records": _visual_w1_items(evidence_ledger),
        })
        _safe_json_dump(os.path.join(output_dir, "v13_w1_tc_eligibility_review.json"), {
            "schema_version": "v13_w1_tc_eligibility_review_v1",
            "sample_id": sample_id,
            "records": _as_list(evidence_ledger.get("w1_tc_eligibility_review")),
        })
        _safe_json_dump(os.path.join(output_dir, "v13_reviewed_w1_trace.json"), {
            "schema_version": "v13_reviewed_w1_trace_v1",
            "sample_id": sample_id,
            "records": _reviewed_w1_items(evidence_ledger),
        })
        _safe_json_dump(os.path.join(output_dir, "v13_w1_element_evidence.json"), {
            "schema_version": "v13_w1_element_evidence_v1",
            "sample_id": sample_id,
            "records": _as_list(evidence_ledger.get("w1_element_evidence_items")),
        })
        for element_record in _as_list(evidence_ledger.get("w1_element_evidence_items")):
            _append_jsonl(os.path.join(output_dir, "v13_w1_element_evidence.jsonl"), element_record)
        _safe_json_dump(os.path.join(output_dir, "v13_w1_regional_synthesis.json"), {
            "schema_version": "v13_w1_regional_synthesis_v1",
            "sample_id": sample_id,
            "records": w1_regional_synthesis,
        })
        for syn_record in w1_regional_synthesis:
            _append_jsonl(os.path.join(output_dir, "v13_w1_regional_synthesis.jsonl"), syn_record)
        _safe_json_dump(os.path.join(output_dir, "v13_w1_interaction_graph.json"), {
            "schema_version": "v13_w1_interaction_graph_v1",
            "sample_id": sample_id,
            "records": w1_interaction_graph,
        })
        _safe_json_dump(os.path.join(output_dir, "v13_w1_tc_consumption.json"), {
            "schema_version": "v13_w1_tc_consumption_v1",
            "sample_id": sample_id,
            "records": w1_tc_consumption,
            "summary": {
                "num_records": len(w1_tc_consumption),
                "num_suppressed": sum(1 for x in w1_tc_consumption if _clean_text(_as_dict(x).get("consumption_status")) == "suppressed_with_reason"),
            },
        })
        for consumption_record in w1_tc_consumption:
            _append_jsonl(os.path.join(output_dir, "v13_w1_tc_consumption.jsonl"), consumption_record)
        _safe_json_dump(os.path.join(output_dir, "v13_w1_admissibility_review_report.json"), w1_admissibility_review_report)
        review_lines = [
            "# V13 W1 Admissibility Review Report",
            "",
            f"Sample: {sample_id}",
            f"Reviewed non-admissible W1: {_as_dict(w1_admissibility_review_report.get('summary')).get('num_reviewed_non_admissible_w1', 0)}",
            f"Candidate false-negative W1: {_as_dict(w1_admissibility_review_report.get('summary')).get('num_candidate_false_negative_w1', 0)}",
            "",
        ]
        for rec in _as_list(w1_admissibility_review_report.get("records")):
            rd = _as_dict(rec)
            if not rd.get("candidate_false_negative_w1"):
                continue
            review_lines.append(
                f"- {rd.get('w1_id')}: {rd.get('current_admissibility')} "
                f"score={rd.get('structural_review_score')} reason={rd.get('review_reason')}"
            )
        _safe_text_dump(os.path.join(output_dir, "v13_w1_admissibility_review_report.md"), "\n".join(review_lines) + "\n")
        _safe_json_dump(os.path.join(output_dir, "v13_open_pl_candidate_audit.json"), open_pl_candidate_audit)
        _safe_json_dump(os.path.join(output_dir, "v13_w1_admissibility_audit.json"), {
            "schema_version": "v13_w1_admissibility_audit_v1",
            "sample_id": sample_id,
            "records": w1_admissibility_audit,
            "summary": _as_dict(_as_dict(evidence_ledger.get("ledger_meta")).get("w1_admissibility_distribution")),
        })
        for w1_record in w1_admissibility_audit:
            _append_jsonl(os.path.join(output_dir, "v13_w1_admissibility_audit.jsonl"), w1_record)
        _safe_json_dump(os.path.join(output_dir, "v13_tc_verification_report.json"), verification_report)
        image_first_generation = _as_dict(tc_generation.get("image_first_tc_generation"))
        iso21448_review = _as_dict(image_first_generation.get("iso21448_tc_review"))
        _safe_json_dump(os.path.join(output_dir, "v13_image_first_tc_candidates.json"), image_first_generation)
        _safe_json_dump(os.path.join(output_dir, "v13_iso21448_tc_review.json"), iso21448_review)
        for review_record in _as_list(iso21448_review.get("reviewed_tcs")):
            _append_jsonl(os.path.join(output_dir, "v13_iso21448_tc_review.jsonl"), review_record)
        _safe_json_dump(os.path.join(output_dir, "v13_tc_merge_plan.json"), {
            "schema_version": "v13_tc_merge_plan_v1",
            "source": _clean_text(_as_dict(iso21448_review.get("review_meta")).get("source")),
            "records": [
                {
                    "tc_id": _clean_text(_as_dict(tc).get("tc_id")),
                    "source_tc_ids": _as_list(_as_dict(tc).get("merge_source_tc_ids")),
                    "merge_reason": _clean_text(_as_dict(_as_dict(tc).get("iso21448_review")).get("merge_reason")),
                }
                for tc in _as_list(iso21448_review.get("reviewed_tcs"))
                if len(_as_list(_as_dict(tc).get("merge_source_tc_ids"))) >= 2
            ],
        })
        _safe_json_dump(os.path.join(output_dir, "v13_reviewed_tc_set.json"), {
            "schema_version": "v13_reviewed_tc_set_v1",
            "records": _as_list(iso21448_review.get("reviewed_tcs")),
            "audit_only_tcs": _as_list(iso21448_review.get("audit_only_tcs")),
            "dropped_tcs": _as_list(iso21448_review.get("dropped_tcs")),
        })
        _safe_json_dump(os.path.join(output_dir, "v13_visual_trigger_groups.json"), visual_trigger_groups)
        _safe_json_dump(os.path.join(output_dir, "v13_visual_trigger_group_quality.json"), {
            "schema_version": "v13_visual_trigger_group_quality_v1",
            "sample_id": sample_id,
            "num_groups": len(_as_list(visual_trigger_groups.get("groups"))),
            "num_multi_w1_groups": sum(1 for g in _as_list(visual_trigger_groups.get("groups")) if len(_as_list(_as_dict(g).get("support_w1"))) >= 2),
            "source": _clean_text(_as_dict(visual_trigger_groups.get("grouping_meta")).get("source")),
        })
        _safe_json_dump(os.path.join(output_dir, "v13_tc_reliability_gate.json"), reliability_gate)
        legacy_pl_policy_path = os.path.join(output_dir, "v13_pl_" + "admissibility.json")
        if os.path.exists(legacy_pl_policy_path):
            os.remove(legacy_pl_policy_path)
        _safe_json_dump(os.path.join(output_dir, "v13_tc_pl_mapping_policy.json"), tc_pl_mapping_policy)
        _safe_json_dump(os.path.join(output_dir, "v13_tc_pl_links.json"), mapping_result)
        _safe_json_dump(os.path.join(output_dir, "v13_tc_candidate_pool.json"), {
            "schema_version": "v13_tc_candidate_pool_v1",
            "sample_id": sample_id,
            "records": tc_candidate_lifecycle,
            "summary": {
                "num_records": len(tc_candidate_lifecycle),
                "stage_distribution": {
                    stage: sum(1 for x in tc_candidate_lifecycle if _clean_text(_as_dict(x).get("candidate_stage")) == stage)
                    for stage in ["retained", "audit_only", "rejected", "generated"]
                },
            },
        })
        for pool_record in tc_candidate_lifecycle:
            _append_jsonl(os.path.join(output_dir, "v13_tc_candidate_pool.jsonl"), pool_record)
        _safe_json_dump(os.path.join(output_dir, "v13_evidence_pipeline_result.json"), result)
        _safe_json_dump(os.path.join(output_dir, "v13_student_tc_priority_rank.json"), student_tc_priority_rank)
        _safe_json_dump(os.path.join(output_dir, "student_visual_tc_pl_lite_target_v6.json"), student_visual_tc_pl_lite_target)
        _safe_json_dump(os.path.join(output_dir, "student_visual_tc_pl_lite_manifest_v6.json"), student_visual_tc_pl_lite_manifest)
        _safe_json_dump(os.path.join(output_dir, "student_ablation_target.json"), student_ablation_target)
        _safe_json_dump(os.path.join(output_dir, "student_ablation_quality.json"), student_ablation_quality)
        if not unified_only:
            _append_jsonl(os.path.join(output_dir, "student_train_structured_v13.jsonl"), student_structured_export)
            for reasoning_record in student_reasoning:
                _append_jsonl(os.path.join(output_dir, "student_train_reasoning_light_v13.jsonl"), reasoning_record)
            for boundary_record in student_boundary:
                _append_jsonl(os.path.join(output_dir, "student_train_boundary_v13.jsonl"), boundary_record)
            _append_jsonl(os.path.join(output_dir, "student_train_decision_compact_v13.jsonl"), student_decision_compact)
            for boundary_compact_record in student_boundary_compact:
                _append_jsonl(os.path.join(output_dir, "student_train_boundary_compact_v13.jsonl"), boundary_compact_record)
            for composition_record in student_tc_composition_compact:
                _append_jsonl(os.path.join(output_dir, "student_train_tc_composition_compact_v13.jsonl"), composition_record)
        _append_jsonl(os.path.join(output_dir, "student_visual_tc_pl_lite_sft_v6.jsonl"), student_visual_tc_pl_lite_sft)
        if not unified_only:
            _safe_json_dump(os.path.join(output_dir, "student_train_manifest_v13.json"), student_manifest)
            _safe_json_dump(os.path.join(output_dir, "student_train_sampling_manifest_v13.json"), student_sampling_manifest)
        _append_jsonl(os.path.join(output_dir, "audit_export_v13.jsonl"), audit_record)

    return result


def run_sotif_v13_replay_ablation_from_result(
    full_result: Dict[str, Any],
    output_dir: str = ".",
    model: str = "",
    api_key: str = "",
    ablation_mode: str = "student_answer_only",
    image_url: str = "",
    image_file: str = "",
    mapping_temperature: float = 0.05,
    use_student_pl_keys: bool = True,
    write_outputs: bool = True,
) -> Dict[str, Any]:
    """Replay a paper ablation from one saved full pipeline result.

    This function keeps the visual trace fixed whenever the ablation allows it.
    It does not synthesize semantic fallback text: changed semantic stages are
    either re-run with the LLM or left empty/fail-closed by their normal
    validators.
    """
    full_result = _as_dict(full_result)
    ablation = _ablation_config(ablation_mode)
    mode = _clean_text(ablation.get("ablation_mode"))
    evidence_ledger = _as_dict(full_result.get("evidence_ledger"))
    image_url = _clean_text(image_url) or _clean_text(full_result.get("image_url"))
    image_file = _clean_text(image_file) or _clean_text(full_result.get("image_file"))
    sample_source = image_url or image_file or _clean_text(full_result.get("sample_id")) or "sample"
    sample_id = _clean_text(full_result.get("sample_id")) or re.sub(r"[^A-Za-z0-9]+", "_", os.path.basename(sample_source))[:80] or "sample"

    tc_generation = _as_dict(full_result.get("tc_generation"))
    if mode == "no_iso_review":
        tc_generation, generated_tcs = _ablation_raw_tcs_without_iso_review(tc_generation)
        verification_report = verify_tcs_against_evidence(generated_tcs, evidence_ledger)
        reliability_gate = apply_support_conflict_ignorance_gate(generated_tcs, verification_report, evidence_ledger)
        retained_tcs = _as_list(reliability_gate.get("retained_tcs"))
        audit_only_tcs = _as_list(reliability_gate.get("audit_only_tcs"))
        rejected_tcs = _as_list(reliability_gate.get("rejected_tcs"))
    else:
        generated_tcs = _as_list(tc_generation.get("triggering_conditions"))
        verification_report = _as_dict(full_result.get("tc_verification_report"))
        reliability_gate = _as_dict(full_result.get("tc_reliability_gate"))
        retained_tcs = _as_list(reliability_gate.get("retained_tcs"))
        audit_only_tcs = _as_list(reliability_gate.get("audit_only_tcs"))
        rejected_tcs = _as_list(reliability_gate.get("rejected_tcs"))

    if mode == "no_pl_precision":
        mapping_result = map_tcs_to_pls_with_llm_only(
            retained_tcs=retained_tcs,
            evidence_ledger=evidence_ledger,
            image_url=image_url,
            image_file=image_file,
            model=model,
            api_key=api_key,
            temperature=mapping_temperature,
            use_student_pl_keys=use_student_pl_keys,
            require_precision_check=False,
            max_retries=2,
        )
    elif mode == "no_iso_review":
        mapping_result = map_tcs_to_pls_with_llm_only(
            retained_tcs=retained_tcs,
            evidence_ledger=evidence_ledger,
            image_url=image_url,
            image_file=image_file,
            model=model,
            api_key=api_key,
            temperature=mapping_temperature,
            use_student_pl_keys=use_student_pl_keys,
            require_precision_check=bool(ablation.get("use_pl_precision")),
            max_retries=2,
        )
    else:
        mapping_result = _as_dict(full_result.get("tc_pl_mapping"))

    pl_hypotheses = generate_pl_hypotheses_from_links(
        _as_list(mapping_result.get("tc_pl_links")),
        retained_tcs,
    )
    student_structured = export_student_structured_v13_enhanced(
        evidence_ledger=evidence_ledger,
        generated_tcs=generated_tcs,
        retained_tcs=retained_tcs,
        rejected_tcs=rejected_tcs,
        audit_only_tcs=audit_only_tcs,
        tc_pl_links=_as_list(mapping_result.get("tc_pl_links")),
        rejected_tc_pl_links=_as_list(mapping_result.get("rejected_tc_pl_links")),
        pl_hypotheses=pl_hypotheses,
        teacher_full={},
        image_url=image_url,
        image_file=image_file,
        tc_generation_meta=_as_dict(tc_generation.get("generation_meta")),
    )
    if mode in {"student_answer_only", "student_no_salient_overlap"}:
        student_tc_priority_rank = _as_dict(full_result.get("student_tc_priority_rank"))
    else:
        try:
            from sotif_teacher_V13_challenge_module import rank_student_tcs_with_llm_v13  # type: ignore
            student_tc_priority_rank = _call_with_supported_kwargs(
                rank_student_tcs_with_llm_v13,
                student_structured=student_structured,
                evidence_ledger=evidence_ledger,
                image_url=image_url,
                image_file=image_file,
                model=model,
                api_key=api_key,
                temperature=0.05,
            )
        except Exception as exc:
            student_tc_priority_rank = {
                "schema_version": "student_tc_priority_rank_v13",
                "ranked_tcs": [],
                "ranking_notes": "",
                "ranking_meta": {
                    "source": "llm_rank_failed_no_semantic_fallback",
                    "llm_error": repr(exc),
                },
            }

    student_visual_tc_pl_lite_target = build_student_visual_tc_pl_lite_target_v6(
        student_structured=student_structured,
        evidence_ledger=evidence_ledger,
        student_tc_rank=student_tc_priority_rank,
        sample_id=sample_id,
        keep_salient_overlap=bool(ablation.get("student_salient_overlap")),
    )
    student_visual_tc_pl_lite_quality = validate_student_visual_tc_pl_lite_target_v6(student_visual_tc_pl_lite_target)
    student_visual_tc_pl_lite_manifest = build_student_visual_tc_pl_lite_manifest_v6(
        target_v6=student_visual_tc_pl_lite_target,
        student_structured=student_structured,
        student_tc_rank=student_tc_priority_rank,
        quality_v6=student_visual_tc_pl_lite_quality,
    )
    student_visual_tc_pl_lite_quality = _as_dict(student_visual_tc_pl_lite_manifest.get("quality")) or student_visual_tc_pl_lite_quality
    student_ablation_target = (
        build_student_answer_only_target_v13(student_structured)
        if _clean_text(ablation.get("student_target_family")) == "answer_only"
        else student_visual_tc_pl_lite_target
    )
    student_ablation_quality = (
        validate_student_answer_only_target_v13(student_ablation_target)
        if _clean_text(ablation.get("student_target_family")) == "answer_only"
        else student_visual_tc_pl_lite_quality
    )

    result = {
        "schema_version": SCHEMA_VERSION,
        "sample_id": sample_id,
        "image_url": image_url,
        "image_file": image_file,
        "ablation_config": ablation,
        "replay_meta": {
            "schema_version": "v13_trace_reuse_ablation_replay_v1",
            "source_sample_id": _clean_text(full_result.get("sample_id")),
            "source_ablation_mode": _clean_text(_as_dict(full_result.get("ablation_config")).get("ablation_mode")) or "full",
            "semantic_hardcoding": False,
            "python_semantic_fallback": False,
        },
        "evidence_ledger": evidence_ledger,
        "tc_generation": tc_generation,
        "tc_verification_report": verification_report,
        "tc_reliability_gate": reliability_gate,
        "tc_pl_mapping": mapping_result,
        "pl_hypotheses": pl_hypotheses,
        "student_structured": _merge_student_structured_for_exports(student_structured),
        "student_structured_raw": student_structured,
        "student_tc_priority_rank": student_tc_priority_rank,
        "student_visual_tc_pl_lite_target": student_visual_tc_pl_lite_target,
        "student_visual_tc_pl_lite_quality": student_visual_tc_pl_lite_quality,
        "student_visual_tc_pl_lite_manifest": student_visual_tc_pl_lite_manifest,
        "student_ablation_target": student_ablation_target,
        "student_ablation_quality": student_ablation_quality,
        "pipeline_summary": {
            "num_w1_evidence": len(_reviewed_w1_items(evidence_ledger)),
            "num_tc_eligible_evidence": len(_as_list(evidence_ledger.get("tc_eligible_evidence_items"))),
            "w1_admissibility_distribution": _as_dict(_as_dict(evidence_ledger.get("ledger_meta")).get("w1_admissibility_distribution")),
            "num_generated_tcs": len(generated_tcs),
            "num_retained_tcs": len(retained_tcs),
            "num_audit_only_tcs": len(audit_only_tcs),
            "num_rejected_tcs": len(rejected_tcs),
            "num_tc_pl_links": len(_as_list(mapping_result.get("tc_pl_links"))),
            "num_pl_hypotheses": len(pl_hypotheses),
            "student_lite_v6_valid": bool(student_visual_tc_pl_lite_quality.get("valid")),
            "student_lite_v6_compression_ratio": _as_dict(student_visual_tc_pl_lite_manifest.get("compression")).get("ratio"),
            "student_lite_v6_dropped_unique_pl": len(_as_list(student_visual_tc_pl_lite_manifest.get("dropped_unique_pl"))),
            "ablation_mode": mode,
            "student_ablation_valid": bool(student_ablation_quality.get("valid")),
            "abstain": bool(student_structured.get("abstain")),
            "abstain_reason": _clean_text(student_structured.get("abstain_reason")),
        },
    }

    if write_outputs:
        _ensure_dir(output_dir)
        _safe_json_dump(os.path.join(output_dir, "v13_ablation_config.json"), ablation)
        _safe_json_dump(os.path.join(output_dir, "v13_evidence_pipeline_result.json"), result)
        _safe_json_dump(os.path.join(output_dir, "v13_tc_pl_links.json"), mapping_result)
        _safe_json_dump(os.path.join(output_dir, "v13_tc_reliability_gate.json"), reliability_gate)
        _safe_json_dump(os.path.join(output_dir, "v13_tc_verification_report.json"), verification_report)
        _safe_json_dump(os.path.join(output_dir, "v13_reviewed_tc_set.json"), {
            "schema_version": "v13_reviewed_tc_set_v1",
            "records": retained_tcs,
            "audit_only_tcs": audit_only_tcs,
            "dropped_tcs": rejected_tcs,
        })
        _safe_json_dump(os.path.join(output_dir, "v13_student_tc_priority_rank.json"), student_tc_priority_rank)
        _safe_json_dump(os.path.join(output_dir, "student_visual_tc_pl_lite_target_v6.json"), student_visual_tc_pl_lite_target)
        _safe_json_dump(os.path.join(output_dir, "student_visual_tc_pl_lite_manifest_v6.json"), student_visual_tc_pl_lite_manifest)
        _safe_json_dump(os.path.join(output_dir, "student_ablation_target.json"), student_ablation_target)
        _safe_json_dump(os.path.join(output_dir, "student_ablation_quality.json"), student_ablation_quality)

    return result


# ============================================================
# CLI smoke run with a minimal mock, useful for local tests.
# ============================================================

if __name__ == "__main__":
    mock_w1 = {
        "scene_understanding": {},
        "canonical_evidence_catalog": {
            "regions": [
                {
                    "canonical_ref": "ER_demo1",
                    "sector": "right_roadside",
                    "clarity_level": "degraded",
                    "top_degradation": ["partial_occlusion", "low_contrast"],
                    "salient_cues": ["pedestrian-like small object partly obscured by parked vehicle"],
                }
            ],
            "objects": [],
            "notes": [],
        },
    }
    mock_teacher = {"distillation_seed": {"quality_gate": {"grounding_pass": True}, "retained_exports": []}}
    res = run_sotif_v13_evidence_pipeline(
        w1_norm=mock_w1,
        teacher_full=mock_teacher,
        image_url="mock.jpg",
        output_dir=".",
        write_outputs=False,
    )
    print(json.dumps(res["pipeline_summary"], ensure_ascii=False, indent=2))
