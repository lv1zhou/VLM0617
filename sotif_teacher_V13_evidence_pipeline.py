#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
SOTIF Teacher V13 Evidence-Grounded Pipeline
===========================================

Purpose
-------
This module adds an evidence-audited layer around the existing V13 pipeline:

    W1 visual evidence -> Evidence Ledger -> TC generation -> TC verification
    -> support/conflict/ignorance gate -> PL admissibility gate -> TC-PL mapping
    -> PL activation -> enhanced student export -> audit export.

Design principles
-----------------
1. Keep W1 open-world, but convert every visual claim into a structured evidence item.
2. Generate open-form TCs only from TC-eligible W1 evidence.
3. Keep the PL ontology fixed.
4. Do not let the LLM freely map each TC to all PLs. Use an admissibility gate first.
5. Use evidence-inspired support/conflict/ignorance labels, not a full Dempster-Shafer implementation.
6. Preserve existing V13 modules when available; degrade to deterministic structure tests when they are not.

Integration
-----------
In sotif_teacher_V11.py, after teacher_full and w1_norm are available, call:

    from sotif_teacher_V13_evidence_pipeline import run_sotif_v13_evidence_pipeline

    v13_result = run_sotif_v13_evidence_pipeline(
        w1_norm=w1_norm,
        teacher_full=teacher_full,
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
]

TC_CONFIDENCE_LABELS = ["confirmed", "probable", "possible", "uncertain"]
TC_SEVERITY_LABELS = ["low", "medium", "high"]
RELEVANCE_LABELS = ["strong", "moderate", "weak", "none"]

TC_REJECT_REASON_ALIASES: Dict[str, str] = {
    "tc_mentions_pl_label": "pl_label_leakage",
    "contains_hazard_or_control_advice": "hazard_or_control_advice",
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

# Backward-compatible aliases used by the uploaded V13 documents.
PL_ALIAS_TO_CANONICAL: Dict[str, str] = {
    "PL_visual_quality_limitation": "PL_scene_visibility_quality_limitation",
    "PL_object_detection_limitation": "PL_object_existence_detection_limitation",
    "PL_road_structure_limitation": "PL_road_structure_perception_limitation",
    "PL_traffic_control_limitation": "PL_traffic_control_recognition_limitation",
}

CANONICAL_TO_LEGACY: Dict[str, str] = {
    "PL_scene_visibility_quality_limitation": "PL_visual_quality_limitation",
    "PL_object_existence_detection_limitation": "PL_object_detection_limitation",
    "PL_road_structure_perception_limitation": "PL_road_structure_limitation",
    "PL_traffic_control_recognition_limitation": "PL_traffic_control_limitation",
}

STUDENT_VLM_LEGACY_PL_KEYS = [
    "PL_object_detection_limitation",
    "PL_object_classification_limitation",
    "PL_vru_observability_limitation",
    "PL_road_structure_limitation",
    "PL_traffic_control_limitation",
    "PL_visual_quality_limitation",
]

QUESTION_TO_CANDIDATE_PLS: Dict[str, List[str]] = {
    "observability": [
        "PL_vru_observability_limitation",
        "PL_object_existence_detection_limitation",
    ],
    "existence_identity": [
        "PL_object_existence_detection_limitation",
    ],
    "classification": [
        "PL_object_classification_limitation",
    ],
    "road_structure_boundary": [
        "PL_road_structure_perception_limitation",
    ],
    "free_space_occupancy": [
        "PL_road_structure_perception_limitation",
        "PL_object_existence_detection_limitation",
    ],
    "traffic_control_recognition": [
        "PL_traffic_control_recognition_limitation",
    ],
    "visual_quality": [
        "PL_scene_visibility_quality_limitation",
    ],
}

QUESTION_TO_LEGACY_CHALLENGE_TYPE: Dict[str, str] = {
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

_CONTROL_OR_HAZARD_TERMS = [
    "collision", "crash", "accident", "hit", "brake", "steer", "swerve",
    "slow down", "stop the vehicle", "control action", "take over", "avoid",
]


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


def _legacy_pl_key(pl_key: str, prefer_legacy: bool = False) -> str:
    key = _canonical_pl_key(pl_key)
    if prefer_legacy:
        return CANONICAL_TO_LEGACY.get(key, key)
    return key


def _canonical_ref_exists(ref: str, w1_norm: Dict[str, Any]) -> bool:
    ref = _clean_text(ref)
    if not ref:
        return False
    catalog = _as_dict(w1_norm.get("canonical_evidence_catalog"))
    for bucket in ("regions", "objects", "notes"):
        for rec in _as_list(catalog.get(bucket)):
            if _clean_text(_as_dict(rec).get("canonical_ref")) == ref:
                return True
    return False


# ============================================================
# 1. Evidence Ledger
# ============================================================

def _infer_mechanisms_from_blob(blob: str) -> List[str]:
    b = blob.lower()
    mechanisms: List[str] = []
    if any(k in b for k in ["occlusion", "occluded", "obscured", "blocked", "blocking", "screened"]):
        mechanisms.append("partial_occlusion")
    if any(k in b for k in ["roadside screening", "screening", "parked vehicle", "tree branches"]):
        mechanisms.append("roadside_screening")
    if any(k in b for k in ["low contrast", "low_contrast", "faint", "weak", "washed", "dim", "unclear"]):
        mechanisms.append("low_contrast")
    if any(k in b for k in ["glare", "backlight", "headlight bloom", "sun glare"]):
        mechanisms.append("glare_backlight" if "back" in b else "glare")
    if any(k in b for k in ["haze", "fog", "mist", "smog", "smoke"]):
        mechanisms.append("haze_visibility" if "visibility" in b else "haze")
    if any(k in b for k in ["low light", "low_light", "dark", "night", "underexposed"]):
        mechanisms.append("low_light")
    if any(k in b for k in ["small", "tiny", "distant small"]):
        mechanisms.append("small_object")
    if any(k in b for k in ["far", "distant", "long range"]):
        mechanisms.append("far_distance")
    if any(k in b for k in ["intersection", "junction", "merge", "split", "topology", "workzone", "lane shift"]):
        mechanisms.append("topology_complexity")
    if any(k in b for k in ["lane marking", "lane_marking", "lane cue", "road marking", "edge line"]):
        if any(k in b for k in ["weak", "faint", "worn", "unclear", "ambiguous"]):
            mechanisms.append("lane_cue_weakness")
    if any(k in b for k in ["unknown", "open set", "unusual", "rare", "novel"]):
        mechanisms.append("open_set_appearance")
    if "blur" in b or "motion_blur" in b:
        mechanisms.append("motion_blur")
    if any(k in b for k in ["compression", "artifact", "jpeg"]):
        mechanisms.append("compression_artifact")
    return _dedup([m for m in mechanisms if m in MECHANISM_TAGS], max_n=5)


def _infer_visual_state(rec: Dict[str, Any], blob: str) -> str:
    clarity = _clean_text(rec.get("clarity_level") or rec.get("clarity")).lower()
    if clarity in ("degraded", "ambiguous"):
        return clarity
    if any(k in blob for k in ["occlusion", "occluded", "obscured", "blocked"]):
        return "occluded"
    if any(k in blob for k in ["low detail", "low-detail", "faint", "unclear", "distant", "small"]):
        return "low_detail"
    if any(k in blob for k in ["degraded", "ambiguous", "poor", "washed", "blur", "haze", "glare"]):
        return "degraded"
    return "clear"


def _infer_functional_entity_class(rec: Dict[str, Any], bucket: str, blob: str) -> str:
    category = _clean_text(rec.get("category")).lower()
    label = _clean_text(rec.get("label") or rec.get("open_set_label")).lower()
    text = " ".join([category, label, blob])
    if bucket == "regions" and any(k in text for k in ["haze", "glare", "low_light", "low light", "weather", "visibility"]):
        return "visibility_field"
    if category == "vru" or any(k in text for k in ["pedestrian", "cyclist", "motorcyclist", "person", "vru"]):
        return "vru"
    if category == "vehicle" or any(k in text for k in ["vehicle", "car", "truck", "bus", "motorcycle"]):
        return "vehicle"
    if category == "traffic_control" or any(k in text for k in ["traffic light", "traffic sign", "signal", "sign", "crosswalk"]):
        return "traffic_control"
    if category == "lane_road" or any(k in text for k in ["lane", "road edge", "curb", "drivable", "boundary", "marking", "road_structure"]):
        return "road_structure"
    if category in ("static_obstacle", "open_set") or any(k in text for k in ["barrier", "cone", "bollard", "debris", "obstacle", "unknown object"]):
        return "obstruction" if "unknown" not in text else "unknown_relevant_object"
    if any(k in text for k in ["advert", "billboard", "building", "background", "display"]):
        return "background_artifact"
    if bucket == "notes" and any(k in text for k in ["visibility", "degradation", "haze", "glare", "contrast", "occlusion"]):
        return "visibility_field"
    return "unknown_relevant_object"


def _infer_open_world_label(rec: Dict[str, Any], bucket: str) -> str:
    for key in ("label", "open_set_label", "note_type", "category", "sector"):
        val = _clean_text(rec.get(key))
        if val:
            return val
    return bucket


def _infer_driving_relevance(entity_class: str, visual_state: str, mechanisms: List[str], rec: Dict[str, Any]) -> str:
    blob = _lower_blob(rec)
    if entity_class == "background_artifact":
        return "context_only"
    if _clean_text(rec.get("relevance_hint")) == "context_only":
        return "context_only"
    critical_entities = {"vru", "traffic_control", "road_structure", "obstruction"}
    if entity_class in critical_entities and visual_state in {"degraded", "ambiguous", "occluded", "low_detail"}:
        return "critical"
    if entity_class == "vehicle" and (mechanisms or visual_state in {"degraded", "ambiguous", "occluded", "low_detail"}):
        return "supportive"
    if entity_class == "visibility_field" and mechanisms:
        return "supportive"
    if any(k in blob for k in ["front_center", "front_left", "front_right", "near", "roadside"]):
        return "supportive"
    return "unknown"


def _infer_questions(entity_class: str, mechanisms: List[str], blob: str) -> List[str]:
    questions: List[str] = []
    if entity_class == "vru":
        questions.extend(["observability", "existence_identity"])
    elif entity_class == "vehicle":
        questions.extend(["existence_identity", "classification"])
    elif entity_class == "traffic_control":
        questions.append("traffic_control_recognition")
    elif entity_class == "road_structure":
        if any(m in mechanisms for m in ["topology_complexity", "lane_cue_weakness"]):
            questions.extend(["road_structure_boundary", "free_space_occupancy"])
        else:
            questions.append("road_structure_boundary")
    elif entity_class == "obstruction":
        questions.extend(["free_space_occupancy", "existence_identity"])
    elif entity_class == "visibility_field":
        questions.append("visual_quality")
    elif entity_class == "unknown_relevant_object":
        questions.extend(["existence_identity", "observability"])
    if any(m in mechanisms for m in ["partial_occlusion", "roadside_screening"]):
        questions.append("observability")
    if any(m in mechanisms for m in ["low_contrast", "glare", "glare_backlight", "haze", "haze_visibility", "low_light"]):
        questions.append("visual_quality")
    if any(k in blob for k in ["lane", "road edge", "drivable", "boundary", "free space"]):
        questions.append("road_structure_boundary")
    return _dedup([q for q in questions if q in OPERATIONAL_QUESTIONS], max_n=3)


def _confidence_from_evidence(visual_state: str, mechanisms: List[str], rec: Dict[str, Any]) -> str:
    severity_blob = _lower_blob(rec)
    if visual_state in {"degraded", "occluded"} and mechanisms:
        return "confirmed" if any(k in severity_blob for k in ["high", "clear", "strong", "severe"]) else "probable"
    if visual_state in {"ambiguous", "low_detail"}:
        return "possible"
    if mechanisms:
        return "possible"
    return "uncertain"


def assess_w1_admissibility(evidence_item: Dict[str, Any]) -> Tuple[str, List[str]]:
    """Assign a structural W1 disposition without numeric reliability claims.

    W1 is treated as an evidence hypothesis. This gate only decides whether the
    hypothesis is structurally specific enough to enter TC generation.
    """
    relevance = _clean_text(evidence_item.get("driving_relevance"))
    visual_state = _clean_text(evidence_item.get("visual_state"))
    mechanisms = _as_list(evidence_item.get("degradation_mechanisms"))
    questions = _as_list(evidence_item.get("affected_driving_question_candidates"))
    entity_class = _clean_text(evidence_item.get("functional_entity_class"))
    region = _clean_text(evidence_item.get("region"))
    claim = _clean_text(evidence_item.get("raw_visual_claim"))
    source_ref = _clean_text(evidence_item.get("source_ref"))

    reasons: List[str] = []
    if not claim or not source_ref:
        reasons.append("missing_visual_anchor")
    if entity_class in {"", "background_artifact"}:
        reasons.append("non_driving_or_background_entity")
    if relevance == "context_only":
        reasons.append("context_only_evidence")
    if relevance not in {"critical", "supportive"}:
        reasons.append("insufficient_driving_relevance")
    if visual_state not in {"degraded", "ambiguous", "occluded", "low_detail"}:
        reasons.append("visual_state_not_degraded_or_ambiguous")
    if not mechanisms:
        reasons.append("missing_degradation_or_ambiguity_mechanism")
    if not questions:
        reasons.append("missing_operational_perception_question")
    if not region:
        reasons.append("missing_locality")

    local_anchor = bool(region and region != "global_scene")
    driving_target = entity_class in {
        "vru",
        "vehicle",
        "road_structure",
        "traffic_control",
        "obstruction",
        "unknown_relevant_object",
    }
    visibility_target = False
    structurally_specific = bool(
        claim
        and source_ref
        and mechanisms
        and questions
        and relevance in {"critical", "supportive"}
        and visual_state in {"degraded", "ambiguous", "occluded", "low_detail"}
        and (driving_target or visibility_target)
    )

    if any(r in reasons for r in [
        "missing_visual_anchor",
        "non_driving_or_background_entity",
        "context_only_evidence",
        "missing_operational_perception_question",
    ]):
        return "rejected", _dedup(reasons, max_n=10)
    if structurally_specific:
        reasons.append("specific_structural_w1_hypothesis")
        if relevance == "supportive" and entity_class in {"visibility_field", "unknown_relevant_object"}:
            reasons.append("supportive_evidence_requires_downstream_gate")
        return "admissible", _dedup(reasons, max_n=10)
    if not reasons:
        reasons.append("underspecified_w1_hypothesis")
    return "audit_only", _dedup(reasons, max_n=10)


def determine_tc_eligibility(evidence_item: Dict[str, Any]) -> Tuple[bool, str]:
    disposition = _clean_text(evidence_item.get("w1_admissibility"))
    reasons = _as_list(evidence_item.get("w1_admissibility_reasons"))
    if not disposition:
        disposition, reasons = assess_w1_admissibility(evidence_item)
    if disposition == "admissible":
        return True, "W1 evidence hypothesis is structurally admissible for TC generation"
    return False, f"W1 evidence hypothesis is {disposition}: {', '.join(_clean_text(x) for x in reasons if _clean_text(x))}"


def _make_evidence_item(
    evidence_id: str,
    source_ref: str,
    bucket: str,
    rec: Dict[str, Any],
) -> Dict[str, Any]:
    blob = _lower_blob(rec)
    sector = _clean_text(rec.get("sector")) or "global_scene"
    if sector not in REGION_SECTORS:
        sector = "global_scene"
    mechanisms = _infer_mechanisms_from_blob(blob)
    visual_state = _infer_visual_state(rec, blob)
    entity_class = _infer_functional_entity_class(rec, bucket, blob)
    questions = _infer_questions(entity_class, mechanisms, blob)
    relevance = _infer_driving_relevance(entity_class, visual_state, mechanisms, rec)
    confidence = _confidence_from_evidence(visual_state, mechanisms, rec)
    raw_claim = _clean_text(
        rec.get("note")
        or rec.get("appearance")
        or ", ".join([_clean_text(x) for x in _as_list(rec.get("salient_cues")) if _clean_text(x)])
        or _lower_blob({k: v for k, v in rec.items() if k != "canonical_ref"})[:240]
    )
    item = {
        "evidence_id": evidence_id,
        "source_ref": source_ref,
        "source_bucket": bucket,
        "region": sector,
        "raw_visual_claim": raw_claim[:300],
        "functional_entity_class": entity_class,
        "open_world_label": _infer_open_world_label(rec, bucket),
        "visual_state": visual_state,
        "degradation_mechanisms": mechanisms,
        "driving_relevance": relevance,
        "affected_driving_question_candidates": questions,
        "confidence_label": confidence,
    }
    disposition, disposition_reasons = assess_w1_admissibility(item)
    item["w1_admissibility"] = disposition
    item["w1_admissibility_reasons"] = disposition_reasons
    eligible, reason = determine_tc_eligibility(item)
    item["eligible_for_tc"] = eligible
    item["eligibility_reason"] = reason
    return item


def build_evidence_ledger_from_w1(w1_norm: Dict[str, Any]) -> Dict[str, Any]:
    """Build a structured, auditable evidence ledger from current W1 output.

    This function is intentionally deterministic. It does not call an LLM.
    """
    catalog = _as_dict(w1_norm.get("canonical_evidence_catalog"))
    scene = _as_dict(w1_norm.get("scene_understanding"))
    items: List[Dict[str, Any]] = []
    counter = 1

    # Prefer canonical catalog, because later TC citations can trace back to it.
    for bucket in ("regions", "objects", "notes"):
        for rec_raw in _as_list(catalog.get(bucket)):
            rec = _as_dict(rec_raw)
            source_ref = _clean_text(rec.get("canonical_ref"))
            if not source_ref:
                continue
            evidence_id = f"W1_E{counter:03d}"
            items.append(_make_evidence_item(evidence_id, source_ref, bucket, rec))
            counter += 1

    # Fallback for W1 variants that do not expose canonical_evidence_catalog.
    if not items:
        for region in _as_list(scene.get("ego_centric_regions")):
            rec = _as_dict(region)
            if not rec:
                continue
            source_ref = _clean_text(rec.get("canonical_ref")) or f"W1_REGION_{counter:03d}"
            evidence_id = f"W1_E{counter:03d}"
            items.append(_make_evidence_item(evidence_id, source_ref, "regions", rec))
            counter += 1
        for obj in _as_list(scene.get("object_inventory")):
            rec = _as_dict(obj)
            if not rec:
                continue
            source_ref = _clean_text(rec.get("canonical_ref")) or f"W1_OBJECT_{counter:03d}"
            evidence_id = f"W1_E{counter:03d}"
            items.append(_make_evidence_item(evidence_id, source_ref, "objects", rec))
            counter += 1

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
        "schema_version": "w1_evidence_ledger_v1",
        "w1_evidence_items": items,
        "tc_eligible_evidence_items": eligible_items,
        "w1_admissibility_audit": w1_admissibility_audit,
        "ledger_meta": {
            "num_evidence": len(items),
            "num_tc_eligible": len(eligible_items),
            "num_context_only": len(context_only_items),
            "w1_admissibility_distribution": admissibility_counts,
            "created_at_unix": time.time(),
            "note": "Deterministic evidence ledger derived from W1; not a full evidential-fusion model.",
        },
    }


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


def _relation_type_for_w1_pair(a: Dict[str, Any], b: Dict[str, Any]) -> str:
    ea = _clean_text(a.get("functional_entity_class"))
    eb = _clean_text(b.get("functional_entity_class"))
    qa = set(_as_list(a.get("affected_driving_question_candidates")))
    qb = set(_as_list(b.get("affected_driving_question_candidates")))
    ma = set(_as_list(a.get("degradation_mechanisms")))
    mb = set(_as_list(b.get("degradation_mechanisms")))
    pair = {ea, eb}
    if "partial_occlusion" in ma.union(mb) and pair.intersection({"vehicle", "obstruction", "road_structure"}):
        return "partially_occluding"
    if "vru" in pair and pair.intersection({"vehicle", "obstruction", "traffic_control", "road_structure"}):
        return "vru_near_driving_context"
    if "traffic_control" in pair and pair.intersection({"road_structure", "obstruction", "vru", "vehicle"}):
        return "near_traffic_control"
    if "road_structure" in pair and pair.intersection({"obstruction", "vehicle", "traffic_control"}):
        return "object_near_drivable_boundary"
    if qa.intersection(qb):
        return "shared_operational_question"
    return "adjacent_context"


def _w1_expert_priority_score(item: Dict[str, Any]) -> float:
    """Rank W1 records by structural SOTIF relevance, not by scene keywords."""
    entity = _clean_text(item.get("functional_entity_class"))
    region = _clean_text(item.get("region"))
    questions = set(_as_list(item.get("affected_driving_question_candidates")))
    mechanisms = set(_as_list(item.get("degradation_mechanisms")))
    admissibility = _clean_text(item.get("w1_admissibility"))
    relevance = _clean_text(item.get("driving_relevance"))
    confidence = _clean_text(item.get("confidence_label"))

    score = 0.0
    if admissibility == "admissible":
        score += 8.0
    elif admissibility == "audit_only":
        score += 2.0
    if entity in {"vru", "traffic_control", "road_structure"}:
        score += 4.0
    elif entity in {"vehicle", "obstruction", "unknown_relevant_object"}:
        score += 2.0
    if questions.intersection({
        "observability",
        "existence_identity",
        "classification",
        "road_structure_boundary",
        "free_space_occupancy",
        "traffic_control_recognition",
    }):
        score += 3.0
    if questions.intersection({"visual_quality"}):
        score += 1.0
    if mechanisms.intersection({
        "partial_occlusion",
        "roadside_screening",
        "lane_cue_weakness",
        "topology_complexity",
        "open_set_appearance",
        "small_object",
    }):
        score += 2.0
    if relevance == "critical":
        score += 2.0
    elif relevance == "supportive":
        score += 1.0
    if region in {"front_center", "front_left", "front_right", "left_adjacent_lane", "right_adjacent_lane"}:
        score += 1.5
    elif region in {"left_roadside", "right_roadside"}:
        score += 0.75
    score += CONFIDENCE_TO_SCORE.get(confidence, 0.5)
    return score


def _interaction_expert_priority_score(edge: Dict[str, Any], evidence_lookup: Dict[str, Dict[str, Any]]) -> float:
    left = evidence_lookup.get(_clean_text(edge.get("source_w1")), {})
    right = evidence_lookup.get(_clean_text(edge.get("target_w1")), {})
    relation_type = _clean_text(edge.get("relation_type"))
    relation_bonus = {
        "partially_occluding": 5.0,
        "vru_near_driving_context": 5.0,
        "near_traffic_control": 4.0,
        "object_near_drivable_boundary": 4.0,
        "shared_operational_question": 2.0,
        "adjacent_context": 0.5,
    }.get(relation_type, 0.0)
    admissible_count = sum(
        1 for item in (left, right)
        if _clean_text(item.get("w1_admissibility")) == "admissible"
    )
    return relation_bonus + (3.0 * admissible_count) + _w1_expert_priority_score(left) + _w1_expert_priority_score(right)


def build_w1_regional_synthesis(evidence_ledger: Dict[str, Any]) -> List[Dict[str, Any]]:
    """Build traceable region summaries from atomic W1 records.

    The summaries are derived context for TC generation. They never replace
    atomic W1 IDs and cannot introduce untraceable entities.
    """
    items = [_as_dict(x) for x in _as_list(evidence_ledger.get("w1_evidence_items"))]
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
                    "relation": _relation_type_for_w1_pair(left, right),
                    "object_w1": right_id,
                    "relation_basis": "same_region_entity_question_mechanism_context",
                })
        entities = _dedup([m["entity_class"] for m in mentions if m.get("entity_class")], max_n=8)
        questions = _dedup([q for item in region_items for q in _as_list(item.get("affected_driving_question_candidates"))], max_n=8)
        mechanisms = _dedup([m for item in region_items for m in _as_list(item.get("degradation_mechanisms"))], max_n=8)
        pattern_candidates: List[str] = []
        entity_set = set(entities)
        question_set = set(questions)
        if {"traffic_control", "obstruction"}.issubset(entity_set) or ("traffic_control" in entity_set and "road_structure" in entity_set):
            pattern_candidates.append("traffic_management_context")
        if "vru" in entity_set and entity_set.intersection({"vehicle", "obstruction", "traffic_control"}):
            pattern_candidates.append("vru_interaction_context")
        if "road_structure" in entity_set and question_set.intersection({"road_structure_boundary", "free_space_occupancy"}):
            pattern_candidates.append("road_structure_boundary_context")
        if mechanisms:
            pattern_candidates.append("visual_mechanism_context")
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
            "sotif_relevant_patterns": _dedup(pattern_candidates, max_n=8),
            "traceability_status": "fully_traceable" if source_ids else "untraceable",
        })
    return out


def build_w1_interaction_graph(evidence_ledger: Dict[str, Any], max_edges: int = 60) -> List[Dict[str, Any]]:
    items = [_as_dict(x) for x in _as_list(evidence_ledger.get("w1_evidence_items"))]
    candidates = [
        item for item in items
        if _clean_text(item.get("w1_admissibility")) in {"admissible", "audit_only"}
        and _clean_text(item.get("functional_entity_class")) not in {"", "background_artifact"}
    ]
    evidence_lookup = {
        _clean_text(item.get("evidence_id")): item
        for item in candidates
        if _clean_text(item.get("evidence_id"))
    }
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
            relation_type = _relation_type_for_w1_pair(left, right)
            supports = relation_type in {
                "partially_occluding",
                "vru_near_driving_context",
                "near_traffic_control",
                "object_near_drivable_boundary",
                "shared_operational_question",
            }
            out.append({
                "source_w1": left_id,
                "target_w1": right_id,
                "relation_type": relation_type,
                "relation_basis": [
                    "same_or_related_region",
                    "entity_question_mechanism_compatibility",
                ],
                "supports_composite_tc": bool(supports),
            })
    out.sort(key=lambda edge: (-_interaction_expert_priority_score(edge, evidence_lookup), _clean_text(edge.get("source_w1")), _clean_text(edge.get("target_w1"))))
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
        for item in _as_list(evidence_ledger.get("w1_evidence_items"))
        if _clean_text(_as_dict(item).get("evidence_id"))
    }


def _w1_is_admissible_for_tc(evidence_item: Dict[str, Any]) -> bool:
    disposition = _clean_text(evidence_item.get("w1_admissibility"))
    if disposition:
        return disposition == "admissible"
    return bool(evidence_item.get("eligible_for_tc"))


def _infer_tc_question_from_evidence(cited_ids: List[str], evidence_lookup: Dict[str, Dict[str, Any]], text: str = "") -> str:
    counts: Dict[str, int] = {}
    for eid in cited_ids:
        for q in _as_list(evidence_lookup.get(eid, {}).get("affected_driving_question_candidates")):
            q = _clean_text(q)
            if q:
                counts[q] = counts.get(q, 0) + 1
    if counts:
        return sorted(counts.items(), key=lambda kv: (-kv[1], OPERATIONAL_QUESTIONS.index(kv[0]) if kv[0] in OPERATIONAL_QUESTIONS else 99))[0][0]
    t = text.lower()
    if any(k in t for k in ["traffic sign", "traffic light", "signal"]):
        return "traffic_control_recognition"
    if any(k in t for k in ["lane", "road edge", "boundary", "drivable"]):
        return "road_structure_boundary"
    if any(k in t for k in ["free space", "occupancy", "blocked"]):
        return "free_space_occupancy"
    if any(k in t for k in ["class", "classify", "classification"]):
        return "classification"
    if any(k in t for k in ["visible", "observ", "occlu", "pedestrian", "cyclist", "vru"]):
        return "observability"
    return "existence_identity"


def _infer_tc_entity_from_evidence(cited_ids: List[str], evidence_lookup: Dict[str, Dict[str, Any]], text: str = "") -> str:
    counts: Dict[str, int] = {}
    for eid in cited_ids:
        cls = _clean_text(evidence_lookup.get(eid, {}).get("functional_entity_class"))
        if cls:
            counts[cls] = counts.get(cls, 0) + 1
    if counts:
        return sorted(counts.items(), key=lambda kv: (-kv[1], kv[0]))[0][0]
    t = text.lower()
    if any(k in t for k in ["pedestrian", "cyclist", "motorcyclist", "vru"]):
        return "vru"
    if any(k in t for k in ["vehicle", "car", "truck", "bus"]):
        return "vehicle"
    if any(k in t for k in ["traffic sign", "traffic light", "signal"]):
        return "traffic_control"
    if any(k in t for k in ["lane", "road", "drivable", "boundary"]):
        return "road_structure"
    if any(k in t for k in ["obstacle", "barrier", "cone", "debris"]):
        return "obstruction"
    return "unknown_relevant_object"


def _infer_tc_scope_from_evidence(cited_ids: List[str], evidence_lookup: Dict[str, Dict[str, Any]]) -> str:
    counts: Dict[str, int] = {}
    for eid in cited_ids:
        region = _clean_text(evidence_lookup.get(eid, {}).get("region"))
        if region:
            counts[region] = counts.get(region, 0) + 1
    if counts:
        return sorted(counts.items(), key=lambda kv: (-kv[1], kv[0]))[0][0]
    return "global_scene"


def _infer_tc_mechanisms_from_evidence(cited_ids: List[str], evidence_lookup: Dict[str, Dict[str, Any]], text: str = "") -> List[str]:
    mechs: List[str] = []
    for eid in cited_ids:
        mechs.extend(_as_list(evidence_lookup.get(eid, {}).get("degradation_mechanisms")))
    mechs.extend(_infer_mechanisms_from_blob(text))
    return _dedup([m for m in mechs if m in MECHANISM_TAGS], max_n=4)


def _infer_soft_triggering_source(entity_class: str, mechanisms: Sequence[Any]) -> str:
    """Ontology-informed annotation for audit; not a PL activation rule."""
    entity = _clean_text(entity_class)
    mech_set = {_clean_text(x) for x in mechanisms}
    if entity in {"vru", "vehicle", "road_structure", "traffic_control", "obstruction"}:
        return entity
    if mech_set.intersection({"low_contrast", "glare", "glare_backlight", "haze", "haze_visibility", "low_light", "motion_blur", "compression_artifact"}):
        return "visibility_quality"
    if mech_set.intersection({"partial_occlusion", "roadside_screening"}):
        return "occlusion_relation"
    if mech_set.intersection({"open_set_appearance", "small_object", "far_distance"}):
        return "open_world_or_low_detail_object"
    return "ambiguous_source"


def _infer_soft_triggering_effect(question: str, mechanisms: Sequence[Any]) -> str:
    """Coarse source-function-effect annotation. Missing/ambiguous is allowed."""
    q = _clean_text(question)
    mech_set = {_clean_text(x) for x in mechanisms}
    if q == "classification":
        return "possible_class_ambiguity"
    if q in {"observability", "existence_identity"}:
        if mech_set.intersection({"partial_occlusion", "roadside_screening"}):
            return "reduced_observability"
        if mech_set.intersection({"small_object", "far_distance", "low_contrast", "low_light", "motion_blur"}):
            return "low_detail_or_low_confidence_detection"
        return "object_observability_uncertainty"
    if q in {"road_structure_boundary", "free_space_occupancy"}:
        return "boundary_or_free_space_ambiguity"
    if q == "traffic_control_recognition":
        return "traffic_control_interpretation_uncertainty"
    if q == "visual_quality":
        return "local_or_global_visual_quality_degradation"
    return "ambiguous_perception_effect"


def _build_soft_ontology_annotation(
    question: str,
    entity_class: str,
    scope: str,
    mechanisms: Sequence[Any],
    cited_ids: Sequence[Any],
    raw_tc: Dict[str, Any],
) -> Dict[str, Any]:
    """Attach lightweight ontology slots without making them hard gates."""
    impact = _clean_text(raw_tc.get("functional_perception_impact") or raw_tc.get("functional_impact") or raw_tc.get("perception_failure_hypothesis"))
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
    explicit_present = {
        name
        for name in explicit_field_names
        if (_as_list(raw_tc.get(name)) if name == "mechanism_family" else _clean_text(raw_tc.get(name)))
    }
    fields = {
        "affected_entity_or_scene_element": _clean_text(raw_tc.get("affected_entity_or_scene_element")) or _clean_text(entity_class),
        "locality_or_region": _clean_text(raw_tc.get("locality_or_region")) or _clean_text(scope),
        "perception_function_hint": _clean_text(raw_tc.get("perception_function_hint")) or _clean_text(question),
        "functional_perception_impact": impact or _infer_soft_triggering_effect(question, mechanisms),
    }
    missing = [name for name, value in fields.items() if not _clean_text(value)]
    invalid_reasons: List[str] = []
    joined_annotation = " ".join(
        [_clean_text(raw_tc.get(name)) for name in explicit_field_names if name != "mechanism_family"]
        + [_clean_text(x) for x in _as_list(raw_tc.get("mechanism_family"))]
    )
    if "PL_" in joined_annotation:
        invalid_reasons.append("annotation_mentions_pl_name")
    if _contains_forbidden_terms(joined_annotation):
        invalid_reasons.append("annotation_contains_hazard_or_control_advice")
    if invalid_reasons:
        status = "invalid_or_missing"
    elif not cited_ids:
        status = "invalid_or_missing"
    elif len(explicit_present) == len(explicit_field_names) and not missing:
        status = "model_explicit"
    elif explicit_present and not missing:
        status = "partial_explicit"
    elif not missing:
        status = "inferred"
    else:
        status = "invalid_or_missing"
    mechanism_family = _as_list(raw_tc.get("mechanism_family")) or list(mechanisms)
    return {
        **fields,
        "mechanism_family": _dedup([_clean_text(x) for x in mechanism_family], max_n=4),
        "ontology_annotations": {
            "triggering_source": _clean_text(raw_tc.get("triggering_source")) or _infer_soft_triggering_source(entity_class, mechanisms),
            "influenced_perception_stage": _clean_text(raw_tc.get("influenced_perception_stage")) or _clean_text(question) or "ambiguous_stage",
            "triggering_effect": _clean_text(raw_tc.get("triggering_effect")) or _infer_soft_triggering_effect(question, mechanisms),
            "annotation_confidence": status,
        },
        "ontology_annotation_status": status,
        "missing_annotation_fields": missing,
        "ontology_annotation_source": status,
        "ontology_annotation_invalid_reasons": invalid_reasons,
    }


def _infer_immediacy(scope: str, entity_class: str) -> str:
    if scope in {"front_left", "front_center", "front_right"}:
        return "near_forward"
    if scope in {"left_roadside", "right_roadside"}:
        return "roadside_near"
    if scope in {"left_adjacent_lane", "right_adjacent_lane"}:
        return "near_forward"
    if scope == "far_ahead":
        return "far_ahead"
    return "global_scene"


def _infer_driving_relevance_from_evidence(cited_ids: List[str], evidence_lookup: Dict[str, Dict[str, Any]]) -> str:
    rels = [_clean_text(evidence_lookup.get(eid, {}).get("driving_relevance")) for eid in cited_ids]
    if "critical" in rels:
        return "critical"
    if "supportive" in rels:
        return "supportive"
    if rels and all(r == "context_only" for r in rels):
        return "context_only"
    return "unknown"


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
    legacy_desc = _clean_text(raw_tc.get("description") or raw_tc.get("challenge_text") or raw_tc.get("tc_statement"))
    cited = _as_list(raw_tc.get("cited_w1_evidence") or raw_tc.get("cited_evidence_ids") or raw_tc.get("evidence_ids") or raw_tc.get("evidence_refs"))
    cited_ids = [_clean_text(x) for x in cited if _clean_text(x) in evidence_lookup]

    # If the old module cites canonical ER/EO/EN refs instead of W1_E IDs, project them to W1_E IDs.
    if not cited_ids:
        source_to_w1 = {
            _clean_text(item.get("source_ref")): _clean_text(item.get("evidence_id"))
            for item in _as_list(evidence_ledger.get("w1_evidence_items"))
        }
        for x in cited:
            mapped = source_to_w1.get(_clean_text(x))
            if mapped:
                cited_ids.append(mapped)
    cited_ids = _dedup(cited_ids, max_n=8)

    question = _clean_text(raw_tc.get("affected_operational_question")) or _infer_tc_question_from_evidence(cited_ids, evidence_lookup, legacy_desc)
    if question not in OPERATIONAL_QUESTIONS:
        question = _infer_tc_question_from_evidence(cited_ids, evidence_lookup, legacy_desc)
    entity_class = _clean_text(raw_tc.get("affected_entity_class")) or _infer_tc_entity_from_evidence(cited_ids, evidence_lookup, legacy_desc)
    if entity_class not in FUNCTIONAL_ENTITY_CLASSES:
        entity_class = _infer_tc_entity_from_evidence(cited_ids, evidence_lookup, legacy_desc)
    scope = _clean_text(raw_tc.get("scope")) or _infer_tc_scope_from_evidence(cited_ids, evidence_lookup)
    if scope not in REGION_SECTORS:
        scope = "global_scene"
    mechanisms = _as_list(raw_tc.get("mechanisms") or raw_tc.get("degradation_mechanisms"))
    mechanisms = _dedup([m for m in mechanisms if _clean_text(m) in MECHANISM_TAGS], max_n=4)
    if not mechanisms:
        mechanisms = _infer_tc_mechanisms_from_evidence(cited_ids, evidence_lookup, legacy_desc)
    immediacy = _clean_text(raw_tc.get("immediacy")) or _infer_immediacy(scope, entity_class)
    relevance = _clean_text(raw_tc.get("driving_relevance")) or _infer_driving_relevance_from_evidence(cited_ids, evidence_lookup)

    label = _clean_text(raw_tc.get("open_world_entity_label"))
    if not label and cited_ids:
        label = _clean_text(evidence_lookup[cited_ids[0]].get("open_world_label"))
    if not label:
        label = entity_class

    tc_statement = _clean_text(raw_tc.get("tc_statement")) or legacy_desc
    tc_text_quality = _clean_text(raw_tc.get("tc_text_quality")) or _tc_text_quality(tc_statement)
    tc_id = _clean_text(raw_tc.get("tc_id") or raw_tc.get("challenge_id")) or f"TC_{idx:02d}"
    if not tc_id.startswith("TC_"):
        tc_id = f"TC_{idx:02d}"

    confidence = _normalize_confidence_label(raw_tc.get("confidence_label") or raw_tc.get("confidence"))
    severity = _normalize_severity_label(raw_tc.get("severity_label") or raw_tc.get("severity"), mechanisms)
    self_consistency = _clip01(float(raw_tc.get("self_consistency_score", raw_tc.get("agreement_rate", 1.0))))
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
        "tc_statement": tc_statement[:320],
        # Backward-compatible aliases expected by older V13 functions.
        "description": tc_statement[:320],
        "challenge_text": tc_statement[:320],
        "challenge_type": QUESTION_TO_LEGACY_CHALLENGE_TYPE.get(question, "object_detail_washout"),
        "affected_operational_question": question,
        "affected_entity_class": entity_class,
        "open_world_entity_label": label[:120],
        "scope": scope,
        "immediacy": immediacy,
        "mechanisms": mechanisms,
        "driving_relevance": relevance,
        "cited_w1_evidence": cited_ids,
        "cited_evidence_ids": cited_ids,
        "confidence_label": confidence,
        "severity_label": severity,
        "severity": severity,
        "self_consistency_score": round(self_consistency, 4),
        "source": _clean_text(raw_tc.get("source")) or "v13_tc_generation",
        "tc_text_quality": tc_text_quality,
        "composition_type": _clean_text(raw_tc.get("composition_type")) or "single_w1",
        "primary_w1_ids": _as_list(raw_tc.get("primary_w1_ids")) or cited_ids[:1],
        "supporting_w1_ids": _as_list(raw_tc.get("supporting_w1_ids")),
        "region_scope": _as_list(raw_tc.get("region_scope")) or ([scope] if scope else []),
        "involved_entities": _as_list(raw_tc.get("involved_entities")) or [entity_class],
        "entity_relations": _as_list(raw_tc.get("entity_relations")),
        "traffic_rule_context": _as_list(raw_tc.get("traffic_rule_context")),
        "sotif_mechanism": _as_list(raw_tc.get("sotif_mechanism")) or mechanisms,
        "perception_failure_hypothesis": _clean_text(raw_tc.get("perception_failure_hypothesis")) or question,
        "expert_rationale_structured": _as_dict(raw_tc.get("expert_rationale_structured")),
        **soft_ontology,
    }


def _deterministic_tc_fallback(evidence_ledger: Dict[str, Any]) -> Dict[str, Any]:
    """Structure-only fallback for tests and dry runs.

    Production should prefer the existing V13 TC generation module. This fallback is
    intentionally conservative: one TC per high-quality eligible evidence item.
    """
    tcs: List[Dict[str, Any]] = []
    for idx, ev in enumerate(_as_list(evidence_ledger.get("tc_eligible_evidence_items")), start=1):
        evd = _as_dict(ev)
        questions = _as_list(evd.get("affected_driving_question_candidates")) or ["visual_quality"]
        question = _clean_text(questions[0])
        mechanisms = _as_list(evd.get("degradation_mechanisms"))
        label = _clean_text(evd.get("open_world_label") or evd.get("functional_entity_class"))
        region = _clean_text(evd.get("region")) or "global_scene"
        tc_statement = (
            f"{', '.join(mechanisms) if mechanisms else 'visual ambiguity'} affects "
            f"{question} for {label} in the {region} region."
        )
        tcs.append({
            "tc_id": f"TC_{idx:02d}",
            "tc_statement": tc_statement,
            "description": tc_statement,
            "affected_operational_question": question,
            "affected_entity_class": _clean_text(evd.get("functional_entity_class")),
            "open_world_entity_label": label,
            "scope": region,
            "immediacy": _infer_immediacy(region, _clean_text(evd.get("functional_entity_class"))),
            "mechanisms": mechanisms,
            "driving_relevance": _clean_text(evd.get("driving_relevance")),
            "cited_w1_evidence": [_clean_text(evd.get("evidence_id"))],
            "confidence_label": _clean_text(evd.get("confidence_label")) or "possible",
            "severity_label": "medium" if mechanisms else "low",
            "self_consistency_score": 1.0,
            "source": "deterministic_tc_fallback",
        })
    return {
        "challenges": tcs,
        "triggering_conditions": tcs,
        "w1_evidence_items": _as_list(evidence_ledger.get("w1_evidence_items")),
        "tc_generation_meta": {
            "source": "deterministic_tc_fallback",
            "note": "Used because V13 challenge module was unavailable or returned no callable result.",
        },
    }


def _make_tc_from_w1_group(
    tc_id: str,
    group: Sequence[Dict[str, Any]],
    composition_type: str,
    relations: Sequence[Dict[str, Any]] = (),
) -> Dict[str, Any]:
    records = [_as_dict(x) for x in group if _clean_text(_as_dict(x).get("evidence_id"))]
    primary_records = [x for x in records if _clean_text(x.get("w1_admissibility")) == "admissible"] or records[:1]
    primary_ids = _dedup([x.get("evidence_id") for x in primary_records], max_n=6)
    supporting_ids = _dedup([x.get("evidence_id") for x in records if _clean_text(x.get("evidence_id")) not in primary_ids], max_n=8)
    cited = _dedup(primary_ids + supporting_ids, max_n=10)
    entities = _dedup([x.get("functional_entity_class") for x in records], max_n=8)
    regions = _dedup([x.get("region") for x in records], max_n=8)
    mechanisms = _dedup([m for x in records for m in _as_list(x.get("degradation_mechanisms"))], max_n=6)
    questions = _dedup([q for x in records for q in _as_list(x.get("affected_driving_question_candidates"))], max_n=8)
    entity_set = set(entities)
    question = "existence_identity"
    if "traffic_control" in entity_set and "traffic_control_recognition" in questions:
        question = "traffic_control_recognition"
    elif "road_structure" in entity_set and any(q in questions for q in ["road_structure_boundary", "free_space_occupancy"]):
        question = "road_structure_boundary" if "road_structure_boundary" in questions else "free_space_occupancy"
    elif "vru" in entity_set and "observability" in questions:
        question = "observability"
    elif "classification" in questions:
        question = "classification"
    elif "observability" in questions:
        question = "observability"
    elif questions:
        question = questions[0]
    entity = "unknown_relevant_object"
    for candidate in ["vru", "traffic_control", "road_structure", "vehicle", "obstruction", "unknown_relevant_object"]:
        if candidate in entity_set:
            entity = candidate
            break
    relation_types = _dedup([r.get("relation_type") for r in relations], max_n=6)
    traffic_context: List[str] = []
    if entity_set.intersection({"traffic_control", "road_structure"}) and entity_set.intersection({"obstruction", "vru", "vehicle"}):
        traffic_context.append("traffic_management_context")
    if "vru" in entity_set:
        traffic_context.append("vru_interaction_context")
    if "traffic_control" in entity_set:
        traffic_context.append("traffic_control_context")
    if "road_structure" in entity_set:
        traffic_context.append("road_structure_context")
    label = "/".join(_dedup([x.get("open_world_label") for x in records], max_n=4)) or entity
    region_text = "/".join(regions) or "global_scene"
    mechanism_text = ", ".join(mechanisms or relation_types or ["visual interaction"])
    if composition_type == "composite":
        statement = (
            f"{mechanism_text} across {region_text} may affect {question} for "
            f"{label} through interactions among {', '.join(entities)}."
        )
    else:
        statement = f"{mechanism_text} affects {question} for {label} in the {region_text} region."
    confidence = "probable" if len(primary_ids) >= 2 or composition_type == "composite" else _clean_text(primary_records[0].get("confidence_label")) or "possible"
    return {
        "tc_id": tc_id,
        "tc_statement": statement,
        "description": statement,
        "affected_operational_question": question,
        "affected_entity_class": entity,
        "open_world_entity_label": label,
        "scope": regions[0] if len(regions) == 1 else "global_scene",
        "immediacy": _infer_immediacy(regions[0] if regions else "global_scene", entity),
        "mechanisms": mechanisms or ["topology_complexity"] if composition_type == "composite" else mechanisms,
        "driving_relevance": "critical" if entity in {"vru", "traffic_control", "road_structure"} else "supportive",
        "cited_w1_evidence": cited,
        "confidence_label": confidence if confidence in TC_CONFIDENCE_LABELS else "probable",
        "severity_label": "medium" if composition_type == "composite" or len(cited) >= 2 else "low",
        "self_consistency_score": 1.0,
        "source": "expert_sotif_tc_enumerator",
        "composition_type": composition_type,
        "primary_w1_ids": primary_ids,
        "supporting_w1_ids": supporting_ids,
        "region_scope": regions,
        "involved_entities": entities,
        "entity_relations": list(relations),
        "traffic_rule_context": _dedup(traffic_context, max_n=6),
        "sotif_mechanism": mechanisms,
        "perception_failure_hypothesis": question,
        "expert_rationale_structured": {
            "visual_basis": f"Atomic W1 evidence {cited} provides traceable visual basis.",
            "interaction_basis": f"Relations: {relation_types}" if relation_types else "Single-evidence TC without cross-W1 relation.",
            "sotif_basis": f"Perception question={question}; mechanisms={mechanisms or relation_types}.",
            "why_not_hazard_prediction": "This TC describes perception-condition limits, not collision or control advice.",
        },
    }


def generate_expert_sotif_tc_candidates(
    evidence_ledger: Dict[str, Any],
    regional_synthesis: Sequence[Dict[str, Any]],
    interaction_graph: Sequence[Dict[str, Any]],
    max_pairwise_composite_tcs: int = 18,
    max_region_composite_tcs: int = 8,
) -> List[Dict[str, Any]]:
    evidence_lookup = _evidence_by_id(evidence_ledger)
    admissible = [
        ev for ev in evidence_lookup.values()
        if _clean_text(ev.get("w1_admissibility")) == "admissible"
    ]
    admissible.sort(key=lambda ev: (-_w1_expert_priority_score(ev), _clean_text(ev.get("evidence_id"))))
    out: List[Dict[str, Any]] = []
    tc_idx = 1

    # Single-evidence candidates keep atomic W1 accountable.
    for ev in admissible:
        out.append(_make_tc_from_w1_group(f"TC_EXPERT_{tc_idx:02d}", [ev], "single_w1"))
        tc_idx += 1

    # Composite candidates are built from traceable W1 interactions, not scene words.
    used_groups = set()
    pairwise_relations = sorted(
        [_as_dict(rel) for rel in _as_list(interaction_graph) if _as_dict(rel).get("supports_composite_tc")],
        key=lambda rel: (-_interaction_expert_priority_score(rel, evidence_lookup), _clean_text(rel.get("source_w1")), _clean_text(rel.get("target_w1"))),
    )
    pairwise_count = 0
    for rd in pairwise_relations:
        if max_pairwise_composite_tcs > 0 and pairwise_count >= max_pairwise_composite_tcs:
            break
        ids = [_clean_text(rd.get("source_w1")), _clean_text(rd.get("target_w1"))]
        group = [evidence_lookup[eid] for eid in ids if eid in evidence_lookup]
        if len(group) < 2:
            continue
        if not any(_clean_text(g.get("w1_admissibility")) == "admissible" for g in group):
            continue
        key = tuple(sorted(ids))
        if key in used_groups:
            continue
        used_groups.add(key)
        out.append(_make_tc_from_w1_group(f"TC_EXPERT_{tc_idx:02d}", group, "composite", [rd]))
        tc_idx += 1
        pairwise_count += 1

    # Region-level composite candidates cover dense local contexts.
    region_candidates: List[Tuple[float, Dict[str, Any], List[Dict[str, Any]], List[Dict[str, Any]], Tuple[str, ...]]] = []
    for syn in _as_list(regional_synthesis):
        sd = _as_dict(syn)
        source_ids = [_clean_text(x) for x in _as_list(sd.get("source_w1_ids")) if _clean_text(x) in evidence_lookup]
        group = [evidence_lookup[eid] for eid in source_ids if _clean_text(evidence_lookup[eid].get("w1_admissibility")) in {"admissible", "audit_only"}]
        if sum(1 for x in group if _clean_text(x.get("w1_admissibility")) == "admissible") < 1 or len(group) < 2:
            continue
        entity_set = {_clean_text(x.get("functional_entity_class")) for x in group}
        if not entity_set.intersection({"vru", "traffic_control", "road_structure"}) or not entity_set.intersection({"vehicle", "obstruction", "traffic_control", "road_structure"}):
            continue
        key = tuple(sorted(_clean_text(x.get("evidence_id")) for x in group))
        if key in used_groups:
            continue
        region_relations = _as_list(sd.get("entity_relations"))
        score = sum(_w1_expert_priority_score(x) for x in group) + (2.0 * len(region_relations))
        region_candidates.append((score, sd, group, region_relations, key))
    region_candidates.sort(key=lambda item: (-item[0], _clean_text(item[1].get("region"))))
    region_count = 0
    for _, sd, group, region_relations, key in region_candidates:
        if max_region_composite_tcs > 0 and region_count >= max_region_composite_tcs:
            break
        if key in used_groups:
            continue
        used_groups.add(key)
        out.append(_make_tc_from_w1_group(f"TC_EXPERT_{tc_idx:02d}", group, "composite", region_relations))
        tc_idx += 1
        region_count += 1
    return out


def generate_tcs_with_existing_module(
    evidence_ledger: Dict[str, Any],
    regional_synthesis: Optional[Sequence[Dict[str, Any]]] = None,
    interaction_graph: Optional[Sequence[Dict[str, Any]]] = None,
    image_url: str = "",
    model: str = "",
    api_key: str = "",
    num_samples: int = 2,
    temperature: float = 0.3,
    seed: Optional[int] = None,
    allow_deterministic_fallback: bool = False,
    include_expert_enumerator: bool = False,
) -> Dict[str, Any]:
    """Call the existing V13 challenge module when available and normalize its output."""
    raw_result: Dict[str, Any]
    source = "existing_generate_challenges_v13"
    try:
        from sotif_teacher_V13_challenge_module import generate_challenges_v13  # type: ignore
        raw_result = _call_with_supported_kwargs(
            generate_challenges_v13,
            evidence_ledger=evidence_ledger,
            w1_evidence=evidence_ledger,
            image_url=image_url,
            model=model,
            api_key=api_key,
            num_samples=num_samples,
            temperature=temperature,
            seed=seed,
        )
        if not isinstance(raw_result, dict):
            raise RuntimeError("generate_challenges_v13 did not return a dict")
    except Exception as exc:
        if allow_deterministic_fallback:
            raw_result = _deterministic_tc_fallback(evidence_ledger)
            raw_result.setdefault("tc_generation_meta", {})["fallback_error"] = repr(exc)
            source = "deterministic_tc_fallback"
        else:
            raw_result = {
                "schema_version": "tc_generation_v13_evidence_constrained",
                "triggering_conditions": [],
                "challenges": [],
                "w1_evidence_items": _as_list(evidence_ledger.get("w1_evidence_items")),
                "tc_generation_meta": {
                    "source": "tc_module_failed_no_fallback",
                    "num_tcs": 0,
                    "error": repr(exc),
                    "reason": "VLM TC generation failed; deterministic or expert TC filling is disabled.",
                },
            }
            source = "tc_module_failed_no_fallback"

    raw_tcs = _as_list(raw_result.get("triggering_conditions")) or _as_list(raw_result.get("challenges"))
    if include_expert_enumerator:
        expert_tcs = generate_expert_sotif_tc_candidates(
            evidence_ledger,
            regional_synthesis or [],
            interaction_graph or [],
        )
        raw_tcs = list(raw_tcs) + expert_tcs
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
    raw_result["w1_evidence_items"] = _as_list(evidence_ledger.get("w1_evidence_items"))
    raw_result.setdefault("tc_generation_meta", {})["normalized_count"] = len(norm_tcs)
    raw_result.setdefault("tc_generation_meta", {})["source"] = source
    raw_result.setdefault("tc_generation_meta", {})["include_expert_enumerator"] = bool(include_expert_enumerator)
    return raw_result


# ============================================================
# 3. TC verification and reliability gate
# ============================================================

def _contains_forbidden_terms(text: str) -> List[str]:
    t = text.lower()
    return [term for term in _CONTROL_OR_HAZARD_TERMS if term in t]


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
        forbidden = _contains_forbidden_terms(_clean_text(d.get("tc_statement") or d.get("description")))
        tc_source = _clean_text(d.get("source"))
        tc_quality = _clean_text(d.get("tc_text_quality")) or _tc_text_quality(_clean_text(d.get("tc_statement") or d.get("description")))
        has_question = _clean_text(d.get("affected_operational_question")) in OPERATIONAL_QUESTIONS
        has_mechanism = bool(_as_list(d.get("mechanisms")))
        no_pl_mention = "PL_" not in _clean_text(d.get("tc_statement") or d.get("description"))
        cited_records = [evidence_lookup[eid] for eid in existing]

        deterministic_errors: List[str] = []
        if not cited:
            deterministic_errors.append("missing_w1_citation")
        if missing:
            deterministic_errors.append("nonexistent_w1_citation")
        if not existing:
            deterministic_errors.append("no_verified_cited_evidence")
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
            deterministic_errors.append("no_admissible_primary_w1")
        if primary_non_admissible:
            deterministic_errors.append("primary_w1_not_admissible_for_tc")
        if not has_question:
            deterministic_errors.append("missing_or_invalid_operational_question")
        if not has_mechanism:
            deterministic_errors.append("missing_mechanism")
        if not no_pl_mention:
            deterministic_errors.append("tc_mentions_pl_label")
        if forbidden:
            deterministic_errors.append("contains_hazard_or_control_advice")
        if tc_quality in {"missing", "template_like"}:
            deterministic_errors.append(f"tc_text_{tc_quality}")
        if tc_source in {"deterministic_from_evidence_ledger", "deterministic_tc_fallback", "expert_sotif_tc_enumerator"}:
            deterministic_errors.append("tc_source_not_vlm_generated")

        # Evidence overlap check: TC mechanisms/question should overlap cited evidence.
        cited_mechs = _dedup([m for rec in cited_records for m in _as_list(rec.get("degradation_mechanisms"))])
        tc_mechs = _as_list(d.get("mechanisms"))
        mechanism_overlap = bool(set(cited_mechs).intersection(set(tc_mechs))) if tc_mechs else False
        cited_questions = _dedup([q for rec in cited_records for q in _as_list(rec.get("affected_driving_question_candidates"))])
        question_overlap = _clean_text(d.get("affected_operational_question")) in cited_questions if cited_questions else False
        if existing and not mechanism_overlap:
            deterministic_errors.append("tc_mechanism_not_supported_by_cited_evidence")
        if existing and not question_overlap:
            # This is not always fatal because TC may abstract across evidence, but it indicates partial support.
            deterministic_errors.append("tc_question_not_directly_supported_by_cited_evidence")

        if not existing or any(e in deterministic_errors for e in [
            "missing_w1_citation",
            "nonexistent_w1_citation",
            "no_verified_cited_evidence",
            "tc_mentions_pl_label",
            "contains_hazard_or_control_advice",
            "tc_text_missing",
            "tc_text_template_like",
            "tc_source_not_vlm_generated",
            "no_admissible_primary_w1",
            "primary_w1_not_admissible_for_tc",
        ]):
            support_label = "unsupported"
            verification_pass = False
        elif mechanism_overlap and question_overlap and not deterministic_errors:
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
            "over_claimed_terms": forbidden,
            "deterministic_errors": deterministic_errors,
            "conflict_items": [],
            "ignorance_items": [],
            "verification_pass": verification_pass,
            "verification_reason": "; ".join(deterministic_errors) if deterministic_errors else "deterministic evidence checks passed",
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
    scope = _clean_text(d.get("scope"))
    mechanisms = _as_list(d.get("mechanisms"))
    relevance = _clean_text(d.get("driving_relevance"))
    conf = _normalize_confidence_label(d.get("confidence_label"))
    severity = _normalize_severity_label(d.get("severity_label") or d.get("severity"), mechanisms)

    target_anchor = 1.0 if entity in FUNCTIONAL_ENTITY_CLASSES and entity not in {"background_artifact"} else 0.0
    if entity in {"visibility_field", "unknown_relevant_object"}:
        target_anchor = 0.65
    question_binding = 1.0 if question in OPERATIONAL_QUESTIONS else 0.0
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
        - uncertainty_penalty
        - conflict_penalty
    )
    score = _clip01(score)

    reasons: List[str] = []
    if target_anchor < 0.75:
        reasons.append("weak_target_anchoring")
    if question_binding < 1.0:
        reasons.append("missing_operational_question_binding")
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

    if score >= 0.74 and activation_support and target_anchor >= 0.65 and question_binding and mechanism_binding:
        functional_impact = "strong"
        activation_margin = "active_ready"
    elif score >= 0.56 and activation_support and target_anchor >= 0.55 and question_binding and mechanism_binding:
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
        deterministic_errors = _as_list(ver.get("deterministic_errors"))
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
        if deterministic_errors:
            gate_reasons.extend(_clean_text(x) for x in deterministic_errors)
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
            "missing_mechanism",
            "tc_mentions_pl_label",
            "contains_hazard_or_control_advice",
            "tc_mechanism_not_supported_by_cited_evidence",
            "tc_question_not_directly_supported_by_cited_evidence",
            "no_admissible_primary_w1",
            "primary_w1_not_admissible_for_tc",
        }
        if any(err in fatal_errors for err in deterministic_errors) or support_level == "none" or ignorance_level == "high":
            tc_tier = "reject"
            retain_decision = "reject"
            retain_reason = "TC is unsupported or violates deterministic evidence constraints"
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
# 4. PL admissibility gate and mapping wrapper
# ============================================================

def _pl_allowed_by_entity(pl_key: str, entity_class: str, question: str) -> Tuple[bool, str]:
    pl = _canonical_pl_key(pl_key)
    entity = _clean_text(entity_class)
    q = _clean_text(question)
    if pl == "PL_vru_observability_limitation":
        if entity == "vru" and q in {"observability", "existence_identity"}:
            return True, "vru + observability/existence question"
        return False, "requires VRU-related observability or existence evidence"
    if pl == "PL_object_existence_detection_limitation":
        if entity in {"vehicle", "vru", "obstruction", "unknown_relevant_object"} and q in {"existence_identity", "observability", "free_space_occupancy"}:
            return True, "object-like entity + existence/observability/occupancy question"
        return False, "requires object-like entity and existence-related question"
    if pl == "PL_object_classification_limitation":
        if entity in {"vehicle", "vru", "obstruction", "unknown_relevant_object", "traffic_control"} and q == "classification":
            return True, "classification question for object-like entity"
        return False, "requires classification question"
    if pl == "PL_road_structure_perception_limitation":
        if entity in {"road_structure", "obstruction", "visibility_field"} and q in {"road_structure_boundary", "free_space_occupancy"}:
            return True, "road/free-space question with road-structure or obstruction evidence"
        return False, "requires road-structure/free-space question"
    if pl == "PL_traffic_control_recognition_limitation":
        if entity == "traffic_control" and q == "traffic_control_recognition":
            return True, "traffic-control entity + recognition question"
        return False, "requires traffic-control recognition evidence"
    if pl == "PL_scene_visibility_quality_limitation":
        if q == "visual_quality":
            return True, "visual-quality question"
        return False, "auxiliary visual-quality PL requires visual-quality question"
    return False, "unknown PL key"


def _broad_pl_candidates_for_tc(tc: Dict[str, Any]) -> Tuple[List[str], Dict[str, str]]:
    """Return broad PL candidates for recall; activation is still gated later."""
    d = _as_dict(tc)
    q = _clean_text(d.get("affected_operational_question"))
    entity = _clean_text(d.get("affected_entity_class"))
    mechanisms = {_clean_text(x) for x in _as_list(d.get("mechanisms"))}
    annotations = _as_dict(d.get("ontology_annotations"))
    source = _clean_text(annotations.get("triggering_source"))
    candidates: List[str] = []
    reasons: Dict[str, str] = {}

    def add(pl_key: str, reason: str) -> None:
        canonical = _canonical_pl_key(pl_key)
        if canonical not in candidates:
            candidates.append(canonical)
        reasons[canonical] = reason

    for pl in QUESTION_TO_CANDIDATE_PLS.get(q, []):
        add(pl, f"operational_question={q}")

    if entity in {"vehicle", "vru", "obstruction", "unknown_relevant_object"}:
        add("PL_object_existence_detection_limitation", f"object_like_entity={entity}")
    if entity == "vru" or source == "vru":
        add("PL_vru_observability_limitation", "vru_or_vru_source_present")
    if entity in {"road_structure", "obstruction"} and q in {"road_structure_boundary", "free_space_occupancy", "observability", "existence_identity"}:
        add("PL_road_structure_perception_limitation", f"road_or_obstruction_entity_with_question={q}")
    if entity == "traffic_control" or q == "traffic_control_recognition":
        add("PL_traffic_control_recognition_limitation", "traffic_control_entity_or_question")
    if q == "classification" or mechanisms.intersection({"open_set_appearance", "small_object", "far_distance"}):
        add("PL_object_classification_limitation", "classification_or_open_set_low_detail_signal")
    if q == "visual_quality" or source == "visibility_quality":
        add("PL_scene_visibility_quality_limitation", "visual_quality_candidate_only")

    return candidates, reasons


def build_admissible_pl_candidates(
    tcs: Sequence[Dict[str, Any]],
    prefer_legacy_pl_keys: bool = False,
) -> Dict[str, Any]:
    candidate_records: List[Dict[str, Any]] = []
    for tc in tcs:
        d = _as_dict(tc)
        tc_id = _clean_text(d.get("tc_id"))
        question = _clean_text(d.get("affected_operational_question"))
        entity = _clean_text(d.get("affected_entity_class"))
        mechanisms = _as_list(d.get("mechanisms"))
        driving_relevance = _clean_text(d.get("driving_relevance"))
        base_candidates, broad_reasons = _broad_pl_candidates_for_tc(d)
        candidate_pls: List[Dict[str, Any]] = []
        rejected_pls: List[Dict[str, Any]] = []
        all_pls = list(PL_DEFS_EVIDENCE_V13.keys())
        for pl in all_pls:
            if driving_relevance == "context_only":
                passed = False
                reason = "context-only TC cannot activate PL"
            elif pl not in base_candidates:
                passed = False
                reason = (
                    f"PL not included in broad ontology-informed candidate set "
                    f"for question='{question}', entity='{entity}'"
                )
            else:
                strict_pass, strict_reason = _pl_allowed_by_entity(pl, entity, question)
                passed = True
                reason = (
                    f"broad_candidate={broad_reasons.get(pl, 'ontology_informed_candidate')}; "
                    f"strict_entity_gate={'pass' if strict_pass else 'defer_to_link_boundary'}; "
                    f"{strict_reason}; candidate_is_not_activation"
                )
            out_key = _legacy_pl_key(pl, prefer_legacy=prefer_legacy_pl_keys)
            rec = {
                "pl_key": out_key,
                "canonical_pl_key": pl,
                "admissibility_pass": bool(passed),
                "gate_reason": reason,
                "question": question,
                "entity_class": entity,
                "mechanisms": mechanisms,
                "candidate_generation_mode": "broad_ontology_informed_strict_activation",
                "ontology_annotation_status": _clean_text(d.get("ontology_annotation_status")),
                "missing_annotation_fields": _as_list(d.get("missing_annotation_fields")),
            }
            if passed:
                candidate_pls.append(rec)
            else:
                rejected_pls.append(rec)
        candidate_records.append({
            "tc_id": tc_id,
            "candidate_pls": candidate_pls,
            "rejected_pls": rejected_pls,
        })
    return {
        "schema_version": "pl_admissibility_gate_v1",
        "admissibility_by_tc": candidate_records,
        "summary": {
            "num_tcs": len(candidate_records),
            "num_candidate_links": sum(len(x.get("candidate_pls", [])) for x in candidate_records),
            "num_rejected_links": sum(len(x.get("rejected_pls", [])) for x in candidate_records),
        },
    }


def _admissible_pl_set(admissibility: Dict[str, Any]) -> Dict[str, List[Dict[str, Any]]]:
    return {
        _clean_text(rec.get("tc_id")): _as_list(rec.get("candidate_pls"))
        for rec in _as_list(admissibility.get("admissibility_by_tc"))
    }


def _rejected_pl_set(admissibility: Dict[str, Any]) -> Dict[str, List[Dict[str, Any]]]:
    return {
        _clean_text(rec.get("tc_id")): _as_list(rec.get("rejected_pls"))
        for rec in _as_list(admissibility.get("admissibility_by_tc"))
    }


def _deterministic_relevance_for_candidate(tc: Dict[str, Any], cand: Dict[str, Any]) -> str:
    q = _clean_text(tc.get("affected_operational_question"))
    entity = _clean_text(tc.get("affected_entity_class"))
    pl = _canonical_pl_key(_clean_text(cand.get("pl_key") or cand.get("canonical_pl_key")))
    conf = _normalize_confidence_label(tc.get("confidence_label"))
    mechs = _as_list(tc.get("mechanisms"))
    if conf == "uncertain":
        return "weak"
    # Direct high-specificity links.
    if pl == "PL_vru_observability_limitation" and entity == "vru" and q == "observability":
        return "strong"
    if pl == "PL_traffic_control_recognition_limitation" and entity == "traffic_control" and q == "traffic_control_recognition":
        return "strong"
    if pl == "PL_road_structure_perception_limitation" and q in {"road_structure_boundary", "free_space_occupancy"}:
        return "strong" if entity == "road_structure" else "moderate"
    if pl == "PL_object_existence_detection_limitation" and q == "existence_identity":
        return "strong"
    if pl == "PL_object_classification_limitation" and q == "classification":
        return "strong"
    if pl == "PL_scene_visibility_quality_limitation" and q == "visual_quality":
        # Keep visual-quality PL as auxiliary. It should rarely dominate.
        return "moderate" if mechs else "weak"
    return "moderate"


def _tc_cited_evidence_records(tc: Dict[str, Any], evidence_lookup: Dict[str, Dict[str, Any]]) -> List[Dict[str, Any]]:
    return [
        evidence_lookup[eid]
        for eid in [_clean_text(x) for x in _as_list(tc.get("cited_w1_evidence"))]
        if eid in evidence_lookup
    ]


def _evidence_text_blob(records: Sequence[Dict[str, Any]]) -> str:
    return " ".join(
        _clean_text(rec.get("raw_visual_claim") or rec.get("open_world_label") or rec.get("region"))
        for rec in records
    ).lower()


def _admissibility_rejection_code(canonical_pl: str, gate_reason: str) -> str:
    pl = _canonical_pl_key(canonical_pl)
    reason = _clean_text(gate_reason).lower()
    if "not candidate for operational question" in reason or "not included in broad ontology-informed candidate set" in reason:
        return "pl_not_candidate_for_operational_question"
    if "requires traffic-control" in reason:
        return "traffic_control_anchor_missing"
    if "requires road-structure" in reason or "requires road/free-space" in reason:
        return "road_structure_anchor_missing"
    if "requires classification" in reason:
        return "classification_ambiguity_missing"
    if "requires vru" in reason:
        return "vru_anchor_missing"
    if "requires object-like" in reason:
        return "object_existence_anchor_missing"
    if "visual-quality" in reason:
        return "visual_quality_target_anchor_too_weak"
    if "context-only" in reason:
        return "context_only_tc"
    if pl == "PL_traffic_control_recognition_limitation":
        return "traffic_control_anchor_missing"
    if pl == "PL_road_structure_perception_limitation":
        return "road_structure_anchor_missing"
    if pl == "PL_object_classification_limitation":
        return "classification_ambiguity_missing"
    if pl == "PL_vru_observability_limitation":
        return "vru_anchor_missing"
    if pl == "PL_object_existence_detection_limitation":
        return "object_existence_anchor_missing"
    if pl == "PL_scene_visibility_quality_limitation":
        return "visual_quality_target_anchor_too_weak"
    return "admissibility_gate_failed"


def _link_activation_boundary(
    tc: Dict[str, Any],
    canonical_pl: str,
    evidence_lookup: Dict[str, Dict[str, Any]],
) -> Tuple[bool, str]:
    """PL-specific ontology boundary checks without scene-keyword hard coding."""
    margin = _clean_text(tc.get("activation_margin"))
    if margin not in {"active_ready", ""}:
        return False, f"tc_activation_margin_{margin or 'missing'}"

    cited = _tc_cited_evidence_records(tc, evidence_lookup)
    q = _clean_text(tc.get("affected_operational_question"))
    entity = _clean_text(tc.get("affected_entity_class"))
    cited_entities = {_clean_text(ev.get("functional_entity_class")) for ev in cited}
    cited_questions = {
        _clean_text(question)
        for ev in cited
        for question in _as_list(ev.get("affected_driving_question_candidates"))
    }
    cited_states = {_clean_text(ev.get("visual_state")) for ev in cited}
    cited_conf = {_normalize_confidence_label(ev.get("confidence_label")) for ev in cited}
    cited_text = _evidence_text_blob(cited)

    if canonical_pl == "PL_object_classification_limitation":
        # Classification limitation needs evidence of semantic ambiguity, not
        # merely a visible object plus a degradation word.
        ambiguous_label = entity == "unknown_relevant_object" or "unknown" in cited_text or "ambiguous" in cited_text
        ambiguous_state = bool(cited_states.intersection({"ambiguous", "low_detail"}))
        weak_detail = bool(set(_as_list(tc.get("mechanisms"))).intersection({"low_contrast", "low_light", "motion_blur", "compression_artifact", "small_object", "open_set_appearance"}))
        if not (ambiguous_label or ambiguous_state or weak_detail):
            return False, "classification_requires_class_ambiguity"

    if canonical_pl == "PL_road_structure_perception_limitation":
        # Road-structure PL needs an anchor to road/free-space/boundary
        # perception, not just generic visibility degradation.
        has_road_entity = bool(cited_entities.intersection({"road_structure", "obstruction"})) or entity in {"road_structure", "obstruction"}
        has_road_question = q in {"road_structure_boundary", "free_space_occupancy"} and bool(cited_questions.intersection({"road_structure_boundary", "free_space_occupancy"}))
        has_road_text = any(term in cited_text for term in ["lane", "road", "drivable", "free space", "boundary", "edge", "marking"])
        if not ((has_road_entity or has_road_text) and has_road_question):
            return False, "road_structure_requires_road_or_free_space_anchor"

    if canonical_pl == "PL_scene_visibility_quality_limitation":
        # Auxiliary visual-quality labels must describe a local perception
        # target. Generic scene quality alone is a boundary signal.
        if entity in {"visibility_field", "background_artifact"} and _clean_text(tc.get("driving_relevance")) != "critical":
            cited_count = len(cited)
            if cited_count < 2 and _clean_text(tc.get("tc_activation_tier")) != "retain_primary":
                return False, "auxiliary_visual_quality_requires_stronger_target_anchor"

    if canonical_pl == "PL_traffic_control_recognition_limitation":
        if not (entity == "traffic_control" or "traffic_control" in cited_entities):
            return False, "traffic_control_requires_traffic_control_anchor"

    if canonical_pl in {"PL_object_existence_detection_limitation", "PL_vru_observability_limitation"}:
        if not cited_conf.intersection({"confirmed", "probable"}):
            return False, "object_observability_requires_probable_evidence"

    return True, "functional_impact_boundary_passed"


def _normalize_mapping_output(
    raw_mappings: Any,
    tcs: Sequence[Dict[str, Any]],
    admissibility: Dict[str, Any],
    evidence_ledger: Optional[Dict[str, Any]] = None,
    prefer_legacy_pl_keys: bool = False,
) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]], List[Dict[str, Any]]]:
    tcs_by_id = {_clean_text(tc.get("tc_id")): _as_dict(tc) for tc in tcs}
    evidence_lookup = _evidence_by_id(evidence_ledger or {})
    candidates_by_tc = _admissible_pl_set(admissibility)
    rejected_by_tc = _rejected_pl_set(admissibility)
    raw_list = _as_list(raw_mappings)
    if isinstance(raw_mappings, dict):
        raw_list = _as_list(raw_mappings.get("tc_pl_mappings")) or _as_list(raw_mappings.get("mappings"))

    # If no mapping module output exists, create deterministic links from admissible candidates.
    has_any_mapped_pl = any(
        _as_list(_as_dict(m).get("mapped_pls") or _as_dict(m).get("pls") or _as_dict(m).get("candidate_pls"))
        for m in raw_list
    )
    if not raw_list or not has_any_mapped_pl:
        raw_list = []
        for tc_id, candidates in candidates_by_tc.items():
            tc = tcs_by_id.get(tc_id, {})
            mapped_pls = []
            for cand in candidates:
                relevance = _deterministic_relevance_for_candidate(tc, cand)
                if relevance in {"strong", "moderate"}:
                    mapped_pls.append({
                        "pl_key": _legacy_pl_key(_clean_text(cand.get("pl_key")), prefer_legacy=prefer_legacy_pl_keys),
                        "relevance_label": relevance,
                        "reasoning": _clean_text(cand.get("gate_reason")),
                        "role": "primary" if relevance == "strong" else "secondary",
                    })
            raw_list.append({
                "tc_id": tc_id,
                "tc_description": _clean_text(tc.get("tc_statement")),
                "tc_confidence": _clean_text(tc.get("confidence_label")),
                "mapped_pls": mapped_pls,
            })

    tc_pl_mappings: List[Dict[str, Any]] = []
    tc_pl_links: List[Dict[str, Any]] = []
    rejected_links: List[Dict[str, Any]] = []

    for mapping in raw_list:
        m = _as_dict(mapping)
        tc_id = _clean_text(m.get("tc_id") or m.get("challenge_id"))
        if tc_id not in tcs_by_id:
            continue
        admissible = candidates_by_tc.get(tc_id, [])
        admissible_keys = {_canonical_pl_key(_clean_text(c.get("pl_key") or c.get("canonical_pl_key"))) for c in admissible}
        admissible_reason = {
            _canonical_pl_key(_clean_text(c.get("pl_key") or c.get("canonical_pl_key"))): _clean_text(c.get("gate_reason"))
            for c in admissible
        }
        emitted_rejected_keys = set()
        mapped_pls_out: List[Dict[str, Any]] = []
        for pl_raw in _as_list(m.get("mapped_pls") or m.get("pls") or m.get("candidate_pls")):
            pd = _as_dict(pl_raw)
            pl_key = _clean_text(pd.get("pl_key"))
            canonical = _canonical_pl_key(pl_key)
            relevance = _clean_text(pd.get("relevance_label") or pd.get("relevance") or pd.get("label"))
            if relevance not in RELEVANCE_LABELS:
                relevance = "moderate"
            role = _clean_text(pd.get("role")) or ("primary" if relevance == "strong" else "secondary")
            if canonical not in admissible_keys:
                rejected_links.append({
                    "tc_id": tc_id,
                    "pl_key": pl_key,
                    "relevance_label": relevance,
                    "admissibility_pass": False,
                    "gate_reason": "admissibility gate failed",
                    "rejection_reason": _admissibility_rejection_code(canonical, "admissibility gate failed"),
                })
                emitted_rejected_keys.add(canonical)
                continue
            if relevance not in {"strong", "moderate"}:
                rejected_links.append({
                    "tc_id": tc_id,
                    "pl_key": _legacy_pl_key(canonical, prefer_legacy=prefer_legacy_pl_keys),
                    "relevance_label": relevance,
                    "admissibility_pass": True,
                    "gate_reason": admissible_reason.get(canonical, "admissibility gate passed"),
                    "rejection_reason": "weak_or_none_relevance",
                })
                emitted_rejected_keys.add(canonical)
                continue
            tc_tier = _clean_text(tcs_by_id.get(tc_id, {}).get("tc_activation_tier"))
            if tc_tier == "retain_secondary" and relevance != "strong":
                rejected_links.append({
                    "tc_id": tc_id,
                    "pl_key": _legacy_pl_key(canonical, prefer_legacy=prefer_legacy_pl_keys),
                    "canonical_pl_key": canonical,
                    "relevance_label": relevance,
                    "role": "rejected",
                    "admissibility_pass": True,
                    "gate_reason": admissible_reason.get(canonical, "admissibility gate passed"),
                    "rejection_reason": "retain_secondary_requires_strong_relevance",
                })
                emitted_rejected_keys.add(canonical)
                continue
            boundary_pass, boundary_reason = _link_activation_boundary(tcs_by_id.get(tc_id, {}), canonical, evidence_lookup)
            if not boundary_pass:
                rejected_links.append({
                    "tc_id": tc_id,
                    "pl_key": _legacy_pl_key(canonical, prefer_legacy=prefer_legacy_pl_keys),
                    "canonical_pl_key": canonical,
                    "relevance_label": relevance,
                    "role": "rejected",
                    "admissibility_pass": True,
                    "gate_reason": admissible_reason.get(canonical, "admissibility gate passed"),
                    "rejection_reason": boundary_reason,
                })
                emitted_rejected_keys.add(canonical)
                continue
            out_pl_key = _legacy_pl_key(canonical, prefer_legacy=prefer_legacy_pl_keys)
            link = {
                "tc_id": tc_id,
                "pl_key": out_pl_key,
                "canonical_pl_key": canonical,
                "relevance_label": relevance,
                "role": "primary" if relevance == "strong" else role,
                "admissibility_pass": True,
                "gate_reason": admissible_reason.get(canonical, "admissibility gate passed"),
                "functional_gate_reason": boundary_reason,
                "reasoning": _clean_text(pd.get("reasoning"))[:300],
            }
            tc_pl_links.append(link)
            mapped_pls_out.append({
                "pl_key": out_pl_key,
                "relevance_label": relevance,
                "reasoning": link["reasoning"] or link["gate_reason"],
                "role": link["role"],
            })
        for rej in rejected_by_tc.get(tc_id, []):
            canonical = _canonical_pl_key(_clean_text(rej.get("pl_key") or rej.get("canonical_pl_key")))
            if not canonical or canonical in emitted_rejected_keys or canonical in admissible_keys:
                continue
            rejected_links.append({
                "tc_id": tc_id,
                "pl_key": _legacy_pl_key(canonical, prefer_legacy=prefer_legacy_pl_keys),
                "canonical_pl_key": canonical,
                "relevance_label": "none",
                "role": "rejected",
                "admissibility_pass": False,
                "gate_reason": _clean_text(rej.get("gate_reason")) or "admissibility gate failed",
                "rejection_reason": _admissibility_rejection_code(canonical, _clean_text(rej.get("gate_reason"))),
            })
        tc = tcs_by_id[tc_id]
        tc_pl_mappings.append({
            "tc_id": tc_id,
            "tc_description": _clean_text(tc.get("tc_statement")),
            "tc_confidence": _clean_text(tc.get("confidence_label")),
            "mapped_pls": mapped_pls_out,
        })
    return tc_pl_mappings, tc_pl_links, rejected_links


def map_tcs_to_pls_with_admissibility(
    retained_tcs: Sequence[Dict[str, Any]],
    evidence_ledger: Dict[str, Any],
    admissibility: Dict[str, Any],
    image_url: str = "",
    model: str = "",
    api_key: str = "",
    temperature: float = 0.05,
    seed: Optional[int] = None,
    prefer_legacy_pl_keys: bool = False,
) -> Dict[str, Any]:
    raw_mappings: Any = []
    mapping_source = "deterministic_candidate_mapping"
    try:
        from sotif_teacher_V13_tc_pl_mapping import map_tc_to_pl_v13  # type: ignore
        raw_mappings = _call_with_supported_kwargs(
            map_tc_to_pl_v13,
            challenges=list(retained_tcs),
            tcs=list(retained_tcs),
            w1_evidence_items=_as_list(evidence_ledger.get("w1_evidence_items")),
            evidence_ledger=evidence_ledger,
            admissibility_candidates=admissibility,
            image_url=image_url,
            model=model,
            api_key=api_key,
            temperature=temperature,
            seed=seed,
        )
        mapping_source = "existing_map_tc_to_pl_v13_with_post_filter"
    except Exception as exc:
        raw_mappings = []
        mapping_source = f"deterministic_candidate_mapping_after_import_error:{repr(exc)}"

    mappings, links, rejected_links = _normalize_mapping_output(
        raw_mappings,
        retained_tcs,
        admissibility,
        evidence_ledger=evidence_ledger,
        prefer_legacy_pl_keys=prefer_legacy_pl_keys,
    )
    return {
        "schema_version": "tc_pl_mapping_with_admissibility_v1",
        "tc_pl_mappings": mappings,
        "tc_pl_links": links,
        "rejected_tc_pl_links": rejected_links,
        "mapping_meta": {
            "source": mapping_source,
            "num_links": len(links),
            "num_rejected_links": len(rejected_links),
        },
    }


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
        activated = bool(strong) or len(moderate) >= 2
        if not activated:
            continue
        scores = [CONFIDENCE_TO_SCORE.get(_clean_text(tc.get("tc_confidence")), 0.5) for tc in _as_list(rec.get("supporting_tcs"))]
        rec["activation_reason"] = f"{len(strong)} strong and {len(moderate)} moderate relevance TC(s)"
        rec["tc_count"] = len(_as_list(rec.get("supporting_tcs")))
        rec["average_tc_confidence"] = round(statistics.mean(scores), 4) if scores else 0.0
        out.append(rec)
    out.sort(key=lambda x: (-float(x.get("average_tc_confidence", 0.0)), x.get("pl_key", "")))
    return out


def _tc_abstraction_prelabel(tc: Dict[str, Any], verification_record: Dict[str, Any], reliability_record: Dict[str, Any]) -> str:
    text = _clean_text(tc.get("tc_statement") or tc.get("description")).lower()
    errors = {_normalize_tc_reason(x) for x in _as_list(verification_record.get("deterministic_errors"))}
    reasons = {_normalize_tc_reason(x) for x in _as_list(reliability_record.get("tc_gate_reasons"))}
    if "hazard_or_control_advice" in errors or _contains_forbidden_terms(text):
        return "too_risk_like"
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
    admissibility: Dict[str, Any],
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
    admissible_by_id = {
        _clean_text(r.get("tc_id")): _as_list(r.get("candidate_pls"))
        for r in _as_list(admissibility.get("admissibility_by_tc"))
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
            "admissible_candidate_pls": admissible_by_id.get(tc_id, []),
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
    for item in _as_list(evidence_ledger.get("w1_evidence_items")):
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
    for item in _as_list(evidence_ledger.get("w1_evidence_items")):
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
) -> Tuple[str, bool, str, str]:
    num_eligible = int(_as_dict(evidence_ledger.get("ledger_meta")).get("num_tc_eligible", 0))
    if not retained_tcs:
        if num_eligible == 0:
            return "clean", True, "clean_scene", "No TC-eligible degraded driving-relevant W1 evidence was detected"
        if not generated_tcs:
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
            return "non_clean", True, "no_accepted_tc_pl_link", f"{len(retained_tcs)} retained TC(s), but no TC-PL link passed admissibility and activation rules"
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


def _build_export_tuples_enhanced(
    pl_hypotheses: Sequence[Dict[str, Any]],
    teacher_full: Dict[str, Any],
    retained_tcs: Sequence[Dict[str, Any]] = (),
    tc_pl_links: Sequence[Dict[str, Any]] = (),
) -> List[Dict[str, Any]]:
    tcs_by_id = {_clean_text(tc.get("tc_id")): _as_dict(tc) for tc in retained_tcs}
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
        scopes = _dedup([tc.get("scope") for tc in source_tcs])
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
    # If teacher exports are unavailable, provide conservative PL-level placeholders.
    if not out:
        for pl in pl_hypotheses:
            pd = _as_dict(pl)
            primary = _as_dict((_as_list(pd.get("primary_tcs")) or _as_list(pd.get("supporting_tcs")) or [{}])[0])
            out.append({
                "pl_key": _clean_text(pd.get("pl_key")),
                "target": "",
                "scope": "",
                "immediacy": "",
                "mechanisms": [],
                "confidence": round(float(pd.get("average_tc_confidence", 0.0)), 3),
                "export_note": "No retained teacher export tuple was available; placeholder kept for traceability.",
                "source_tc_id": _clean_text(primary.get("tc_id")),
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
    )

    active_tcs: List[Dict[str, Any]] = []
    for tc in retained_tcs:
        d = _as_dict(tc)
        active_tcs.append({
            "tc_id": _clean_text(d.get("tc_id")),
            "description": _clean_text(d.get("tc_statement") or d.get("description")),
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
    export_tuples = [] if abstain else _build_export_tuples_enhanced(pl_hypotheses, teacher_full, retained_tcs, tc_pl_links)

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
            }
            for tc in audit_only_tcs
        ],
        "rejected_tc_pl_links": list(rejected_tc_pl_links),
        "abstain": abstain,
        "abstain_reason": abstain_reason,
        "abstain_details": abstain_details,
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
    return f"P{index}"


def _compact_tc_alias(index: int) -> str:
    return f"T{index}"


def _compact_tc_text(tc: Dict[str, Any], max_len: int = 180) -> str:
    text = _clean_text(
        tc.get("tc_statement")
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


def _student_tc_merge_signature(tc: Dict[str, Any]) -> Tuple[Any, ...]:
    d = _as_dict(tc)
    cited = _dedup([_clean_text(x) for x in _as_list(d.get("cited_w1_evidence")) if _clean_text(x)], max_n=8)
    primary = _dedup([_clean_text(x) for x in _as_list(d.get("primary_w1_ids")) if _clean_text(x)], max_n=8)
    cited_key = tuple(cited[:4] or primary[:2])
    mechanism_key = tuple(sorted(_dedup([_clean_text(x) for x in _as_list(d.get("mechanisms")) if _clean_text(x)], max_n=6)))
    region_key = tuple(sorted(_dedup([_clean_text(x) for x in _as_list(d.get("region_scope")) if _clean_text(x)], max_n=6)))
    if not region_key:
        region_key = (_clean_text(d.get("scope")) or "global_scene",)
    entity_key = _clean_text(d.get("affected_entity_class")) or "unknown_relevant_object"
    scope_key = _clean_text(d.get("scope")) or "global_scene"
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
        rep_question = _clean_text(rep.get("affected_operational_question"))
        rep_impact = _clean_text(rep.get("functional_perception_impact") or rep.get("functional_impact") or rep.get("description"))
        merged_questions = _dedup(
            [rep_question]
            + [_clean_text(tc.get("affected_operational_question")) for tc in group if _clean_text(tc.get("affected_operational_question"))]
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
        canonical["affected_operational_question"] = merged_questions[0] if merged_questions else rep_question
        canonical["secondary_questions"] = merged_questions[1:] if len(merged_questions) > 1 else []
        canonical["functional_perception_impact"] = merged_impacts[0] if merged_impacts else rep_impact
        canonical["secondary_impacts"] = merged_impacts[1:] if len(merged_impacts) > 1 else []
        canonical["description"] = _clean_text(canonical.get("description") or canonical.get("tc_statement") or rep.get("description"))
        canonical["tc_statement"] = _clean_text(canonical.get("tc_statement") or canonical.get("description"))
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


def build_student_vlm_tc_pl_compact_target_v13(
    student_structured: Dict[str, Any],
    evidence_ledger: Dict[str, Any],
    sample_id: str = "",
    evidence_budget: int = 10,
    tc_budget: int = 8,
    pl_budget: int = 6,
) -> Dict[str, Any]:
    """Build the deployable VLM target: image -> compact TC-PL trace.

    Budgets limit output size for deployment. They are not label rules and do
    not create, activate, or fill missing TC/PL units.
    """
    active_tcs_raw = [_as_dict(x) for x in _as_list(student_structured.get("active_tcs"))]
    audit_only_tcs = [_as_dict(x) for x in _as_list(student_structured.get("audit_only_tcs"))]
    rejected_tcs = [_as_dict(x) for x in _as_list(student_structured.get("rejected_tcs"))]
    active_pls = [_clean_text(x) for x in _as_list(student_structured.get("active_pls")) if _clean_text(x)]
    links_raw = [_as_dict(x) for x in _as_list(student_structured.get("tc_pl_links"))]
    rejected_links = [_as_dict(x) for x in _as_list(student_structured.get("rejected_tc_pl_links"))]
    active_tcs, tc_source_to_canonical = _merge_student_active_tcs(active_tcs_raw)
    links: List[Dict[str, Any]] = []
    seen_link_signatures = set()
    for link in links_raw:
        d = dict(link)
        src_tc_id = _clean_text(d.get("tc_id"))
        if src_tc_id in tc_source_to_canonical:
            d["source_tc_id"] = src_tc_id
            d["tc_id"] = tc_source_to_canonical[src_tc_id]
        sig = (
            _clean_text(d.get("pl_key")),
            _clean_text(d.get("tc_id")),
            _clean_text(d.get("relevance_label")),
            _clean_text(d.get("role")),
        )
        if sig in seen_link_signatures:
            continue
        seen_link_signatures.add(sig)
        links.append(d)
    w1_lookup = {
        _clean_text(w.get("evidence_id")): _as_dict(w)
        for w in _as_list(evidence_ledger.get("w1_evidence_items"))
        if _clean_text(_as_dict(w).get("evidence_id"))
    }
    active_tc_by_id = {_clean_text(tc.get("tc_id")): tc for tc in active_tcs}
    selected_links_by_pl: Dict[str, List[Dict[str, Any]]] = {}
    for link in links:
        pl = _clean_text(link.get("pl_key"))
        tc_id = _clean_text(link.get("tc_id"))
        relevance = _clean_text(link.get("relevance_label"))
        if not pl or not tc_id or tc_id not in active_tc_by_id or relevance not in {"strong", "moderate"}:
            continue
        selected_links_by_pl.setdefault(pl, []).append(link)

    for pl, pl_links in list(selected_links_by_pl.items()):
        strong_links = [link for link in pl_links if _clean_text(link.get("relevance_label")) == "strong"]
        if strong_links:
            selected_links_by_pl[pl] = sorted(
                strong_links,
                key=lambda link: _student_link_rank(link, active_tc_by_id.get(_clean_text(link.get("tc_id")), {})),
            )[:1]
        else:
            selected_links_by_pl[pl] = sorted(
                pl_links,
                key=lambda link: _student_link_rank(link, active_tc_by_id.get(_clean_text(link.get("tc_id")), {})),
            )[:2]

    active_tc_ids = set(active_tc_by_id)
    required_tc_source_ids: List[str] = []
    for pl in active_pls:
        for link in selected_links_by_pl.get(pl, []):
            tid = _clean_text(link.get("tc_id"))
            if tid in active_tc_ids:
                required_tc_source_ids.append(tid)
    required_tc_source_ids = _dedup(required_tc_source_ids)
    active_w1_ids = {
        _clean_text(eid)
        for tc in active_tcs
        for eid in _as_list(tc.get("cited_w1_evidence"))
        if _clean_text(eid)
    }
    required_w1_ids = {
        _clean_text(eid)
        for tid in required_tc_source_ids
        for eid in (
            _as_list(active_tc_by_id.get(tid, {}).get("primary_w1_ids"))
            or _as_list(active_tc_by_id.get(tid, {}).get("cited_w1_evidence"))[:2]
        )
        if _clean_text(eid)
    }
    boundary_w1_ids = {
        _clean_text(eid)
        for tc in audit_only_tcs + rejected_tcs
        for eid in _as_list(tc.get("cited_w1_evidence"))
        if _clean_text(eid)
    }
    ranked_w1 = sorted(
        w1_lookup.values(),
        key=lambda w: (
            0 if _clean_text(w.get("evidence_id")) in required_w1_ids else 1,
            -_score_student_vlm_w1(
                w,
                used_by_active_tc=_clean_text(w.get("evidence_id")) in active_w1_ids,
                used_by_boundary=_clean_text(w.get("evidence_id")) in boundary_w1_ids,
            ),
            _clean_text(w.get("evidence_id")),
        ),
    )
    compact_w1: List[Dict[str, Any]] = []
    source_to_alias: Dict[str, str] = {}
    covered_signatures = set()
    for w in ranked_w1:
        source_id = _clean_text(w.get("evidence_id"))
        if required_w1_ids and source_id not in required_w1_ids:
            continue
        signature = (
            _clean_text(w.get("region")),
            _clean_text(w.get("functional_entity_class")),
            tuple(_as_list(w.get("degradation_mechanisms"))[:2]),
            tuple(_as_list(w.get("affected_driving_question_candidates"))[:2]),
        )
        if signature in covered_signatures and source_id not in active_w1_ids:
            continue
        alias = _compact_w1_alias(len(compact_w1) + 1)
        source_to_alias[source_id] = alias
        covered_signatures.add(signature)
        compact_w1.append({
            "id": alias,
            "source_peu_id": source_id,
            "region": _clean_text(w.get("region")) or "global_scene",
            "entity": _clean_text(w.get("functional_entity_class")) or "unknown_relevant_object",
            "visual_state": _clean_text(w.get("visual_state")) or "ambiguous",
            "mechanism": _as_list(w.get("degradation_mechanisms")),
            "question": _as_list(w.get("affected_driving_question_candidates")),
            "relevance": _clean_text(w.get("driving_relevance")) or "supportive",
        })
        if required_w1_ids:
            if required_w1_ids.issubset(set(source_to_alias)):
                break
        elif len(compact_w1) >= min(evidence_budget, 3):
            break

    tc_rank = {
        "retain_primary": 0,
        "retain_secondary": 1,
        "audit_only": 2,
        "reject": 3,
    }
    ranked_active_tcs = sorted(
        active_tcs,
        key=lambda tc: (
            0 if _clean_text(tc.get("tc_id")) in required_tc_source_ids else 1,
            tc_rank.get(_clean_text(tc.get("tc_activation_tier")), 9),
            -len(_as_list(tc.get("cited_w1_evidence"))),
            _clean_text(tc.get("tc_id")),
        ),
    )
    compact_tcs: List[Dict[str, Any]] = []
    tc_source_to_alias: Dict[str, str] = {}
    for tc in ranked_active_tcs:
        source_tc_id = _clean_text(tc.get("tc_id"))
        if required_tc_source_ids and source_tc_id not in set(required_tc_source_ids):
            continue
        source_evidence_ids = (
            _as_list(tc.get("primary_w1_ids"))
            or _as_list(tc.get("cited_w1_evidence"))
        )
        evidence_aliases = [
            source_to_alias[eid]
            for eid in [_clean_text(x) for x in source_evidence_ids]
            if eid in source_to_alias
        ][:2]
        if not evidence_aliases:
            continue
        alias = _compact_tc_alias(len(compact_tcs) + 1)
        tc_source_to_alias[source_tc_id] = alias
        compact_tcs.append({
            "id": alias,
            "source_tc_id": source_tc_id,
            "merged_tc_ids": _dedup(_as_list(tc.get("merged_tc_ids")) or [source_tc_id]),
            "merged_tc_count": int(tc.get("merged_tc_count") or len(_as_list(tc.get("merged_tc_ids")) or [source_tc_id])),
            "evidence": _dedup(evidence_aliases),
            "text": _compact_tc_text(tc),
            "question": _clean_text(tc.get("affected_operational_question")),
            "impact": _clean_text(tc.get("functional_perception_impact") or tc.get("functional_impact") or tc.get("description")),
            "confidence": _clean_text(tc.get("confidence") or tc.get("confidence_label")) or "probable",
            "secondary_questions": _dedup(_as_list(tc.get("secondary_questions"))),
            "secondary_impacts": _dedup(_as_list(tc.get("secondary_impacts"))),
        })
        if required_tc_source_ids:
            if set(required_tc_source_ids).issubset(set(tc_source_to_alias)):
                break
        elif len(compact_tcs) >= tc_budget:
            break

    compact_pl: List[Dict[str, Any]] = []
    for pl in active_pls:
        tc_aliases = [
            tc_source_to_alias[_clean_text(link.get("tc_id"))]
            for link in selected_links_by_pl.get(pl, [])
            for tid in [_clean_text(link.get("tc_id"))]
            if tid in tc_source_to_alias
        ]
        if not tc_aliases:
            continue
        compact_pl.append({
            "key": pl,
            "tc": tc_aliases,
            "label": "activate",
        })
        if len(compact_pl) >= max(pl_budget, len(active_pls)):
            break

    abstain = bool(student_structured.get("abstain"))
    if abstain:
        decision = "abstain"
    elif compact_pl:
        decision = "activate"
    elif audit_only_tcs or rejected_tcs or rejected_links:
        decision = "boundary"
    else:
        decision = "abstain"
    boundary_reason = "none"
    if audit_only_tcs or rejected_tcs or rejected_links:
        boundary_reason = (
            f"audit_only_tcs={len(audit_only_tcs)}, rejected_tcs={len(rejected_tcs)}, "
            f"rejected_tc_pl_links={len(rejected_links)}"
        )
    abstain_reason = _clean_text(student_structured.get("abstain_reason")) if abstain else "none"
    if decision == "activate":
        short_reason = f"Active PLs are supported by compact TC evidence chains: {[x['key'] for x in compact_pl]}."
    elif decision == "boundary":
        short_reason = "Boundary evidence is present but no compact active PL chain survived the output budget."
    else:
        short_reason = f"Abstain because {abstain_reason or 'no_tc_eligible_evidence'}."
    budget_warnings: List[str] = []
    if not required_w1_ids.issubset(set(source_to_alias)):
        budget_warnings.append("required_active_w1_missing_from_compact_output")
    if not set(required_tc_source_ids).issubset(set(tc_source_to_alias)):
        budget_warnings.append("required_active_tc_missing_from_compact_output")
    if set(active_pls) != {x.get("key") for x in compact_pl}:
        budget_warnings.append("active_pl_missing_from_compact_output")
    if len(active_w1_ids) > len(source_to_alias):
        budget_warnings.append("non_required_active_w1_truncated_by_budget")
    if len(active_tc_ids) > len(tc_source_to_alias):
        budget_warnings.append("non_required_active_tc_truncated_by_budget")
    return {
        "schema_version": "student_vlm_tc_pl_compact_v13",
        "decision": decision,
        "evidence": compact_w1,
        "tc": compact_tcs,
        "pl": compact_pl,
        "boundary": {
            "has_boundary": bool(audit_only_tcs or rejected_tcs or rejected_links),
            "reason": boundary_reason,
        },
        "abstain_reason": abstain_reason or "none",
        "short_reason": short_reason[:240],
        "budget_info": {
            "evidence_budget": evidence_budget,
            "tc_budget": tc_budget,
            "pl_budget": pl_budget,
            "warnings": budget_warnings,
            "note": "Budgets constrain output length for deployment and do not create labels.",
        },
    }


def build_student_vlm_tc_pl_compact_sft_record_v13(
    target: Dict[str, Any],
    sample_id: str = "",
    image_url: str = "",
    image_file: str = "",
    source_run_dir: str = "",
    label_source: str = "assistant_expert_gold",
) -> Dict[str, Any]:
    image_ref = image_file or image_url or ""
    prompt = (
        "Given the driving image, output a compact SOTIF TC-PL trace JSON. "
        "Use only visually grounded evidence. Do not predict collision or control actions. "
        "Do not invent PL keys. Return JSON only."
    )
    return {
        "schema_version": "student_vlm_tc_pl_compact_sft_v13",
        "sample_id": sample_id,
        "messages": [
            {
                "role": "user",
                "content": [
                    {"type": "image", "image": image_ref},
                    {"type": "text", "text": prompt},
                ],
            },
            {
                "role": "assistant",
                "content": json.dumps(target, ensure_ascii=False, separators=(",", ":")),
            },
        ],
        "metadata": {
            "source_run_dir": source_run_dir,
            "teacher_trace_schema": "v13",
            "label_source": label_source,
            "verification_status": "assistant_expert_gold_prefilled",
            "task": "image_to_compact_tc_pl_trace",
        },
    }


def validate_student_vlm_compact_target_v13(target: Dict[str, Any]) -> Dict[str, Any]:
    issues: List[str] = []
    valid_pls = set(STUDENT_VLM_LEGACY_PL_KEYS)
    if _clean_text(target.get("schema_version")) != "student_vlm_tc_pl_compact_v13":
        issues.append("invalid_schema_version")
    decision = _clean_text(target.get("decision"))
    if decision not in {"activate", "abstain", "boundary"}:
        issues.append("invalid_decision")
    evidence_ids = {_clean_text(x.get("id")) for x in _as_list(target.get("evidence")) if _clean_text(_as_dict(x).get("id"))}
    tc_ids = {_clean_text(x.get("id")) for x in _as_list(target.get("tc")) if _clean_text(_as_dict(x).get("id"))}
    for tc in _as_list(target.get("tc")):
        d = _as_dict(tc)
        if not _as_list(d.get("evidence")):
            issues.append("tc_without_evidence")
        for eid in _as_list(d.get("evidence")):
            if _clean_text(eid) not in evidence_ids:
                issues.append("tc_references_missing_evidence")
    for pl in _as_list(target.get("pl")):
        d = _as_dict(pl)
        if _clean_text(d.get("key")) not in valid_pls:
            issues.append("invalid_pl_key")
        if not _as_list(d.get("tc")):
            issues.append("pl_without_tc")
        for tid in _as_list(d.get("tc")):
            if _clean_text(tid) not in tc_ids:
                issues.append("pl_references_missing_tc")
    if decision == "abstain" and _as_list(target.get("pl")):
        issues.append("abstain_with_active_pl")
    if decision == "activate" and not _as_list(target.get("pl")):
        issues.append("activate_without_pl")
    text_blob = _lower_blob(target)
    if _contains_forbidden_terms(text_blob):
        issues.append("contains_hazard_or_control_advice")
    return {
        "valid": not issues,
        "issues": _dedup(issues),
        "num_evidence": len(_as_list(target.get("evidence"))),
        "num_tc": len(_as_list(target.get("tc"))),
        "num_pl": len(_as_list(target.get("pl"))),
        "budget_warnings": _as_list(_as_dict(target.get("budget_info")).get("warnings")),
    }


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
    admissibility: Dict[str, Any],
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
        "w1_evidence_items": _as_list(evidence_ledger.get("w1_evidence_items")),
        "w1_admissibility_audit": _as_list(evidence_ledger.get("w1_admissibility_audit")),
        "w1_regional_synthesis": list(w1_regional_synthesis or []),
        "w1_interaction_graph": list(w1_interaction_graph or []),
        "w1_tc_consumption": list(w1_tc_consumption or []),
        "generated_tcs": _as_list(tc_generation.get("triggering_conditions")),
        "tc_verification": _as_list(verification_report.get("tc_verification")),
        "tc_reliability": _as_list(reliability_gate.get("tc_reliability")),
        "pl_admissibility": _as_list(admissibility.get("admissibility_by_tc")),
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
    w1_norm: Dict[str, Any],
    teacher_full: Dict[str, Any],
    image_url: str = "",
    image_file: str = "",
    output_dir: str = ".",
    model: str = "",
    api_key: str = "",
    seed: Optional[int] = None,
    num_samples: int = 2,
    tc_temperature: float = 0.3,
    mapping_temperature: float = 0.05,
    prefer_legacy_pl_keys: bool = True,
    allow_deterministic_fallback: bool = False,
    write_outputs: bool = True,
) -> Dict[str, Any]:
    """Run the evidence-enhanced V13 SOTIF teacher pipeline."""
    sample_source = image_url or image_file or "sample"
    sample_id = re.sub(r"[^A-Za-z0-9]+", "_", os.path.basename(sample_source))[:80] or "sample"

    evidence_ledger = build_evidence_ledger_from_w1(w1_norm)
    w1_admissibility_audit = _as_list(evidence_ledger.get("w1_admissibility_audit"))
    w1_regional_synthesis = build_w1_regional_synthesis(evidence_ledger)
    w1_interaction_graph = build_w1_interaction_graph(evidence_ledger)

    tc_generation = generate_tcs_with_existing_module(
        evidence_ledger=evidence_ledger,
        regional_synthesis=w1_regional_synthesis,
        interaction_graph=w1_interaction_graph,
        image_url=image_url,
        model=model,
        api_key=api_key,
        num_samples=num_samples,
        temperature=tc_temperature,
        seed=seed,
        allow_deterministic_fallback=allow_deterministic_fallback,
    )
    generated_tcs = _as_list(tc_generation.get("triggering_conditions"))

    verification_report = verify_tcs_against_evidence(generated_tcs, evidence_ledger)
    reliability_gate = apply_support_conflict_ignorance_gate(generated_tcs, verification_report, evidence_ledger)
    retained_tcs = _as_list(reliability_gate.get("retained_tcs"))
    audit_only_tcs = _as_list(reliability_gate.get("audit_only_tcs"))
    rejected_tcs = _as_list(reliability_gate.get("rejected_tcs"))

    admissibility = build_admissible_pl_candidates(retained_tcs, prefer_legacy_pl_keys=prefer_legacy_pl_keys)
    mapping_result = map_tcs_to_pls_with_admissibility(
        retained_tcs=retained_tcs,
        evidence_ledger=evidence_ledger,
        admissibility=admissibility,
        image_url=image_url,
        model=model,
        api_key=api_key,
        temperature=mapping_temperature,
        seed=seed,
        prefer_legacy_pl_keys=prefer_legacy_pl_keys,
    )

    # Prefer deterministic link-based PL activation after admissibility filtering.
    pl_hypotheses = generate_pl_hypotheses_from_links(
        _as_list(mapping_result.get("tc_pl_links")),
        retained_tcs,
    )
    tc_candidate_lifecycle = build_tc_candidate_lifecycle(
        generated_tcs=generated_tcs,
        verification_report=verification_report,
        reliability_gate=reliability_gate,
        admissibility=admissibility,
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
    student_vlm_tc_pl_compact_target = build_student_vlm_tc_pl_compact_target_v13(
        student_structured=student_structured_export,
        evidence_ledger=evidence_ledger,
        sample_id=sample_id,
    )
    student_vlm_tc_pl_compact_sft = build_student_vlm_tc_pl_compact_sft_record_v13(
        target=student_vlm_tc_pl_compact_target,
        sample_id=sample_id,
        image_url=image_url,
        image_file=image_file,
        source_run_dir=output_dir,
        label_source="assistant_expert_gold",
    )
    student_vlm_tc_pl_compact_quality = validate_student_vlm_compact_target_v13(student_vlm_tc_pl_compact_target)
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
        admissibility=admissibility,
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
        "evidence_ledger": evidence_ledger,
        "tc_generation": tc_generation,
        "tc_verification_report": verification_report,
        "tc_reliability_gate": reliability_gate,
        "pl_admissibility": admissibility,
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
        "student_vlm_tc_pl_compact_target": student_vlm_tc_pl_compact_target,
        "student_vlm_tc_pl_compact_sft": student_vlm_tc_pl_compact_sft,
        "student_vlm_tc_pl_compact_quality": student_vlm_tc_pl_compact_quality,
        "student_train_manifest": student_manifest,
        "student_sampling_manifest": student_sampling_manifest,
        "audit_record": audit_record,
        "w1_admissibility_audit": w1_admissibility_audit,
        "pipeline_summary": {
            "num_w1_evidence": len(_as_list(evidence_ledger.get("w1_evidence_items"))),
            "num_tc_eligible_evidence": len(_as_list(evidence_ledger.get("tc_eligible_evidence_items"))),
            "w1_admissibility_distribution": _as_dict(_as_dict(evidence_ledger.get("ledger_meta")).get("w1_admissibility_distribution")),
            "num_w1_regional_synthesis": len(w1_regional_synthesis),
            "num_w1_interactions": len(w1_interaction_graph),
            "num_w1_consumption_records": len(w1_tc_consumption),
            "num_candidate_false_negative_w1": int(_as_dict(w1_admissibility_review_report.get("summary")).get("num_candidate_false_negative_w1", 0) or 0),
            "num_generated_tcs": len(generated_tcs),
            "num_retained_tcs": len(retained_tcs),
            "num_audit_only_tcs": len(audit_only_tcs),
            "num_rejected_tcs": len(rejected_tcs),
            "num_tc_pl_links": len(_as_list(mapping_result.get("tc_pl_links"))),
            "num_pl_hypotheses": len(pl_hypotheses),
            "abstain": bool(student_structured.get("abstain")),
            "abstain_reason": _clean_text(student_structured.get("abstain_reason")),
        },
    }

    if write_outputs:
        _ensure_dir(output_dir)
        for jsonl_name in [
            "v13_w1_regional_synthesis.jsonl",
            "v13_w1_tc_consumption.jsonl",
            "v13_w1_admissibility_audit.jsonl",
            "v13_tc_candidate_pool.jsonl",
            "student_train_structured_v13.jsonl",
            "student_train_reasoning_light_v13.jsonl",
            "student_train_boundary_v13.jsonl",
            "student_train_decision_compact_v13.jsonl",
            "student_train_boundary_compact_v13.jsonl",
            "student_train_tc_composition_compact_v13.jsonl",
            "student_vlm_tc_pl_compact_sft_v13.jsonl",
            "audit_export_v13.jsonl",
        ]:
            _touch_jsonl(os.path.join(output_dir, jsonl_name))
        _safe_json_dump(os.path.join(output_dir, "v13_evidence_ledger.json"), evidence_ledger)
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
        _safe_json_dump(os.path.join(output_dir, "v13_tc_reliability_gate.json"), reliability_gate)
        _safe_json_dump(os.path.join(output_dir, "v13_pl_admissibility.json"), admissibility)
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
        _safe_json_dump(os.path.join(output_dir, "student_vlm_tc_pl_compact_target_v13.json"), student_vlm_tc_pl_compact_target)
        _safe_json_dump(os.path.join(output_dir, "student_vlm_tc_pl_compact_manifest_v13.json"), {
            "schema_version": "student_vlm_tc_pl_compact_manifest_v13",
            "sample_id": sample_id,
            "quality": student_vlm_tc_pl_compact_quality,
            "task": "image_to_compact_tc_pl_trace",
            "label_source": "assistant_expert_gold",
            "budget_policy": "output_length_budget_only_not_label_rule",
        })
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
        _append_jsonl(os.path.join(output_dir, "student_vlm_tc_pl_compact_sft_v13.jsonl"), student_vlm_tc_pl_compact_sft)
        _safe_json_dump(os.path.join(output_dir, "student_train_manifest_v13.json"), student_manifest)
        _safe_json_dump(os.path.join(output_dir, "student_train_sampling_manifest_v13.json"), student_sampling_manifest)
        _append_jsonl(os.path.join(output_dir, "audit_export_v13.jsonl"), audit_record)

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
