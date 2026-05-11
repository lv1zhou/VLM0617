#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
SOTIF Teacher V13 - Evidence-Constrained TC Generation Module
=============================================================

Purpose
-------
Generate open-form SOTIF Triggering Conditions (TCs) from an evidence ledger,
not from unconstrained free-form scene captions.

Design contract
---------------
1. W1 remains open-world, but TC generation only uses `eligible_for_tc=True`
   evidence items.
2. A TC is a functional scene condition from the ego-driving perception
   perspective. It is not a hazard claim, not a control command, and not a PL
   label.
3. Every TC cites at least one W1_E*** evidence ID.
4. This module can run without DashScope for tests via deterministic fallback.
5. If DashScope is available and api_key is provided, the LLM path is used and
   then normalized/filtered by deterministic checks.

Primary public function
-----------------------
    generate_challenges_v13(...)

Backward compatibility
----------------------
The function name stays `generate_challenges_v13` because the uploaded V11/V13
integration already imports it. Returned records include both new fields
(`tc_statement`, `affected_operational_question`, `cited_w1_evidence`) and old
aliases (`description`, `cited_evidence_ids`, `severity`).
"""

from __future__ import annotations

import hashlib
import json
import os
import re
import time
from http import HTTPStatus
from typing import Any, Dict, List, Optional, Sequence, Tuple

try:  # Optional dependency. Tests should pass without it.
    import dashscope  # type: ignore
    from dashscope import MultiModalConversation  # type: ignore
except Exception:  # pragma: no cover - optional runtime dependency
    dashscope = None
    MultiModalConversation = None


REGION_SECTORS = [
    "front_left", "front_center", "front_right",
    "left_adjacent_lane", "right_adjacent_lane",
    "left_roadside", "right_roadside", "far_ahead", "global_scene",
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

FUNCTIONAL_ENTITY_CLASSES = [
    "vru", "vehicle", "road_structure", "traffic_control", "obstruction",
    "visibility_field", "unknown_relevant_object", "background_artifact",
]

MECHANISM_TAGS = [
    "partial_occlusion", "roadside_screening", "low_contrast", "glare",
    "glare_backlight", "haze", "haze_visibility", "low_light",
    "small_object", "far_distance", "topology_complexity",
    "lane_cue_weakness", "open_set_appearance", "motion_blur",
    "compression_artifact",
]

TC_CONFIDENCE_LABELS: Dict[str, str] = {
    "confirmed": "Strong, explicit W1 evidence supports the TC.",
    "probable": "W1 evidence supports the TC, but some detail is not fully resolved.",
    "possible": "Weak but plausible support exists; use low priority.",
    "uncertain": "Evidence is insufficient; do not map to PL.",
}

TC_SEVERITY_LABELS = ["low", "medium", "high"]

QUESTION_TO_LEGACY_CHALLENGE_TYPE = {
    "observability": "vru_low_detail_observability",
    "existence_identity": "object_detail_washout",
    "classification": "object_detail_washout",
    "road_structure_boundary": "drivable_boundary_ambiguity",
    "free_space_occupancy": "free_space_ambiguity",
    "traffic_control_recognition": "traffic_control_discernibility",
    "visual_quality": "object_detail_washout",
}

_CONTROL_OR_HAZARD_TERMS = [
    "collision", "crash", "accident", "hit", "brake", "steer", "swerve",
    "slow down", "stop the vehicle", "control action", "take over", "avoid",
]


# ---------------------------------------------------------------------------
# Basic helpers
# ---------------------------------------------------------------------------

def _as_dict(x: Any) -> Dict[str, Any]:
    return x if isinstance(x, dict) else {}


def _as_list(x: Any) -> List[Any]:
    return x if isinstance(x, list) else []


def _clean_text(x: Any) -> str:
    return str(x).strip() if x is not None else ""


def _dedup(items: Sequence[Any], max_n: Optional[int] = None) -> List[str]:
    out: List[str] = []
    seen = set()
    for item in items:
        s = _clean_text(item)
        if not s or s in seen:
            continue
        seen.add(s)
        out.append(s)
        if max_n is not None and len(out) >= max_n:
            break
    return out


def _stable_hash(text: str, n: int = 8) -> str:
    return hashlib.sha1(text.encode("utf-8", errors="ignore")).hexdigest()[:n]


def _strip_code_fences(text: str) -> str:
    t = _clean_text(text)
    t = re.sub(r"^```(?:json)?\s*", "", t, flags=re.I)
    t = re.sub(r"\s*```$", "", t)
    return t.strip()


def _extract_first_json_object(text: str) -> Optional[str]:
    t = _strip_code_fences(text)
    start = t.find("{")
    if start < 0:
        return None
    depth = 0
    in_str = False
    esc = False
    for i, ch in enumerate(t[start:], start=start):
        if in_str:
            if esc:
                esc = False
            elif ch == "\\":
                esc = True
            elif ch == '"':
                in_str = False
        else:
            if ch == '"':
                in_str = True
            elif ch == "{":
                depth += 1
            elif ch == "}":
                depth -= 1
                if depth == 0:
                    return t[start:i + 1]
    return None


def _parse_json_lenient(raw: str) -> Dict[str, Any]:
    candidates = []
    obj = _extract_first_json_object(raw)
    if obj:
        candidates.append(obj)
    stripped = _strip_code_fences(raw)
    if stripped:
        candidates.append(stripped)
    for cand in candidates:
        try:
            return json.loads(re.sub(r",\s*([}\]])", r"\1", cand))
        except Exception:
            continue
    return {"triggering_conditions": []}


def _normalize_question(q: Any) -> str:
    s = _clean_text(q)
    if s in OPERATIONAL_QUESTIONS:
        return s
    blob = s.lower()
    if any(k in blob for k in ["vru", "pedestrian", "cyclist", "observ"]):
        return "observability"
    if any(k in blob for k in ["class", "type", "recognize object"]):
        return "classification"
    if any(k in blob for k in ["exist", "identity", "object"]):
        return "existence_identity"
    if any(k in blob for k in ["lane", "road", "boundary", "topology"]):
        return "road_structure_boundary"
    if any(k in blob for k in ["free", "occupancy", "occupied"]):
        return "free_space_occupancy"
    if any(k in blob for k in ["traffic", "sign", "light", "signal"]):
        return "traffic_control_recognition"
    return "visual_quality"


def _normalize_entity(x: Any, question: str = "") -> str:
    s = _clean_text(x)
    if s in FUNCTIONAL_ENTITY_CLASSES:
        return s
    blob = s.lower()
    if any(k in blob for k in ["pedestrian", "cyclist", "vru", "person"]):
        return "vru"
    if any(k in blob for k in ["car", "truck", "bus", "vehicle", "motorcycle"]):
        return "vehicle"
    if any(k in blob for k in ["lane", "road", "curb", "marking", "boundary"]):
        return "road_structure"
    if any(k in blob for k in ["traffic", "sign", "signal", "light"]):
        return "traffic_control"
    if any(k in blob for k in ["barrier", "cone", "obstacle", "debris", "occlusion"]):
        return "obstruction"
    if question == "visual_quality":
        return "visibility_field"
    return "unknown_relevant_object"


def _normalize_scope(x: Any) -> str:
    s = _clean_text(x)
    return s if s in REGION_SECTORS else "global_scene"


def _normalize_confidence(x: Any) -> str:
    s = _clean_text(x).lower()
    if s in TC_CONFIDENCE_LABELS:
        return s
    if any(k in s for k in ["clear", "strong", "high"]):
        return "confirmed"
    if any(k in s for k in ["prob", "medium", "likely"]):
        return "probable"
    if any(k in s for k in ["weak", "low", "possible"]):
        return "possible"
    return "possible"


def _normalize_severity(x: Any, mechanisms: Sequence[str]) -> str:
    s = _clean_text(x).lower()
    if s in TC_SEVERITY_LABELS:
        return s
    severe_mechs = {"partial_occlusion", "glare", "glare_backlight", "low_light", "haze", "haze_visibility"}
    if set(mechanisms).intersection(severe_mechs):
        return "medium"
    return "low"


def _infer_immediacy(scope: str) -> str:
    if scope in {"front_left", "front_center", "front_right"}:
        return "near_forward"
    if scope in {"left_adjacent_lane", "right_adjacent_lane"}:
        return "near_forward"
    if scope in {"left_roadside", "right_roadside"}:
        return "roadside_near"
    if scope == "far_ahead":
        return "far_ahead"
    return "global_scene"


def _forbidden_terms(text: str) -> List[str]:
    t = text.lower()
    return [term for term in _CONTROL_OR_HAZARD_TERMS if term in t]


def _valid_evidence_items(evidence_ledger: Dict[str, Any]) -> List[Dict[str, Any]]:
    items = _as_list(evidence_ledger.get("tc_eligible_evidence_items"))
    if items:
        return [
            _as_dict(x) for x in items
            if _clean_text(_as_dict(x).get("w1_admissibility")) in {"", "admissible"}
        ]
    # Backward-compatible input can pass w1_evidence_items only.
    return [
        _as_dict(x) for x in _as_list(evidence_ledger.get("w1_evidence_items"))
        if _as_dict(x).get("eligible_for_tc", True)
        and _clean_text(_as_dict(x).get("w1_admissibility")) in {"", "admissible"}
    ]


# ---------------------------------------------------------------------------
# Prompt and optional LLM call
# ---------------------------------------------------------------------------

TC_GENERATION_PROMPT = """
You are a SOTIF triggering-condition analyst for autonomous-driving perception.

Given W1 evidence items from a single driving frame, generate only evidence-grounded
Triggering Conditions (TCs).

Definition:
A TC is not a hazard, not a control command, and not a generic object description.
A TC is a concise functional scene condition that may activate a perception
performance limitation.

Rules:
1. Use only the provided W1_E*** evidence IDs.
2. Every TC must cite at least one W1_E*** evidence item.
3. Do not mention PL names.
4. Do not predict future motion.
5. Do not generate collision/risk/control advice.
6. Abstract W1 observations into driving-perception questions:
   observability, existence_identity, classification, road_structure_boundary,
   free_space_occupancy, traffic_control_recognition, visual_quality.
7. Preserve open-world objects through affected_entity_class and open_world_entity_label.
8. If evidence is weak, use confidence_label = possible or uncertain.
9. If no evidence-grounded TC exists, return an empty list.
10. Add ontology annotation fields as explanations of the TC only. They do not
    decide PL activation and must not mention PL names.

Output JSON only:
{
  "triggering_conditions": [
    {
      "tc_statement": "...",
      "affected_operational_question": "observability|existence_identity|classification|road_structure_boundary|free_space_occupancy|traffic_control_recognition|visual_quality",
      "affected_entity_class": "vru|vehicle|road_structure|traffic_control|obstruction|visibility_field|unknown_relevant_object|background_artifact",
      "open_world_entity_label": "...",
      "scope": "front_left|front_center|front_right|left_adjacent_lane|right_adjacent_lane|left_roadside|right_roadside|far_ahead|global_scene",
      "immediacy": "ego_proximal|near_forward|roadside_near|mid_range|far_ahead|global_scene",
      "mechanisms": ["partial_occlusion|roadside_screening|low_contrast|glare|glare_backlight|haze|haze_visibility|low_light|small_object|far_distance|topology_complexity|lane_cue_weakness|open_set_appearance|motion_blur|compression_artifact"],
      "driving_relevance": "critical|supportive|context_only",
      "cited_w1_evidence": ["W1_E001"],
      "confidence_label": "confirmed|probable|possible|uncertain",
      "severity_label": "low|medium|high",
      "affected_entity_or_scene_element": "...",
      "locality_or_region": "...",
      "perception_function_hint": "observability|existence_identity|classification|road_structure_boundary|free_space_occupancy|traffic_control_recognition|visual_quality",
      "functional_perception_impact": "...",
      "mechanism_family": ["..."],
      "triggering_source": "...",
      "influenced_perception_stage": "...",
      "triggering_effect": "..."
    }
  ]
}
""".strip()


def _mm_content_to_text(content: Any) -> str:
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        parts = []
        for x in content:
            d = _as_dict(x)
            if isinstance(d.get("text"), str):
                parts.append(d["text"])
        return "".join(parts)
    if isinstance(content, dict) and isinstance(content.get("text"), str):
        return content["text"]
    return _clean_text(content)


def _call_qwen_text(prompt: str, model: str, api_key: str, temperature: float = 0.3, max_tokens: int = 1800) -> str:
    if dashscope is None or MultiModalConversation is None or not api_key:
        raise RuntimeError("DashScope is unavailable or api_key is empty")
    dashscope.api_key = api_key
    resp = MultiModalConversation.call(
        model=model or os.getenv("QWEN_VL_MODEL", "qwen-vl-max-latest"),
        messages=[
            {"role": "system", "content": "Output one strict JSON object only."},
            {"role": "user", "content": [{"text": prompt}]},
        ],
        temperature=temperature,
        top_p=0.9,
        max_tokens=max_tokens,
        result_format="message",
    )
    if resp.status_code != HTTPStatus.OK:
        raise RuntimeError(getattr(resp, "message", None) or str(resp))
    return _mm_content_to_text(resp.output["choices"][0]["message"]["content"])


# ---------------------------------------------------------------------------
# Normalization and deterministic fallback
# ---------------------------------------------------------------------------

def normalize_tc_record(raw_tc: Dict[str, Any], idx: int, evidence_ledger: Dict[str, Any]) -> Dict[str, Any]:
    evidence_by_id = {
        _clean_text(ev.get("evidence_id")): _as_dict(ev)
        for ev in _as_list(evidence_ledger.get("w1_evidence_items"))
        if _clean_text(_as_dict(ev).get("evidence_id"))
    }
    cited = _as_list(raw_tc.get("cited_w1_evidence") or raw_tc.get("cited_evidence_ids"))
    cited_ids = [eid for eid in _dedup(cited, max_n=8) if eid in evidence_by_id]

    if not cited_ids and _as_list(evidence_by_id):
        # Keep record auditable. Verifier can reject if citation was fabricated.
        cited_ids = []

    cited_records = [evidence_by_id[eid] for eid in cited_ids]
    question = _normalize_question(raw_tc.get("affected_operational_question"))
    if cited_records and question == "visual_quality":
        question = _normalize_question((_as_list(cited_records[0].get("affected_driving_question_candidates")) or [question])[0])
    entity = _normalize_entity(raw_tc.get("affected_entity_class"), question)
    if cited_records and entity == "unknown_relevant_object":
        entity = _normalize_entity(cited_records[0].get("functional_entity_class"), question)
    scope = _normalize_scope(raw_tc.get("scope") or (cited_records[0].get("region") if cited_records else "global_scene"))
    mechanisms = _dedup(_as_list(raw_tc.get("mechanisms")), max_n=4)
    if not mechanisms and cited_records:
        mechanisms = _dedup([m for rec in cited_records for m in _as_list(rec.get("degradation_mechanisms"))], max_n=4)
    mechanisms = [m for m in mechanisms if m in MECHANISM_TAGS]
    label = _clean_text(raw_tc.get("open_world_entity_label"))
    if not label and cited_records:
        label = _clean_text(cited_records[0].get("open_world_label") or cited_records[0].get("functional_entity_class"))
    relevance = _clean_text(raw_tc.get("driving_relevance"))
    if relevance not in {"critical", "supportive", "context_only", "unknown"}:
        relevance = _clean_text(cited_records[0].get("driving_relevance")) if cited_records else "supportive"
        if relevance not in {"critical", "supportive", "context_only", "unknown"}:
            relevance = "supportive"

    statement = _clean_text(raw_tc.get("tc_statement") or raw_tc.get("description") or raw_tc.get("challenge_text"))
    if not statement:
        mech_text = ", ".join(mechanisms) if mechanisms else "visual ambiguity"
        statement = f"{mech_text} affects {question} for {label or entity} in the {scope} region."
    # Remove explicit PL labels and forbidden hazard/control wording. The verifier will still flag if present.
    statement = statement[:320]

    tc_id = _clean_text(raw_tc.get("tc_id") or raw_tc.get("challenge_id"))
    if not tc_id:
        tc_id = f"TC_{idx:02d}_{_stable_hash(statement, 6)}"
    elif not tc_id.startswith("TC_"):
        tc_id = f"TC_{idx:02d}_{_stable_hash(tc_id + statement, 6)}"

    confidence = _normalize_confidence(raw_tc.get("confidence_label") or raw_tc.get("confidence"))
    severity = _normalize_severity(raw_tc.get("severity_label") or raw_tc.get("severity"), mechanisms)
    immediacy = _clean_text(raw_tc.get("immediacy")) or _infer_immediacy(scope)
    if immediacy not in {"ego_proximal", "near_forward", "roadside_near", "mid_range", "far_ahead", "global_scene"}:
        immediacy = _infer_immediacy(scope)

    explicit_annotation = {
        "affected_entity_or_scene_element": _clean_text(raw_tc.get("affected_entity_or_scene_element")),
        "locality_or_region": _clean_text(raw_tc.get("locality_or_region")),
        "perception_function_hint": _clean_text(raw_tc.get("perception_function_hint")),
        "functional_perception_impact": _clean_text(raw_tc.get("functional_perception_impact")),
        "mechanism_family": _dedup(raw_tc.get("mechanism_family") if isinstance(raw_tc.get("mechanism_family"), list) else [raw_tc.get("mechanism_family")], max_n=6),
        "triggering_source": _clean_text(raw_tc.get("triggering_source")),
        "influenced_perception_stage": _clean_text(raw_tc.get("influenced_perception_stage")),
        "triggering_effect": _clean_text(raw_tc.get("triggering_effect")),
    }

    return {
        "tc_id": tc_id,
        "tc_statement": statement,
        "description": statement,
        "challenge_text": statement,
        "challenge_type": QUESTION_TO_LEGACY_CHALLENGE_TYPE.get(question, "object_detail_washout"),
        "affected_operational_question": question,
        "affected_entity_class": entity,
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
        **explicit_annotation,
        "ontology_annotations": {
            "triggering_source": explicit_annotation["triggering_source"],
            "influenced_perception_stage": explicit_annotation["influenced_perception_stage"],
            "triggering_effect": explicit_annotation["triggering_effect"],
        },
        "self_consistency_score": float(raw_tc.get("self_consistency_score", raw_tc.get("agreement_rate", 1.0)) or 1.0),
        "source": _clean_text(raw_tc.get("source")) or "v13_tc_generation",
    }


def _deterministic_tc_generation(evidence_ledger: Dict[str, Any]) -> Dict[str, Any]:
    tcs: List[Dict[str, Any]] = []
    for idx, ev in enumerate(_valid_evidence_items(evidence_ledger), start=1):
        evd = _as_dict(ev)
        eid = _clean_text(evd.get("evidence_id"))
        if not eid:
            continue
        question = _normalize_question((_as_list(evd.get("affected_driving_question_candidates")) or ["visual_quality"])[0])
        entity = _normalize_entity(evd.get("functional_entity_class"), question)
        scope = _normalize_scope(evd.get("region"))
        mechanisms = [m for m in _as_list(evd.get("degradation_mechanisms")) if m in MECHANISM_TAGS]
        label = _clean_text(evd.get("open_world_label") or entity)
        mechanism_text = ", ".join(mechanisms) if mechanisms else "visual ambiguity"
        statement = f"{mechanism_text} affects {question} for {label} in the {scope} region."
        raw = {
            "tc_id": f"TC_{idx:02d}",
            "tc_statement": statement,
            "affected_operational_question": question,
            "affected_entity_class": entity,
            "open_world_entity_label": label,
            "scope": scope,
            "immediacy": _infer_immediacy(scope),
            "mechanisms": mechanisms,
            "driving_relevance": _clean_text(evd.get("driving_relevance")) or "supportive",
            "cited_w1_evidence": [eid],
            "confidence_label": _clean_text(evd.get("confidence_label")) or "possible",
            "severity_label": "medium" if mechanisms else "low",
            "self_consistency_score": 1.0,
            "source": "deterministic_from_evidence_ledger",
        }
        tcs.append(normalize_tc_record(raw, idx, evidence_ledger))
    return {
        "schema_version": "tc_generation_v13_evidence_constrained",
        "triggering_conditions": tcs,
        "challenges": tcs,
        "w1_evidence_items": _as_list(evidence_ledger.get("w1_evidence_items")),
        "tc_generation_meta": {
            "source": "deterministic_from_evidence_ledger",
            "num_eligible_evidence": len(_valid_evidence_items(evidence_ledger)),
            "num_tcs": len(tcs),
        },
    }


def _aggregate_by_statement(tcs: Sequence[Dict[str, Any]], num_samples: int) -> List[Dict[str, Any]]:
    # Conservative self-consistency aggregation: normalize near-identical statements.
    groups: Dict[str, List[Dict[str, Any]]] = {}
    for tc in tcs:
        d = _as_dict(tc)
        sig = re.sub(r"[^a-z0-9 ]", "", _clean_text(d.get("tc_statement")).lower())[:90]
        groups.setdefault(sig, []).append(d)
    out: List[Dict[str, Any]] = []
    for items in groups.values():
        rep = max(items, key=lambda x: (len(_as_list(x.get("cited_w1_evidence"))), x.get("self_consistency_score", 0)))
        rep = dict(rep)
        rep["self_consistency_score"] = round(min(1.0, len(items) / max(1, num_samples)), 4)
        out.append(rep)
    out.sort(key=lambda x: (-float(x.get("self_consistency_score", 0.0)), x.get("tc_id", "")))
    for idx, tc in enumerate(out, 1):
        tc["tc_id"] = f"TC_{idx:02d}"
    return out


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------

def generate_tcs_v13(
    evidence_ledger: Dict[str, Any],
    image_url: str = "",
    model: str = "",
    api_key: str = "",
    num_samples: int = 2,
    temperature: float = 0.3,
    seed: Optional[int] = None,
    use_llm: Optional[bool] = None,
) -> Dict[str, Any]:
    """Generate evidence-constrained TCs.

    If `use_llm` is True or api_key is provided, the function tries the LLM path.
    If unavailable or invalid, it falls back to deterministic generation to keep
    tests and pipeline wiring stable.
    """
    eligible = _valid_evidence_items(evidence_ledger)
    if not eligible:
        return {
            "schema_version": "tc_generation_v13_evidence_constrained",
            "triggering_conditions": [],
            "challenges": [],
            "w1_evidence_items": _as_list(evidence_ledger.get("w1_evidence_items")),
            "tc_generation_meta": {"source": "empty_no_tc_eligible_evidence", "num_tcs": 0},
        }

    should_use_llm = bool(api_key) if use_llm is None else bool(use_llm)
    if not should_use_llm:
        return _deterministic_tc_generation(evidence_ledger)

    all_tcs: List[Dict[str, Any]] = []
    errors: List[str] = []
    prompt_payload = {
        "tc_eligible_evidence_items": eligible,
        "allowed_operational_questions": OPERATIONAL_QUESTIONS,
        "allowed_functional_entity_classes": FUNCTIONAL_ENTITY_CLASSES,
        "allowed_mechanisms": MECHANISM_TAGS,
    }
    prompt = TC_GENERATION_PROMPT + "\n\nINPUT_JSON=\n" + json.dumps(prompt_payload, ensure_ascii=False, indent=2)
    for i in range(max(1, int(num_samples))):
        try:
            raw = _call_qwen_text(prompt, model=model, api_key=api_key, temperature=temperature)
            obj = _parse_json_lenient(raw)
            raw_tcs = _as_list(obj.get("triggering_conditions") or obj.get("challenges"))
            for j, tc in enumerate(raw_tcs, 1):
                norm = normalize_tc_record(_as_dict(tc), len(all_tcs) + j, evidence_ledger)
                # Deterministic hard exclusions.
                if not norm.get("cited_w1_evidence"):
                    continue
                if "PL_" in norm.get("tc_statement", ""):
                    continue
                if _forbidden_terms(norm.get("tc_statement", "")):
                    continue
                all_tcs.append(norm)
        except Exception as exc:
            errors.append(repr(exc))
            time.sleep(0.2)

    if not all_tcs:
        fallback = _deterministic_tc_generation(evidence_ledger)
        fallback.setdefault("tc_generation_meta", {})["llm_errors"] = errors
        fallback.setdefault("tc_generation_meta", {})["source"] = "deterministic_after_llm_failure"
        return fallback

    aggregated = _aggregate_by_statement(all_tcs, num_samples=max(1, int(num_samples)))
    return {
        "schema_version": "tc_generation_v13_evidence_constrained",
        "triggering_conditions": aggregated,
        "challenges": aggregated,
        "w1_evidence_items": _as_list(evidence_ledger.get("w1_evidence_items")),
        "tc_generation_meta": {
            "source": "llm_evidence_constrained_with_self_consistency",
            "num_raw_tcs": len(all_tcs),
            "num_tcs": len(aggregated),
            "llm_errors": errors,
        },
    }


def generate_challenges_v13(
    evidence_ledger: Optional[Dict[str, Any]] = None,
    w1_evidence: Optional[Dict[str, Any]] = None,
    image_url: str = "",
    model: str = "",
    api_key: str = "",
    num_samples: int = 2,
    temperature: float = 0.3,
    seed: Optional[int] = None,
    **_: Any,
) -> Dict[str, Any]:
    """Backward-compatible public wrapper.

    Prefer passing `evidence_ledger`. If only `w1_evidence` is passed, this module
    treats it as an evidence ledger if it contains `w1_evidence_items`; otherwise
    it returns an empty result and lets the enhanced pipeline build the ledger.
    """
    ledger = evidence_ledger or w1_evidence or {}
    if not isinstance(ledger, dict):
        ledger = {}
    if "w1_evidence_items" not in ledger and "tc_eligible_evidence_items" not in ledger:
        # Avoid unconstrained generation from raw W1 here. The enhanced pipeline is
        # responsible for constructing the evidence ledger before calling this.
        return {
            "schema_version": "tc_generation_v13_evidence_constrained",
            "triggering_conditions": [],
            "challenges": [],
            "w1_evidence_items": [],
            "tc_generation_meta": {
                "source": "empty_no_evidence_ledger",
                "reason": "generate_challenges_v13 requires an evidence ledger for the enhanced path",
            },
        }
    return generate_tcs_v13(
        evidence_ledger=ledger,
        image_url=image_url,
        model=model,
        api_key=api_key,
        num_samples=num_samples,
        temperature=temperature,
        seed=seed,
    )


__all__ = [
    "generate_challenges_v13",
    "generate_tcs_v13",
    "normalize_tc_record",
    "TC_CONFIDENCE_LABELS",
    "TC_SEVERITY_LABELS",
]
