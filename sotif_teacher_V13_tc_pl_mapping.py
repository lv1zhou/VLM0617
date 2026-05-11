#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
SOTIF Teacher V13 - TC to PL Mapping with Admissibility Gate
===========================================================

Purpose
-------
Map evidence-grounded Triggering Conditions (TCs) to a fixed PL ontology.
This module prevents unrestricted LLM mapping by first applying a deterministic
admissibility gate. The LLM, if enabled, can only judge relevance within the
admissible candidate PL set.

Primary functions
-----------------
    map_tc_to_pl_v13(...)
    generate_pl_hypotheses_v13(...)

Compatibility
-------------
The function signatures accept both legacy arguments (`challenges`,
`w1_evidence_items`) and enhanced arguments (`tcs`, `evidence_ledger`,
`admissibility_candidates`).
"""

from __future__ import annotations

import json
import os
import re
import statistics
import time
from http import HTTPStatus
from typing import Any, Dict, List, Optional, Sequence, Tuple

try:  # Optional runtime dependency.
    import dashscope  # type: ignore
    from dashscope import MultiModalConversation  # type: ignore
except Exception:  # pragma: no cover
    dashscope = None
    MultiModalConversation = None


PL_DEFS_V13: Dict[str, str] = {
    "PL_object_existence_detection_limitation": "Limitation in detecting whether a driving-relevant object exists.",
    "PL_object_classification_limitation": "Limitation in assigning a reliable semantic class to a visible object.",
    "PL_vru_observability_limitation": "Limitation in observing vulnerable road users due to visibility, occlusion, or low-detail conditions.",
    "PL_road_structure_perception_limitation": "Limitation in perceiving lane boundaries, drivable-area boundaries, free space, or road topology.",
    "PL_traffic_control_recognition_limitation": "Limitation in recognizing or interpreting traffic-control cues.",
    "PL_scene_visibility_quality_limitation": "Auxiliary limitation for insufficient scene or local visual quality.",
}

# Legacy aliases from the uploaded V13 documents.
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

TC_PL_RELEVANCE_LABELS: Dict[str, str] = {
    "strong": "Direct causal or functional relation; primary PL candidate.",
    "moderate": "Contributing relation; secondary PL candidate.",
    "weak": "Marginal relation; exclude from activation.",
    "none": "No meaningful relation; exclude from activation.",
}

CONFIDENCE_TO_SCORE = {
    "confirmed": 1.0,
    "probable": 0.75,
    "possible": 0.50,
    "uncertain": 0.20,
}

QUESTION_TO_CANDIDATE_PLS: Dict[str, List[str]] = {
    "observability": ["PL_vru_observability_limitation", "PL_object_existence_detection_limitation"],
    "existence_identity": ["PL_object_existence_detection_limitation"],
    "classification": ["PL_object_classification_limitation"],
    "road_structure_boundary": ["PL_road_structure_perception_limitation"],
    "free_space_occupancy": ["PL_road_structure_perception_limitation", "PL_object_existence_detection_limitation"],
    "traffic_control_recognition": ["PL_traffic_control_recognition_limitation"],
    "visual_quality": ["PL_scene_visibility_quality_limitation"],
}


# ---------------------------------------------------------------------------
# Helpers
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


def _canonical_pl_key(pl_key: str) -> str:
    key = _clean_text(pl_key)
    return PL_ALIAS_TO_CANONICAL.get(key, key)


def _legacy_pl_key(pl_key: str, prefer_legacy: bool = False) -> str:
    canonical = _canonical_pl_key(pl_key)
    return CANONICAL_TO_LEGACY.get(canonical, canonical) if prefer_legacy else canonical


def _tc_id(tc: Dict[str, Any]) -> str:
    return _clean_text(tc.get("tc_id") or tc.get("challenge_id"))


def _tc_text(tc: Dict[str, Any]) -> str:
    return _clean_text(tc.get("tc_statement") or tc.get("description") or tc.get("challenge_text"))


def _confidence_score(label: str) -> float:
    return CONFIDENCE_TO_SCORE.get(_clean_text(label), 0.5)


def _extract_admissibility_candidates(admissibility_candidates: Any, tc_id: str) -> List[Dict[str, Any]]:
    if isinstance(admissibility_candidates, dict):
        # Enhanced evidence pipeline format.
        if "admissibility_by_tc" in admissibility_candidates:
            by_tc = admissibility_candidates.get("admissibility_by_tc")
            if isinstance(by_tc, dict):
                rec = _as_dict(by_tc.get(tc_id))
                return [_as_dict(x) for x in _as_list(rec.get("candidate_pls"))]
            for rec in _as_list(by_tc):
                rd = _as_dict(rec)
                if _clean_text(rd.get("tc_id")) == tc_id:
                    return [_as_dict(x) for x in _as_list(rd.get("candidate_pls"))]
        # Direct map format: {tc_id: [candidates]}
        if tc_id in admissibility_candidates:
            return [_as_dict(x) for x in _as_list(admissibility_candidates.get(tc_id))]
        # List-like under candidates.
        for rec in _as_list(admissibility_candidates.get("tc_pl_candidates")):
            rd = _as_dict(rec)
            if _clean_text(rd.get("tc_id")) == tc_id:
                return [_as_dict(x) for x in _as_list(rd.get("candidate_pls"))]
    return []


# ---------------------------------------------------------------------------
# Deterministic admissibility gate
# ---------------------------------------------------------------------------

def build_admissible_pl_candidates_for_tc(tc: Dict[str, Any]) -> Dict[str, Any]:
    """Build PL candidates from TC fields before any LLM relevance judgment."""
    d = _as_dict(tc)
    tc_id = _tc_id(d)
    question = _clean_text(d.get("affected_operational_question"))
    entity = _clean_text(d.get("affected_entity_class"))
    mechanisms = set(_as_list(d.get("mechanisms")))
    relevance = _clean_text(d.get("driving_relevance"))

    candidate_keys = list(QUESTION_TO_CANDIDATE_PLS.get(question, []))
    candidate_pls: List[Dict[str, Any]] = []
    rejected_pls: List[Dict[str, Any]] = []

    for pl_key in PL_DEFS_V13:
        allowed_by_question = pl_key in candidate_keys
        reason_parts: List[str] = []
        if allowed_by_question:
            reason_parts.append(f"question={question}")
        else:
            rejected_pls.append({
                "pl_key": pl_key,
                "canonical_pl_key": pl_key,
                "admissibility_pass": False,
                "gate_reason": f"TC operational question '{question}' does not admit {pl_key}",
            })
            continue

        # Entity/mechanism refinements. These do not overrule the main question
        # gate unless the match is clearly nonsensical.
        pass_gate = True
        if pl_key == "PL_vru_observability_limitation":
            pass_gate = entity in {"vru", "unknown_relevant_object"} and question == "observability"
            reason_parts.append(f"entity={entity}")
        elif pl_key == "PL_traffic_control_recognition_limitation":
            pass_gate = entity == "traffic_control" and question == "traffic_control_recognition"
            reason_parts.append(f"entity={entity}")
        elif pl_key == "PL_road_structure_perception_limitation":
            pass_gate = question in {"road_structure_boundary", "free_space_occupancy"} and entity in {"road_structure", "obstruction", "unknown_relevant_object"}
            reason_parts.append(f"entity={entity}")
        elif pl_key == "PL_object_classification_limitation":
            pass_gate = question == "classification"
        elif pl_key == "PL_object_existence_detection_limitation":
            pass_gate = question in {"existence_identity", "observability", "free_space_occupancy"} and entity not in {"background_artifact", "visibility_field"}
            reason_parts.append(f"entity={entity}")
        elif pl_key == "PL_scene_visibility_quality_limitation":
            # Auxiliary only. Do not allow context-only TCs to activate concrete PLs.
            pass_gate = bool(mechanisms) and question == "visual_quality"
            reason_parts.append("auxiliary_visual_quality")

        if relevance == "context_only":
            pass_gate = False
            reason_parts.append("context_only_tc")

        rec = {
            "pl_key": pl_key,
            "canonical_pl_key": pl_key,
            "admissibility_pass": bool(pass_gate),
            "gate_reason": " + ".join(reason_parts) if reason_parts else "admissibility gate passed",
        }
        if pass_gate:
            candidate_pls.append(rec)
        else:
            rejected_pls.append(rec)

    return {
        "tc_id": tc_id,
        "candidate_pls": candidate_pls,
        "rejected_pls": rejected_pls,
    }


def build_admissibility_for_tcs(tcs: Sequence[Dict[str, Any]]) -> Dict[str, Any]:
    records = [build_admissible_pl_candidates_for_tc(_as_dict(tc)) for tc in tcs]
    return {
        "schema_version": "pl_admissibility_gate_v13",
        "tc_pl_candidates": records,
        "admissibility_by_tc": {_clean_text(r.get("tc_id")): r for r in records},
        "summary": {
            "num_tcs": len(records),
            "num_candidate_links": sum(len(_as_list(r.get("candidate_pls"))) for r in records),
            "num_rejected_links": sum(len(_as_list(r.get("rejected_pls"))) for r in records),
        },
    }


def _deterministic_relevance(tc: Dict[str, Any], pl_key: str) -> Tuple[str, str]:
    pl = _canonical_pl_key(pl_key)
    question = _clean_text(tc.get("affected_operational_question"))
    entity = _clean_text(tc.get("affected_entity_class"))
    confidence = _clean_text(tc.get("confidence_label") or tc.get("confidence"))
    mechanisms = set(_as_list(tc.get("mechanisms")))

    if confidence == "uncertain":
        return "weak", "TC confidence is uncertain"
    if pl == "PL_vru_observability_limitation" and question == "observability" and entity == "vru":
        return "strong", "VRU observability is directly affected"
    if pl == "PL_traffic_control_recognition_limitation" and question == "traffic_control_recognition" and entity == "traffic_control":
        return "strong", "Traffic-control recognition is directly affected"
    if pl == "PL_road_structure_perception_limitation" and question in {"road_structure_boundary", "free_space_occupancy"}:
        return ("strong" if entity == "road_structure" else "moderate"), "Road/free-space perception is affected"
    if pl == "PL_object_existence_detection_limitation" and question in {"existence_identity", "observability", "free_space_occupancy"}:
        return ("strong" if question == "existence_identity" else "moderate"), "Object existence or occupancy evidence is affected"
    if pl == "PL_object_classification_limitation" and question == "classification":
        return "strong", "Object classification is directly affected"
    if pl == "PL_scene_visibility_quality_limitation" and question == "visual_quality":
        return ("moderate" if mechanisms else "weak"), "Visual-quality degradation contributes as auxiliary evidence"
    return "weak", "Only a weak relation was found by deterministic relevance rules"


# ---------------------------------------------------------------------------
# Optional LLM relevance judge
# ---------------------------------------------------------------------------

RELEVANCE_PROMPT = """
You are a SOTIF TC-to-PL relevance judge.

Given one TC and a pre-filtered list of admissible PL candidates, assign a
relevance_label for each candidate:
- strong: direct causal or functional relation
- moderate: contributing relation
- weak: marginal relation
- none: no relation

Rules:
1. Judge only the given candidate PLs. Do not introduce new PLs.
2. Do not map context-only TCs to PLs.
3. Output JSON only.

Output:
{
  "mapped_pls": [
    {"pl_key": "...", "relevance_label": "strong|moderate|weak|none", "reasoning": "..."}
  ]
}
""".strip()


def _mm_content_to_text(content: Any) -> str:
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        return "".join(_clean_text(_as_dict(x).get("text")) for x in content if _as_dict(x).get("text"))
    if isinstance(content, dict):
        return _clean_text(content.get("text"))
    return _clean_text(content)


def _extract_first_json(text: str) -> Dict[str, Any]:
    t = _clean_text(text)
    t = re.sub(r"^```(?:json)?\s*", "", t, flags=re.I)
    t = re.sub(r"\s*```$", "", t)
    start = t.find("{")
    if start < 0:
        return {}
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
                    try:
                        return json.loads(re.sub(r",\s*([}\]])", r"\1", t[start:i + 1]))
                    except Exception:
                        return {}
    return {}


def _call_llm_relevance(tc: Dict[str, Any], candidates: List[Dict[str, Any]], model: str, api_key: str, temperature: float) -> List[Dict[str, Any]]:
    if dashscope is None or MultiModalConversation is None or not api_key:
        raise RuntimeError("DashScope unavailable or api_key empty")
    dashscope.api_key = api_key
    payload = {
        "tc": tc,
        "candidate_pls": candidates,
        "pl_definitions": {c.get("pl_key"): PL_DEFS_V13.get(_canonical_pl_key(_clean_text(c.get("pl_key"))), "") for c in candidates},
    }
    prompt = RELEVANCE_PROMPT + "\n\nINPUT_JSON=\n" + json.dumps(payload, ensure_ascii=False, indent=2)
    resp = MultiModalConversation.call(
        model=model or os.getenv("QWEN_VL_MODEL", "qwen-vl-max-latest"),
        messages=[
            {"role": "system", "content": "Output one strict JSON object only."},
            {"role": "user", "content": [{"text": prompt}]},
        ],
        temperature=temperature,
        top_p=0.9,
        max_tokens=1200,
        result_format="message",
    )
    if resp.status_code != HTTPStatus.OK:
        raise RuntimeError(getattr(resp, "message", None) or str(resp))
    obj = _extract_first_json(_mm_content_to_text(resp.output["choices"][0]["message"]["content"]))
    return [_as_dict(x) for x in _as_list(obj.get("mapped_pls"))]


# ---------------------------------------------------------------------------
# Public mapping and PL activation
# ---------------------------------------------------------------------------

def map_tc_to_pl_v13(
    challenges: Optional[List[Dict[str, Any]]] = None,
    tcs: Optional[List[Dict[str, Any]]] = None,
    w1_evidence_items: Optional[List[Dict[str, Any]]] = None,
    evidence_ledger: Optional[Dict[str, Any]] = None,
    admissibility_candidates: Optional[Dict[str, Any]] = None,
    image_url: str = "",
    model: str = "",
    api_key: str = "",
    temperature: float = 0.05,
    seed: Optional[int] = None,
    use_llm: Optional[bool] = None,
    prefer_legacy_pl_keys: bool = False,
    **_: Any,
) -> List[Dict[str, Any]]:
    """Map TCs to PLs, restricted by admissibility candidates.

    Returns legacy-compatible list:
    [
      {"tc_id": "TC_01", "tc_description": "...", "tc_confidence": "probable", "mapped_pls": [...]}
    ]
    """
    tc_list = [_as_dict(x) for x in (tcs if tcs is not None else (challenges or []))]
    if admissibility_candidates is None:
        admissibility_candidates = build_admissibility_for_tcs(tc_list)

    results: List[Dict[str, Any]] = []
    should_use_llm = bool(api_key) if use_llm is None else bool(use_llm)

    for tc in tc_list:
        tc_id = _tc_id(tc)
        candidates = _extract_admissibility_candidates(admissibility_candidates, tc_id)
        candidates = [c for c in candidates if _as_dict(c).get("admissibility_pass", True)]
        mapped_pls: List[Dict[str, Any]] = []

        llm_pls: List[Dict[str, Any]] = []
        if should_use_llm and candidates:
            try:
                llm_pls = _call_llm_relevance(tc, candidates, model=model, api_key=api_key, temperature=temperature)
            except Exception:
                llm_pls = []

        by_pl = {_canonical_pl_key(_clean_text(x.get("pl_key"))): _as_dict(x) for x in llm_pls}
        for cand in candidates:
            canonical = _canonical_pl_key(_clean_text(cand.get("pl_key") or cand.get("canonical_pl_key")))
            llm_rec = by_pl.get(canonical, {})
            relevance = _clean_text(llm_rec.get("relevance_label") or llm_rec.get("relevance"))
            reasoning = _clean_text(llm_rec.get("reasoning"))
            if relevance not in TC_PL_RELEVANCE_LABELS:
                relevance, reasoning2 = _deterministic_relevance(tc, canonical)
                reasoning = reasoning or reasoning2
            if relevance in {"strong", "moderate"}:
                out_key = _legacy_pl_key(canonical, prefer_legacy=prefer_legacy_pl_keys)
                mapped_pls.append({
                    "pl_key": out_key,
                    "canonical_pl_key": canonical,
                    "relevance_label": relevance,
                    "reasoning": reasoning or _clean_text(cand.get("gate_reason")),
                    "role": "primary" if relevance == "strong" else "secondary",
                    "admissibility_pass": True,
                    "gate_reason": _clean_text(cand.get("gate_reason")),
                })

        results.append({
            "tc_id": tc_id,
            "tc_description": _tc_text(tc),
            "tc_confidence": _clean_text(tc.get("confidence_label") or tc.get("confidence")),
            "mapped_pls": mapped_pls,
        })
    return results


def generate_pl_hypotheses_v13(tc_pl_mappings: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    """Generate PL hypotheses using discrete activation rules.

    Activation:
    - >=1 strong TC activates the PL.
    - >=2 moderate TCs activate the PL.
    - weak/none are never included because map_tc_to_pl_v13 filters them out.
    """
    by_pl: Dict[str, Dict[str, Any]] = {}
    for mapping in _as_list(tc_pl_mappings):
        md = _as_dict(mapping)
        tc_id = _clean_text(md.get("tc_id"))
        tc_desc = _clean_text(md.get("tc_description"))
        tc_conf = _clean_text(md.get("tc_confidence"))
        for pl in _as_list(md.get("mapped_pls")):
            pd = _as_dict(pl)
            pl_key = _clean_text(pd.get("pl_key"))
            relevance = _clean_text(pd.get("relevance_label"))
            if not pl_key or relevance not in {"strong", "moderate"}:
                continue
            rec = by_pl.setdefault(pl_key, {
                "pl_key": pl_key,
                "pl_description": PL_DEFS_V13.get(_canonical_pl_key(pl_key), ""),
                "supporting_tcs": [],
                "primary_tcs": [],
                "secondary_tcs": [],
            })
            tc_rec = {
                "tc_id": tc_id,
                "tc_description": tc_desc,
                "tc_confidence": tc_conf,
                "relevance_label": relevance,
                "reasoning": _clean_text(pd.get("reasoning")),
            }
            rec["supporting_tcs"].append(tc_rec)
            if relevance == "strong":
                rec["primary_tcs"].append(tc_rec)
            else:
                rec["secondary_tcs"].append(tc_rec)

    out: List[Dict[str, Any]] = []
    for pl_key, rec in by_pl.items():
        strong = _as_list(rec.get("primary_tcs"))
        moderate = _as_list(rec.get("secondary_tcs"))
        if len(strong) < 1 and len(moderate) < 2:
            continue
        scores = [_confidence_score(_clean_text(tc.get("tc_confidence"))) for tc in _as_list(rec.get("supporting_tcs"))]
        rec["activation_reason"] = f"{len(strong)} strong-relevance TC(s), {len(moderate)} moderate-relevance TC(s)"
        rec["tc_count"] = len(_as_list(rec.get("supporting_tcs")))
        rec["average_tc_confidence"] = round(statistics.mean(scores), 4) if scores else 0.0
        out.append(rec)
    out.sort(key=lambda x: (-float(x.get("average_tc_confidence", 0.0)), x.get("pl_key", "")))
    return out


__all__ = [
    "PL_DEFS_V13",
    "TC_PL_RELEVANCE_LABELS",
    "build_admissible_pl_candidates_for_tc",
    "build_admissibility_for_tcs",
    "map_tc_to_pl_v13",
    "generate_pl_hypotheses_v13",
]
