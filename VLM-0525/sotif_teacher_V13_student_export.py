#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
SOTIF Teacher V13 - Enhanced Student Data Export Module
======================================================

Purpose
-------
Export compact student-training records from the evidence-grounded V13 pipeline.
The student is a boundary learner, not a narrative mimicker.

This file is intentionally backward-compatible with the uploaded V13 interface:
    export_student_structured_v13(w1_evidence, tc_pl_result, teacher_full, ...)
    export_student_reasoning_light_v13(tc_pl_result, teacher_full, ...)

Enhancements
------------
The structured record now supports:
- tc_pl_links
- evidence_graph
- evidence_reliability
- rejected_tcs
- rejected_tc_pl_links
- audit-support fields

No heavy dependency is required.
"""

from __future__ import annotations

import json
import os
import statistics
from typing import Any, Dict, List, Optional, Sequence, Tuple


CONFIDENCE_TO_SCORE = {
    "confirmed": 1.0,
    "probable": 0.75,
    "possible": 0.50,
    "uncertain": 0.20,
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


def _tc_id(tc: Dict[str, Any]) -> str:
    return _clean_text(tc.get("tc_id") or tc.get("challenge_id"))


def _tc_description(tc: Dict[str, Any]) -> str:
    return _clean_text(tc.get("tc_statement") or tc.get("description") or tc.get("challenge_text"))


def _confidence_score(label: Any) -> float:
    return CONFIDENCE_TO_SCORE.get(_clean_text(label), 0.5)


# ---------------------------------------------------------------------------
# Evidence graph and scene status
# ---------------------------------------------------------------------------

def build_evidence_graph_v13(
    active_tcs: Sequence[Dict[str, Any]],
    tc_pl_links: Sequence[Dict[str, Any]],
) -> Dict[str, List[str]]:
    graph: Dict[str, List[str]] = {}
    for tc in active_tcs:
        d = _as_dict(tc)
        tid = _tc_id(d)
        cited = _as_list(d.get("cited_w1_evidence") or d.get("cited_evidence_ids"))
        for eid_raw in cited:
            eid = _clean_text(eid_raw)
            if not eid:
                continue
            graph.setdefault(eid, [])
            if tid and tid not in graph[eid]:
                graph[eid].append(tid)
    for link in tc_pl_links:
        ld = _as_dict(link)
        tid = _clean_text(ld.get("tc_id"))
        pl_key = _clean_text(ld.get("pl_key"))
        if not tid or not pl_key:
            continue
        graph.setdefault(tid, [])
        if pl_key not in graph[tid]:
            graph[tid].append(pl_key)
    return graph


def _extract_active_tcs(tc_pl_result: Dict[str, Any]) -> List[Dict[str, Any]]:
    return [_as_dict(x) for x in _as_list(tc_pl_result.get("retained_tcs") or tc_pl_result.get("active_tcs") or tc_pl_result.get("challenges"))]


def _extract_rejected_tcs(tc_pl_result: Dict[str, Any]) -> List[Dict[str, Any]]:
    rejected = _as_list(tc_pl_result.get("rejected_tcs"))
    if rejected:
        return [_as_dict(x) for x in rejected]
    return []


def _extract_tc_pl_links(tc_pl_result: Dict[str, Any]) -> List[Dict[str, Any]]:
    links = _as_list(tc_pl_result.get("tc_pl_links"))
    if links:
        return [_as_dict(x) for x in links]
    # Backward-compatible extraction from tc_pl_mappings.
    out: List[Dict[str, Any]] = []
    for mapping in _as_list(tc_pl_result.get("tc_pl_mappings")):
        md = _as_dict(mapping)
        tc_id = _clean_text(md.get("tc_id"))
        for pl in _as_list(md.get("mapped_pls")):
            pd = _as_dict(pl)
            relevance = _clean_text(pd.get("relevance_label") or pd.get("relevance"))
            if relevance not in {"strong", "moderate"}:
                continue
            out.append({
                "tc_id": tc_id,
                "pl_key": _clean_text(pd.get("pl_key")),
                "relevance_label": relevance,
                "role": _clean_text(pd.get("role")) or ("primary" if relevance == "strong" else "secondary"),
                "admissibility_pass": bool(pd.get("admissibility_pass", True)),
                "gate_reason": _clean_text(pd.get("gate_reason")),
                "reasoning": _clean_text(pd.get("reasoning")),
            })
    return out


def _extract_rejected_tc_pl_links(tc_pl_result: Dict[str, Any]) -> List[Dict[str, Any]]:
    return [_as_dict(x) for x in _as_list(tc_pl_result.get("rejected_tc_pl_links"))]


def _determine_scene_status_v13(
    w1_evidence: Dict[str, Any],
    active_tcs: Sequence[Dict[str, Any]],
    pl_hypotheses: Sequence[Dict[str, Any]],
    teacher_full: Dict[str, Any],
    rejected_tcs: Optional[Sequence[Dict[str, Any]]] = None,
) -> Tuple[str, bool, str, str]:
    rejected_tcs = rejected_tcs or []
    ledger_meta = _as_dict(_as_dict(w1_evidence).get("ledger_meta"))
    num_tc_eligible = int(ledger_meta.get("num_tc_eligible", 0) or 0)

    if not active_tcs:
        # Backward-compatible clean-scene check.
        degradation_tags = _as_list(_as_dict(w1_evidence).get("degradation_tags"))
        rare_tags = _as_list(_as_dict(w1_evidence).get("rare_tags"))
        if num_tc_eligible == 0 and not degradation_tags and not rare_tags:
            return "clean", True, "clean_scene", "No TC-eligible degraded driving-relevant W1 evidence was detected"
        if rejected_tcs:
            return "uncertain", True, "tc_verification_failed", f"{len(rejected_tcs)} TC(s) were generated but rejected by evidence verification"
        return "uncertain", True, "no_tc_generated", "W1 evidence exists but no retained TC was generated"

    if not pl_hypotheses:
        return "non_clean", True, "no_pl_activated", f"{len(active_tcs)} retained TC(s), but no PL was activated"

    distillation_seed = _as_dict(teacher_full.get("distillation_seed"))
    quality_gate = _as_dict(distillation_seed.get("quality_gate"))
    if quality_gate and quality_gate.get("grounding_pass") is False:
        return "non_clean", True, "verification_failed", f"{len(pl_hypotheses)} PL(s) proposed but teacher quality gate reports grounding_pass=False"

    return "non_clean", False, "none", f"{len(active_tcs)} retained TC(s) activated {len(pl_hypotheses)} PL(s)"


# ---------------------------------------------------------------------------
# Export tuple extraction
# ---------------------------------------------------------------------------

def _build_export_tuples_v13(pl_hypotheses: Sequence[Dict[str, Any]], teacher_full: Dict[str, Any]) -> List[Dict[str, Any]]:
    out: List[Dict[str, Any]] = []
    distillation_seed = _as_dict(teacher_full.get("distillation_seed"))
    retained_exports = _as_list(distillation_seed.get("retained_exports"))
    active_pls = {_clean_text(_as_dict(pl).get("pl_key")) for pl in pl_hypotheses if _clean_text(_as_dict(pl).get("pl_key"))}

    for export in retained_exports:
        ed = _as_dict(export)
        pl_key = _clean_text(ed.get("pl_key"))
        if active_pls and pl_key and pl_key not in active_pls:
            # Keep if canonical/student-key naming does not match? Conservative: skip only exact mismatch when active list exists.
            continue
        out.append({
            "pl_key": pl_key,
            "target": ed.get("export_target", ed.get("target", "")),
            "scope": ed.get("export_scope", ed.get("scope", "")),
            "immediacy": ed.get("export_immediacy", ed.get("immediacy", "")),
            "mechanisms": ed.get("export_mechanisms", ed.get("mechanisms", [])),
            "confidence": ed.get("export_confidence", ed.get("confidence", 0.0)),
        })

    if not out:
        # Placeholder keeps PL traceability when teacher_full has no retained export.
        for pl in pl_hypotheses:
            pd = _as_dict(pl)
            first_tc = _as_dict((_as_list(pd.get("primary_tcs")) or _as_list(pd.get("supporting_tcs")) or [{}])[0])
            out.append({
                "pl_key": _clean_text(pd.get("pl_key")),
                "target": "",
                "scope": "",
                "immediacy": "",
                "mechanisms": [],
                "confidence": round(float(pd.get("average_tc_confidence", 0.0) or 0.0), 3),
                "export_note": "No retained teacher export tuple was available; placeholder kept for traceability.",
                "source_tc_id": _clean_text(first_tc.get("tc_id")),
            })
    return out


# ---------------------------------------------------------------------------
# Public structured and reasoning export
# ---------------------------------------------------------------------------

def export_student_structured_v13(
    w1_evidence: Dict[str, Any],
    tc_pl_result: Dict[str, Any],
    teacher_full: Dict[str, Any],
    image_url: str = "",
    image_file: str = "",
    **_: Any,
) -> Dict[str, Any]:
    """Export one enhanced V13 structured training sample.

    This function supports both the old V13 result shape and the enhanced
    evidence-pipeline result shape.
    """
    active_tcs_raw = _extract_active_tcs(tc_pl_result)
    rejected_tcs_raw = _extract_rejected_tcs(tc_pl_result)
    tc_pl_links = _extract_tc_pl_links(tc_pl_result)
    rejected_tc_pl_links = _extract_rejected_tc_pl_links(tc_pl_result)
    pl_hypotheses = [_as_dict(x) for x in _as_list(tc_pl_result.get("pl_hypotheses"))]

    scene_status, abstain, abstain_reason, abstain_details = _determine_scene_status_v13(
        w1_evidence=w1_evidence,
        active_tcs=active_tcs_raw,
        pl_hypotheses=pl_hypotheses,
        teacher_full=teacher_full,
        rejected_tcs=rejected_tcs_raw,
    )

    active_tcs: List[Dict[str, Any]] = []
    for tc in active_tcs_raw:
        d = _as_dict(tc)
        active_tcs.append({
            "tc_id": _tc_id(d),
            "description": _tc_description(d),
            "affected_operational_question": _clean_text(d.get("affected_operational_question")),
            "affected_entity_class": _clean_text(d.get("affected_entity_class")),
            "open_world_entity_label": _clean_text(d.get("open_world_entity_label")),
            "scope": _clean_text(d.get("scope")),
            "immediacy": _clean_text(d.get("immediacy")),
            "mechanisms": _as_list(d.get("mechanisms")),
            "driving_relevance": _clean_text(d.get("driving_relevance")),
            "confidence": _clean_text(d.get("confidence_label") or d.get("confidence")),
            "severity": _clean_text(d.get("severity_label") or d.get("severity")),
            "cited_w1_evidence": _as_list(d.get("cited_w1_evidence") or d.get("cited_evidence_ids")),
            "self_consistency_score": d.get("self_consistency_score", 1.0),
        })

    active_pls = [_clean_text(pl.get("pl_key")) for pl in pl_hypotheses if _clean_text(pl.get("pl_key"))]
    primary_pls: List[str] = []
    secondary_pls: List[str] = []
    for pl in pl_hypotheses:
        pl_key = _clean_text(pl.get("pl_key"))
        if not pl_key:
            continue
        if _as_list(pl.get("primary_tcs")):
            primary_pls.append(pl_key)
        else:
            secondary_pls.append(pl_key)

    export_tuples = [] if abstain else _build_export_tuples_v13(pl_hypotheses, teacher_full)
    evidence_graph = build_evidence_graph_v13(active_tcs, tc_pl_links)

    # Summarize TC-level reliability if provided by the enhanced pipeline.
    reliability_summary = {"support_levels": {}, "conflict_levels": {}, "ignorance_levels": {}}
    for tc in active_tcs_raw:
        rel = _as_dict(_as_dict(tc).get("evidence_reliability"))
        for src, dst in [("support_level", "support_levels"), ("conflict_level", "conflict_levels"), ("ignorance_level", "ignorance_levels")]:
            val = _clean_text(rel.get(src)) or "unknown"
            reliability_summary[dst][val] = reliability_summary[dst].get(val, 0) + 1

    if pl_hypotheses:
        overall_confidence = statistics.mean(float(_as_dict(pl).get("average_tc_confidence", 0.0) or 0.0) for pl in pl_hypotheses)
    elif active_tcs:
        overall_confidence = statistics.mean(_confidence_score(tc.get("confidence")) for tc in active_tcs)
    else:
        overall_confidence = 0.0

    return {
        "image_url": image_url or "",
        "image_path": image_file or "",
        "scene_status": scene_status,
        "active_tcs": active_tcs,
        "tc_count": len(active_tcs),
        "active_pls": active_pls,
        "primary_pls": _dedup(primary_pls),
        "secondary_pls": _dedup(secondary_pls),
        "pl_count": len(active_pls),
        "tc_pl_links": tc_pl_links,
        "evidence_graph": evidence_graph,
        "evidence_reliability": reliability_summary,
        "export_tuples": export_tuples,
        "rejected_tcs": rejected_tcs_raw,
        "rejected_tc_pl_links": rejected_tc_pl_links,
        "abstain": bool(abstain),
        "abstain_reason": abstain_reason,
        "abstain_details": abstain_details,
        "overall_confidence": round(float(overall_confidence), 3),
        "schema_version": "student_structured_v13_evidence_enhanced",
    }


def export_student_reasoning_light_v13(
    tc_pl_result: Dict[str, Any],
    teacher_full: Dict[str, Any],
    image_url: str = "",
    image_file: str = "",
    **_: Any,
) -> Dict[str, Any]:
    pl_hypotheses = [_as_dict(x) for x in _as_list(tc_pl_result.get("pl_hypotheses"))]
    active_tcs = _extract_active_tcs(tc_pl_result)
    rejected_tcs = _extract_rejected_tcs(tc_pl_result)

    if pl_hypotheses:
        primary_pl = pl_hypotheses[0]
        pl_key = _clean_text(primary_pl.get("pl_key"))
        primary_tcs = _as_list(primary_pl.get("primary_tcs")) or _as_list(primary_pl.get("supporting_tcs"))
        if primary_tcs:
            rationale = f"{pl_key} is activated due to {_clean_text(_as_dict(primary_tcs[0]).get('tc_description'))}."
        else:
            rationale = f"{pl_key} is activated due to retained evidence-grounded triggering conditions."
        rationale_type = "pl_explanation"
    elif active_tcs:
        rationale = f"{len(active_tcs)} triggering condition(s) were retained, but none activated perception limitations."
        rationale_type = "abstain_explanation"
    elif rejected_tcs:
        rationale = f"Triggering-condition candidates were rejected because cited evidence was insufficient or inconsistent."
        rationale_type = "abstain_explanation"
    else:
        rationale = "Clean scene with no retained evidence-grounded triggering conditions."
        rationale_type = "abstain_explanation"

    return {
        "image_url": image_url or "",
        "image_path": image_file or "",
        "rationale": rationale[:500],
        "rationale_type": rationale_type,
        "schema_version": "student_reasoning_light_v13_evidence_enhanced",
    }


# ---------------------------------------------------------------------------
# Batch helpers and statistics
# ---------------------------------------------------------------------------

def append_student_data_v13(
    student_structured: Dict[str, Any],
    student_reasoning: Optional[Dict[str, Any]],
    output_dir: str = ".",
) -> None:
    os.makedirs(output_dir or ".", exist_ok=True)
    if student_structured:
        structured_path = os.path.join(output_dir, "student_train_structured_v13.jsonl")
        with open(structured_path, "a", encoding="utf-8") as f:
            f.write(json.dumps(student_structured, ensure_ascii=False) + "\n")
    if student_reasoning:
        reasoning_path = os.path.join(output_dir, "student_train_reasoning_light_v13.jsonl")
        with open(reasoning_path, "a", encoding="utf-8") as f:
            f.write(json.dumps(student_reasoning, ensure_ascii=False) + "\n")


def compute_student_data_statistics_v13(student_data_list: List[Dict[str, Any]]) -> Dict[str, Any]:
    total = len(student_data_list)
    if total == 0:
        return {
            "total_samples": 0,
            "clean_scene_rate": 0.0,
            "abstain_rate": 0.0,
            "pl_distribution": {},
            "tc_distribution": {},
            "abstain_reason_distribution": {},
        }
    clean = sum(1 for s in student_data_list if _as_dict(s).get("scene_status") == "clean")
    abstain = sum(1 for s in student_data_list if _as_dict(s).get("abstain"))
    pl_dist: Dict[str, int] = {}
    tc_dist: Dict[int, int] = {}
    reason_dist: Dict[str, int] = {}
    for sample in student_data_list:
        sd = _as_dict(sample)
        for pl in _as_list(sd.get("active_pls")):
            key = _clean_text(pl)
            pl_dist[key] = pl_dist.get(key, 0) + 1
        tc_count = int(sd.get("tc_count", 0) or 0)
        tc_dist[tc_count] = tc_dist.get(tc_count, 0) + 1
        if sd.get("abstain"):
            reason = _clean_text(sd.get("abstain_reason")) or "unknown"
            reason_dist[reason] = reason_dist.get(reason, 0) + 1
    return {
        "total_samples": total,
        "clean_scene_count": clean,
        "clean_scene_rate": round(clean / total, 3),
        "abstain_count": abstain,
        "abstain_rate": round(abstain / total, 3),
        "retained_count": total - abstain,
        "retained_rate": round((total - abstain) / total, 3),
        "pl_distribution": pl_dist,
        "tc_distribution": tc_dist,
        "abstain_reason_distribution": reason_dist,
    }


STUDENT_TRAINING_PHILOSOPHY_V13 = """
The student is a boundary learner, not a narrative mimicker.
It learns structured TC/PL/export signals and why-not abstention boundaries.
The enhanced version explicitly preserves tc_pl_links, evidence_graph,
evidence_reliability, rejected_tcs, and rejected_tc_pl_links.
""".strip()


__all__ = [
    "export_student_structured_v13",
    "export_student_reasoning_light_v13",
    "append_student_data_v13",
    "compute_student_data_statistics_v13",
    "build_evidence_graph_v13",
]
