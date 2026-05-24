#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Smoke tests for sotif_teacher_V13_evidence_pipeline.py.
These tests do not require DashScope or the original V13 TC/mapping modules.
"""

import json
import os
import tempfile

from sotif_teacher_V13_evidence_pipeline import (
    build_evidence_ledger_from_w1,
    build_w1_regional_synthesis,
    build_w1_interaction_graph,
    generate_expert_sotif_tc_candidates,
    build_w1_tc_consumption,
    build_open_pl_candidate_audit,
    verify_tcs_against_evidence,
    apply_support_conflict_ignorance_gate,
    build_admissible_pl_candidates,
    map_tcs_to_pls_with_admissibility,
    normalize_tc_record,
    export_student_structured_v13_enhanced,
    build_student_vlm_tc_pl_compact_target_v13,
    build_student_vlm_tc_pl_compact_sft_record_v13,
    validate_student_vlm_compact_target_v13,
    run_sotif_v13_evidence_pipeline,
)
from run_v13_evidence_batch_and_audit import validate_student_fast_tc_target


def make_mock_w1():
    return {
        "scene_understanding": {},
        "canonical_evidence_catalog": {
            "regions": [
                {
                    "canonical_ref": "ER_roadside_occ",
                    "region_id": "R1",
                    "sector": "right_roadside",
                    "clarity_level": "degraded",
                    "top_degradation": ["partial_occlusion", "low_contrast"],
                    "salient_cues": [
                        "pedestrian-like small object partly obscured by parked vehicle"
                    ],
                },
                {
                    "canonical_ref": "ER_background",
                    "region_id": "R2",
                    "sector": "far_ahead",
                    "clarity_level": "clear",
                    "top_degradation": [],
                    "salient_cues": ["distant building facade"],
                },
            ],
            "objects": [
                {
                    "canonical_ref": "EO_vru_candidate",
                    "obj_id": "OBJ_001",
                    "sector": "right_roadside",
                    "category": "vru",
                    "label": "pedestrian",
                    "clarity_level": "ambiguous",
                    "relevance_hint": "affects_visibility",
                }
            ],
            "notes": [
                {
                    "canonical_ref": "EN_occ_note",
                    "note_id": "N1",
                    "sector": "right_roadside",
                    "note_type": "degradation_evidence",
                    "note": "partial_occlusion(medium): pedestrian is partly blocked by parked vehicle",
                }
            ],
        },
    }


def test_evidence_ledger():
    ledger = build_evidence_ledger_from_w1(make_mock_w1())
    assert ledger["schema_version"] == "w1_evidence_ledger_v1"
    assert ledger["ledger_meta"]["num_evidence"] >= 3
    assert ledger["ledger_meta"]["num_tc_eligible"] >= 1
    assert ledger["ledger_meta"]["w1_admissibility_distribution"]["admissible"] >= 1
    assert ledger["w1_admissibility_audit"]
    ids = [x["evidence_id"] for x in ledger["w1_evidence_items"]]
    assert ids[0].startswith("W1_E")


def test_scene_words_alone_do_not_make_w1_tc_admissible():
    w1 = {
        "scene_understanding": {},
        "canonical_evidence_catalog": {
            "notes": [
                {
                    "canonical_ref": "EN_far_haze",
                    "note": "mild haze and far skyline visibility",
                    "sector": "far_ahead",
                    "note_type": "degradation_evidence",
                }
            ]
        },
    }
    ledger = build_evidence_ledger_from_w1(w1)
    item = ledger["w1_evidence_items"][0]
    assert item["w1_admissibility"] != "admissible"
    assert item["eligible_for_tc"] is False
    assert ledger["tc_eligible_evidence_items"] == []


def test_non_admissible_w1_cannot_retain_tc():
    w1 = {
        "scene_understanding": {},
        "canonical_evidence_catalog": {
            "notes": [
                {
                    "canonical_ref": "EN_far_haze",
                    "note": "mild haze and far skyline visibility",
                    "sector": "far_ahead",
                    "note_type": "degradation_evidence",
                }
            ]
        },
    }
    ledger = build_evidence_ledger_from_w1(w1)
    tc = {
        "tc_id": "TC_HAZE",
        "tc_statement": "Haze affects visual quality in the far ahead region.",
        "affected_operational_question": "visual_quality",
        "affected_entity_class": "visibility_field",
        "scope": "far_ahead",
        "mechanisms": ["haze"],
        "cited_w1_evidence": ["W1_E001"],
        "confidence_label": "probable",
        "self_consistency_score": 1.0,
    }
    verification = verify_tcs_against_evidence([tc], ledger)
    assert "no_admissible_primary_w1" in verification["tc_verification"][0]["deterministic_errors"]
    gate = apply_support_conflict_ignorance_gate([tc], verification, ledger)
    assert gate["summary"]["num_rejected"] == 1


def test_regional_synthesis_and_interaction_are_traceable():
    ledger = build_evidence_ledger_from_w1(make_mock_w1())
    synthesis = build_w1_regional_synthesis(ledger)
    graph = build_w1_interaction_graph(ledger)
    ids = {x["evidence_id"] for x in ledger["w1_evidence_items"]}
    assert synthesis
    for rec in synthesis:
        assert rec["traceability_status"] == "fully_traceable"
        assert set(rec["source_w1_ids"]).issubset(ids)
        for mention in rec["entity_mentions"]:
            assert mention["source_w1_id"] in ids
    for edge in graph:
        assert edge["source_w1"] in ids
        assert edge["target_w1"] in ids


def test_composite_tc_and_w1_consumption_records():
    ledger = build_evidence_ledger_from_w1(make_mock_w1())
    synthesis = build_w1_regional_synthesis(ledger)
    graph = build_w1_interaction_graph(ledger)
    expert_tcs = generate_expert_sotif_tc_candidates(ledger, synthesis, graph)
    assert expert_tcs
    assert any(len(tc.get("cited_w1_evidence", [])) >= 1 for tc in expert_tcs)
    consumption = build_w1_tc_consumption(ledger, expert_tcs, [], expert_tcs, [])
    admissible = {x["evidence_id"] for x in ledger["w1_evidence_items"] if x.get("w1_admissibility") == "admissible"}
    assert admissible
    assert admissible.issubset({x["w1_id"] for x in consumption})
    for rec in consumption:
        assert rec["consumption_status"] in {
            "primary_in_active_tc",
            "supporting_in_active_tc",
            "primary_in_audit_only_tc",
            "primary_in_rejected_tc",
            "supporting_context_only",
            "suppressed_with_reason",
        }
        assert rec["paper_trace_status"]
        if rec["consumption_status"] == "suppressed_with_reason":
            assert rec["suppression_reason"]


def test_open_pl_candidate_never_active_payload():
    tc = {
        "tc_id": "TC_COMP",
        "composition_type": "composite",
        "traffic_rule_context": ["traffic_management_context"],
        "involved_entities": ["vru", "traffic_control", "obstruction"],
    }
    audit = build_open_pl_candidate_audit([], [tc], {"tc_pl_links": []})
    assert audit["records"]
    assert audit["records"][0]["status"] == "audit_only_for_future_ontology"
    assert audit["records"][0]["not_used_for_student_positive_label"] is True


def test_tc_verifier_and_gate():
    ledger = build_evidence_ledger_from_w1(make_mock_w1())
    eligible = ledger["tc_eligible_evidence_items"][0]
    tc = {
        "tc_id": "TC_01",
        "tc_statement": "Partial occlusion degrades observability for a pedestrian-like object in right roadside.",
        "affected_operational_question": "observability",
        "affected_entity_class": "vru",
        "scope": "right_roadside",
        "mechanisms": eligible["degradation_mechanisms"],
        "cited_w1_evidence": [eligible["evidence_id"]],
        "confidence_label": "probable",
        "self_consistency_score": 0.8,
    }
    verification = verify_tcs_against_evidence([tc], ledger)
    assert verification["summary"]["num_verified"] == 1
    gate = apply_support_conflict_ignorance_gate([tc], verification, ledger)
    assert gate["summary"]["num_retained"] + gate["summary"]["num_audit_only"] >= 1


def test_pl_admissibility():
    tc = {
        "tc_id": "TC_01",
        "affected_operational_question": "observability",
        "affected_entity_class": "vru",
        "mechanisms": ["partial_occlusion"],
        "driving_relevance": "critical",
    }
    adm = build_admissible_pl_candidates([tc], prefer_legacy_pl_keys=True)
    candidates = adm["admissibility_by_tc"][0]["candidate_pls"]
    keys = {c["pl_key"] for c in candidates}
    assert "PL_vru_observability_limitation" in keys


def test_soft_ontology_annotation_is_audit_signal_not_hard_gate():
    ledger = build_evidence_ledger_from_w1(make_mock_w1())
    eligible = ledger["tc_eligible_evidence_items"][0]
    raw = {
        "tc_id": "TC_SOFT",
        "tc_statement": "Partial occlusion affects a roadside pedestrian-like object.",
        "affected_operational_question": "observability",
        "affected_entity_class": "vru",
        "scope": eligible["region"],
        "mechanisms": eligible["degradation_mechanisms"],
        "cited_w1_evidence": [eligible["evidence_id"]],
        "confidence_label": "probable",
    }
    tc = normalize_tc_record(raw, 1, ledger)
    assert tc["ontology_annotation_status"] == "inferred"
    assert tc["ontology_annotations"]["triggering_source"]
    assert tc["functional_perception_impact"]
    adm = build_admissible_pl_candidates([tc], prefer_legacy_pl_keys=True)
    candidates = adm["admissibility_by_tc"][0]["candidate_pls"]
    assert candidates
    assert all("candidate_is_not_activation" in c["gate_reason"] for c in candidates)


def test_model_explicit_ontology_annotation_is_recorded():
    ledger = build_evidence_ledger_from_w1(make_mock_w1())
    eligible = ledger["tc_eligible_evidence_items"][0]
    raw = {
        "tc_id": "TC_EXPLICIT",
        "tc_statement": "Occlusion reduces observability of a pedestrian-like roadside object.",
        "affected_operational_question": "observability",
        "affected_entity_class": "vru",
        "scope": eligible["region"],
        "mechanisms": eligible["degradation_mechanisms"],
        "cited_w1_evidence": [eligible["evidence_id"]],
        "confidence_label": "probable",
        "affected_entity_or_scene_element": "pedestrian-like roadside object",
        "locality_or_region": eligible["region"],
        "perception_function_hint": "observability",
        "functional_perception_impact": "reduced object observability",
        "mechanism_family": ["partial_occlusion"],
        "triggering_source": "occlusion_relation",
        "influenced_perception_stage": "observability",
        "triggering_effect": "reduced_observability",
    }
    tc = normalize_tc_record(raw, 1, ledger)
    assert tc["ontology_annotation_status"] == "model_explicit"
    assert tc["ontology_annotation_source"] == "model_explicit"
    assert tc["missing_annotation_fields"] == []


def test_partial_ontology_annotation_is_not_hard_failure():
    ledger = build_evidence_ledger_from_w1(make_mock_w1())
    eligible = ledger["tc_eligible_evidence_items"][0]
    raw = {
        "tc_id": "TC_PARTIAL",
        "tc_statement": "Occlusion reduces observability of a roadside object.",
        "affected_operational_question": "observability",
        "affected_entity_class": "vru",
        "scope": eligible["region"],
        "mechanisms": eligible["degradation_mechanisms"],
        "cited_w1_evidence": [eligible["evidence_id"]],
        "confidence_label": "probable",
        "functional_perception_impact": "reduced object observability",
    }
    tc = normalize_tc_record(raw, 1, ledger)
    assert tc["ontology_annotation_status"] == "partial_explicit"
    adm = build_admissible_pl_candidates([tc], prefer_legacy_pl_keys=True)
    assert adm["admissibility_by_tc"][0]["candidate_pls"]


def test_invalid_ontology_annotation_does_not_create_activation_shortcut():
    ledger = build_evidence_ledger_from_w1(make_mock_w1())
    eligible = ledger["tc_eligible_evidence_items"][0]
    raw = {
        "tc_id": "TC_BAD_ANN",
        "tc_statement": "Occlusion affects roadside object observability.",
        "affected_operational_question": "observability",
        "affected_entity_class": "vru",
        "scope": eligible["region"],
        "mechanisms": eligible["degradation_mechanisms"],
        "cited_w1_evidence": [eligible["evidence_id"]],
        "confidence_label": "probable",
        "triggering_effect": "activate PL_vru_observability_limitation",
    }
    tc = normalize_tc_record(raw, 1, ledger)
    assert tc["ontology_annotation_status"] == "invalid_or_missing"
    assert "annotation_mentions_pl_name" in tc["ontology_annotation_invalid_reasons"]


def test_broad_candidate_does_not_bypass_functional_boundary():
    ledger = {
        "schema_version": "w1_evidence_ledger_v1",
        "w1_evidence_items": [
            {
                "evidence_id": "W1_E001",
                "region": "front_center",
                "raw_visual_claim": "generic visibility degradation in the distant scene",
                "functional_entity_class": "visibility_field",
                "visual_state": "degraded",
                "degradation_mechanisms": ["low_contrast"],
                "driving_relevance": "supportive",
                "affected_driving_question_candidates": ["visual_quality"],
                "confidence_label": "probable",
                "w1_admissibility": "admissible",
                "eligible_for_tc": True,
            }
        ],
        "tc_eligible_evidence_items": [],
        "ledger_meta": {"num_tc_eligible": 1},
    }
    tc = {
        "tc_id": "TC_ROAD_BROAD",
        "tc_statement": "Visibility degradation affects road structure boundary perception.",
        "affected_operational_question": "road_structure_boundary",
        "affected_entity_class": "visibility_field",
        "scope": "front_center",
        "mechanisms": ["low_contrast"],
        "driving_relevance": "supportive",
        "cited_w1_evidence": ["W1_E001"],
        "confidence_label": "probable",
        "tc_activation_tier": "retain_primary",
        "activation_margin": "active_ready",
        "eligible_for_pl_activation": True,
        "ontology_annotation_status": "inferred",
    }
    adm = build_admissible_pl_candidates([tc], prefer_legacy_pl_keys=True)
    candidate_keys = {c["canonical_pl_key"] for c in adm["admissibility_by_tc"][0]["candidate_pls"]}
    assert "PL_road_structure_perception_limitation" in candidate_keys
    mapping = map_tcs_to_pls_with_admissibility([tc], ledger, adm, prefer_legacy_pl_keys=True)
    assert mapping["tc_pl_links"] == []
    assert any(x["rejection_reason"] == "road_structure_requires_road_or_free_space_anchor" for x in mapping["rejected_tc_pl_links"])


def test_rejects_hazard_or_fake_citation_tc():
    ledger = build_evidence_ledger_from_w1(make_mock_w1())
    bad_tcs = [
        {
            "tc_id": "TC_BAD_01",
            "tc_statement": "Partial occlusion may cause collision and the vehicle should brake.",
            "affected_operational_question": "observability",
            "affected_entity_class": "vru",
            "scope": "right_roadside",
            "mechanisms": ["partial_occlusion"],
            "cited_w1_evidence": ["W1_E999"],
            "confidence_label": "probable",
            "self_consistency_score": 1.0,
        }
    ]
    verification = verify_tcs_against_evidence(bad_tcs, ledger)
    rec = verification["tc_verification"][0]
    assert rec["verification_pass"] is False
    assert "nonexistent_w1_citation" in rec["deterministic_errors"]
    assert "contains_hazard_or_control_advice" in rec["deterministic_errors"]
    gate = apply_support_conflict_ignorance_gate(bad_tcs, verification, ledger)
    assert gate["summary"]["num_rejected"] == 1
    assert gate["rejected_tcs"][0]["tc_activation_tier"] == "reject"


def test_context_only_tc_is_audit_only():
    ledger = build_evidence_ledger_from_w1(make_mock_w1())
    eligible = ledger["tc_eligible_evidence_items"][0]
    tc = {
        "tc_id": "TC_CTX",
        "tc_statement": "Partial occlusion reduces visual quality in the roadside region.",
        "affected_operational_question": "visual_quality",
        "affected_entity_class": "visibility_field",
        "scope": eligible["region"],
        "mechanisms": eligible["degradation_mechanisms"],
        "driving_relevance": "context_only",
        "cited_w1_evidence": [eligible["evidence_id"]],
        "confidence_label": "probable",
        "self_consistency_score": 1.0,
    }
    verification = verify_tcs_against_evidence([tc], ledger)
    gate = apply_support_conflict_ignorance_gate([tc], verification, ledger)
    assert gate["summary"]["num_audit_only"] == 1
    assert gate["audit_only_tcs"][0]["tc_activation_tier"] == "audit_only"


def test_retained_secondary_moderate_link_does_not_activate_pl():
    ledger = build_evidence_ledger_from_w1(make_mock_w1())
    tc = {
        "tc_id": "TC_VIS",
        "tc_statement": "Low contrast degrades visual quality in the right roadside region.",
        "affected_operational_question": "visual_quality",
        "affected_entity_class": "visibility_field",
        "scope": "right_roadside",
        "mechanisms": ["low_contrast"],
        "driving_relevance": "supportive",
        "cited_w1_evidence": ["W1_E001"],
        "confidence_label": "probable",
        "self_consistency_score": 0.8,
        "tc_activation_tier": "retain_secondary",
        "eligible_for_pl_activation": True,
    }
    adm = build_admissible_pl_candidates([tc], prefer_legacy_pl_keys=True)
    mapping = map_tcs_to_pls_with_admissibility([tc], ledger, adm, prefer_legacy_pl_keys=True)
    assert mapping["tc_pl_links"] == []
    assert mapping["rejected_tc_pl_links"]
    assert mapping["rejected_tc_pl_links"][0]["rejection_reason"] == "retain_secondary_requires_strong_relevance"


def test_classification_pl_requires_class_ambiguity():
    ledger = {
        "schema_version": "w1_evidence_ledger_v1",
        "w1_evidence_items": [
            {
                "evidence_id": "W1_E001",
                "region": "front_left",
                "raw_visual_claim": "orange construction vehicle is visible behind fencing",
                "functional_entity_class": "vehicle",
                "visual_state": "degraded",
                "degradation_mechanisms": ["partial_occlusion"],
                "driving_relevance": "supportive",
                "affected_driving_question_candidates": ["classification"],
                "confidence_label": "probable",
                "eligible_for_tc": True,
            }
        ],
        "tc_eligible_evidence_items": [],
        "ledger_meta": {"num_tc_eligible": 1},
    }
    tc = {
        "tc_id": "TC_CLASS",
        "tc_statement": "Partial occlusion affects classification of a visible construction vehicle.",
        "affected_operational_question": "classification",
        "affected_entity_class": "vehicle",
        "scope": "front_left",
        "mechanisms": ["partial_occlusion"],
        "driving_relevance": "supportive",
        "cited_w1_evidence": ["W1_E001"],
        "confidence_label": "probable",
        "tc_activation_tier": "retain_primary",
        "activation_margin": "active_ready",
        "eligible_for_pl_activation": True,
    }
    adm = build_admissible_pl_candidates([tc], prefer_legacy_pl_keys=True)
    mapping = map_tcs_to_pls_with_admissibility([tc], ledger, adm, prefer_legacy_pl_keys=True)
    assert mapping["tc_pl_links"] == []
    assert any(x["rejection_reason"] == "classification_requires_class_ambiguity" for x in mapping["rejected_tc_pl_links"])


def test_road_structure_pl_requires_road_anchor():
    ledger = {
        "schema_version": "w1_evidence_ledger_v1",
        "w1_evidence_items": [
            {
                "evidence_id": "W1_E001",
                "region": "front_center",
                "raw_visual_claim": "generic visibility degradation in the distant scene",
                "functional_entity_class": "visibility_field",
                "visual_state": "degraded",
                "degradation_mechanisms": ["low_contrast"],
                "driving_relevance": "supportive",
                "affected_driving_question_candidates": ["visual_quality"],
                "confidence_label": "probable",
                "eligible_for_tc": True,
            }
        ],
        "tc_eligible_evidence_items": [],
        "ledger_meta": {"num_tc_eligible": 1},
    }
    tc = {
        "tc_id": "TC_ROAD",
        "tc_statement": "Visibility degradation affects road structure boundary perception.",
        "affected_operational_question": "road_structure_boundary",
        "affected_entity_class": "visibility_field",
        "scope": "front_center",
        "mechanisms": ["low_contrast"],
        "driving_relevance": "supportive",
        "cited_w1_evidence": ["W1_E001"],
        "confidence_label": "probable",
        "tc_activation_tier": "retain_primary",
        "activation_margin": "active_ready",
        "eligible_for_pl_activation": True,
    }
    adm = build_admissible_pl_candidates([tc], prefer_legacy_pl_keys=True)
    mapping = map_tcs_to_pls_with_admissibility([tc], ledger, adm, prefer_legacy_pl_keys=True)
    assert mapping["tc_pl_links"] == []
    assert any(x["rejection_reason"] == "road_structure_requires_road_or_free_space_anchor" for x in mapping["rejected_tc_pl_links"])


def test_abstention_taxonomy_generated_but_no_retained():
    ledger = build_evidence_ledger_from_w1(make_mock_w1())
    generated = [
        {
            "tc_id": "TC_AUDIT",
            "tc_statement": "Single weak evidence affects visibility.",
            "cited_w1_evidence": ["W1_E001"],
        }
    ]
    student = export_student_structured_v13_enhanced(
        evidence_ledger=ledger,
        generated_tcs=generated,
        retained_tcs=[],
        rejected_tcs=[],
        audit_only_tcs=[{"tc_id": "TC_AUDIT", "tc_statement": "Single weak evidence affects visibility."}],
        tc_pl_links=[],
        rejected_tc_pl_links=[],
        pl_hypotheses=[],
        teacher_full={},
        image_url="mock.jpg",
    )
    assert student["abstain"] is True
    assert student["abstain_reason"] == "all_tcs_audit_only_or_rejected"


def test_rejected_admissibility_reason_is_specific():
    ledger = build_evidence_ledger_from_w1(make_mock_w1())
    tc = {
        "tc_id": "TC_VIS",
        "tc_statement": "Low contrast degrades visual quality in the right roadside region.",
        "affected_operational_question": "visual_quality",
        "affected_entity_class": "visibility_field",
        "scope": "right_roadside",
        "mechanisms": ["low_contrast"],
        "driving_relevance": "supportive",
        "cited_w1_evidence": ["W1_E001"],
        "confidence_label": "probable",
        "self_consistency_score": 1.0,
        "tc_activation_tier": "retain_primary",
        "activation_margin": "active_ready",
        "eligible_for_pl_activation": True,
    }
    adm = build_admissible_pl_candidates([tc], prefer_legacy_pl_keys=True)
    mapping = map_tcs_to_pls_with_admissibility([tc], ledger, adm, prefer_legacy_pl_keys=True)
    reasons = {x["rejection_reason"] for x in mapping["rejected_tc_pl_links"]}
    assert "admissibility_gate_failed" not in reasons
    assert "pl_not_candidate_for_operational_question" in reasons or "visual_quality_target_anchor_too_weak" in reasons


def test_near_duplicate_tc_demoted_to_audit_only():
    ledger = build_evidence_ledger_from_w1(make_mock_w1())
    eligible = ledger["tc_eligible_evidence_items"][0]
    base = {
        "affected_operational_question": "observability",
        "affected_entity_class": "vru",
        "scope": eligible["region"],
        "mechanisms": eligible["degradation_mechanisms"],
        "driving_relevance": "critical",
        "cited_w1_evidence": [eligible["evidence_id"]],
        "confidence_label": "probable",
        "self_consistency_score": 1.0,
    }
    tcs = [
        {
            "tc_id": "TC_DUP_1",
            "tc_statement": "A roadside pedestrian is partly hidden behind the barrier, making it harder to see clearly.",
            **base,
        },
        {
            "tc_id": "TC_DUP_2",
            "tc_statement": "The barrier partly hides the roadside pedestrian, so the person is harder to observe.",
            **base,
        },
    ]
    verification = verify_tcs_against_evidence(tcs, ledger)
    gate = apply_support_conflict_ignorance_gate(tcs, verification, ledger)
    assert gate["summary"]["num_retained"] == 1
    assert gate["summary"]["num_audit_only"] == 1
    assert gate["audit_only_tcs"][0]["tc_activation_tier"] == "audit_only"
    assert "near_duplicate_tc" in gate["audit_only_tcs"][0]["tc_gate_reasons"]


def test_student_vlm_compact_target_has_trace_links():
    ledger = build_evidence_ledger_from_w1(make_mock_w1())
    eligible = ledger["tc_eligible_evidence_items"][0]
    student = {
        "active_tcs": [{
            "tc_id": "TC_A",
            "description": "Occlusion affects VRU observability.",
            "affected_operational_question": "observability",
            "cited_w1_evidence": [eligible["evidence_id"]],
            "tc_activation_tier": "retain_primary",
            "confidence": "probable",
            "functional_perception_impact": "reduced observability",
        }],
        "active_pls": ["PL_vru_observability_limitation"],
        "tc_pl_links": [{"tc_id": "TC_A", "pl_key": "PL_vru_observability_limitation", "relevance_label": "strong"}],
        "audit_only_tcs": [],
        "rejected_tcs": [],
        "rejected_tc_pl_links": [],
        "abstain": False,
        "abstain_reason": "none",
    }
    target = build_student_vlm_tc_pl_compact_target_v13(student, ledger, sample_id="mock")
    quality = validate_student_vlm_compact_target_v13(target)
    assert quality["valid"], quality
    assert target["decision"] == "activate"
    assert target["pl"][0]["tc"]
    assert target["tc"][0]["evidence"]


def test_student_vlm_compact_target_merges_same_mechanism_tcs():
    ledger = build_evidence_ledger_from_w1(make_mock_w1())
    evidence_id = ledger["tc_eligible_evidence_items"][0]["evidence_id"]
    student = {
        "active_tcs": [
            {
                "tc_id": "TC_A",
                "description": "A roadside pedestrian is partly hidden by the barrier, making it harder to observe.",
                "affected_operational_question": "observability",
                "cited_w1_evidence": [evidence_id],
                "primary_w1_ids": [evidence_id],
                "region_scope": ["right_roadside"],
                "mechanisms": ["partial_occlusion"],
                "tc_activation_tier": "retain_primary",
                "confidence": "probable",
                "functional_perception_impact": "reduced observability of roadside objects",
            },
            {
                "tc_id": "TC_B",
                "description": "The same barrier hides the roadside pedestrian, reducing object detection confidence.",
                "affected_operational_question": "classification",
                "cited_w1_evidence": [evidence_id],
                "primary_w1_ids": [evidence_id],
                "region_scope": ["right_roadside"],
                "mechanisms": ["partial_occlusion"],
                "tc_activation_tier": "retain_secondary",
                "confidence": "probable",
                "functional_perception_impact": "reduced detection confidence for roadside objects",
            },
        ],
        "active_pls": ["PL_vru_observability_limitation", "PL_object_detection_limitation"],
        "tc_pl_links": [
            {"tc_id": "TC_A", "pl_key": "PL_vru_observability_limitation", "relevance_label": "strong"},
            {"tc_id": "TC_B", "pl_key": "PL_object_detection_limitation", "relevance_label": "strong"},
        ],
        "audit_only_tcs": [],
        "rejected_tcs": [],
        "rejected_tc_pl_links": [],
        "abstain": False,
        "abstain_reason": "none",
    }
    target = build_student_vlm_tc_pl_compact_target_v13(student, ledger, sample_id="mock")
    assert len(target["tc"]) == 1
    assert target["tc"][0]["merged_tc_count"] == 2
    assert sorted(target["tc"][0]["merged_tc_ids"]) == ["TC_A", "TC_B"]
    assert target["tc"][0]["question"] == "observability"
    assert "classification" in target["tc"][0]["secondary_questions"]
    assert all(pl["tc"] == ["T1"] for pl in target["pl"])


def test_student_vlm_compact_target_preserves_premerged_tc_metadata():
    ledger = build_evidence_ledger_from_w1(make_mock_w1())
    evidence_id = ledger["tc_eligible_evidence_items"][0]["evidence_id"]
    student = {
        "active_tcs": [{
            "tc_id": "TC_B",
            "description": "The same barrier hides the roadside pedestrian, reducing object detection confidence.",
            "affected_operational_question": "classification",
            "secondary_questions": ["observability"],
            "cited_w1_evidence": [evidence_id],
            "primary_w1_ids": [evidence_id],
            "region_scope": ["right_roadside"],
            "mechanisms": ["partial_occlusion"],
            "tc_activation_tier": "retain_primary",
            "confidence": "probable",
            "functional_perception_impact": "reduced detection confidence for roadside objects",
            "secondary_impacts": ["reduced observability of roadside objects"],
            "merged_tc_ids": ["TC_A", "TC_B"],
            "merged_tc_count": 2,
        }],
        "active_pls": ["PL_object_detection_limitation"],
        "tc_pl_links": [
            {"tc_id": "TC_B", "pl_key": "PL_object_detection_limitation", "relevance_label": "strong"},
        ],
        "audit_only_tcs": [],
        "rejected_tcs": [],
        "rejected_tc_pl_links": [],
        "abstain": False,
        "abstain_reason": "none",
    }
    target = build_student_vlm_tc_pl_compact_target_v13(student, ledger, sample_id="mock")
    assert target["tc"][0]["merged_tc_count"] == 2
    assert sorted(target["tc"][0]["merged_tc_ids"]) == ["TC_A", "TC_B"]
    assert target["tc"][0]["question"] == "classification"
    assert "observability" in target["tc"][0]["secondary_questions"]


def test_student_vlm_compact_target_preserves_full_tc_text():
    ledger = build_evidence_ledger_from_w1(make_mock_w1())
    long_text = "The left adjacent lane is partially occluded by construction barriers and fencing, making the lane edge difficult to separate from the roadside surface."
    student = {
        "active_tcs": [{
            "tc_id": "TC_A",
            "description": long_text,
            "affected_operational_question": "road_structure_boundary",
            "cited_w1_evidence": [ledger["tc_eligible_evidence_items"][0]["evidence_id"]],
            "tc_activation_tier": "retain_primary",
            "confidence": "probable",
            "functional_perception_impact": "reduced lane boundary visibility",
        }],
        "active_pls": ["PL_road_structure_limitation"],
        "tc_pl_links": [{"tc_id": "TC_A", "pl_key": "PL_road_structure_limitation", "relevance_label": "strong"}],
        "audit_only_tcs": [],
        "rejected_tcs": [],
        "rejected_tc_pl_links": [],
        "abstain": False,
        "abstain_reason": "none",
    }
    target = build_student_vlm_tc_pl_compact_target_v13(student, ledger, sample_id="mock")
    assert target["tc"][0]["text"] == long_text


def test_fast_tc_validator_rejects_ellipsis():
    target = {
        "v": "ftc2",
        "tc": [
            {"peu": "left_adjacent_lane|road_structure|partial_occlusion", "text": "Construction barriers hide the lane edge...", "pl": 3}
        ],
        "ab": 0,
    }
    issues = validate_student_fast_tc_target(target)
    assert "fast_tc_text_has_ellipsis" in issues


def test_student_vlm_compact_abstain_has_no_fake_tc_or_pl():
    ledger = build_evidence_ledger_from_w1(make_mock_w1())
    student = {
        "active_tcs": [],
        "active_pls": [],
        "tc_pl_links": [],
        "audit_only_tcs": [],
        "rejected_tcs": [],
        "rejected_tc_pl_links": [],
        "abstain": True,
        "abstain_reason": "clean_scene",
    }
    target = build_student_vlm_tc_pl_compact_target_v13(student, ledger, sample_id="mock")
    quality = validate_student_vlm_compact_target_v13(target)
    assert quality["valid"], quality
    assert target["decision"] == "abstain"
    assert target["tc"] == []
    assert target["pl"] == []


def test_student_vlm_compact_sft_record_is_qwen_style():
    target = {
        "schema_version": "student_vlm_tc_pl_compact_v13",
        "decision": "abstain",
        "evidence": [],
        "tc": [],
        "pl": [],
        "boundary": {"has_boundary": False, "reason": "none"},
        "abstain_reason": "clean_scene",
        "short_reason": "No TC-eligible perception limitation is observed.",
    }
    rec = build_student_vlm_tc_pl_compact_sft_record_v13(target, sample_id="mock", image_url="mock.jpg")
    assert rec["schema_version"] == "student_vlm_tc_pl_compact_sft_v13"
    assert rec["messages"][0]["content"][0]["type"] == "image"
    parsed = json.loads(rec["messages"][1]["content"])
    assert parsed["decision"] == "abstain"


def test_full_pipeline_no_external_modules_required():
    with tempfile.TemporaryDirectory() as tmp:
        result = run_sotif_v13_evidence_pipeline(
            w1_norm=make_mock_w1(),
            teacher_full={"distillation_seed": {"quality_gate": {"grounding_pass": True}, "retained_exports": []}},
            image_url="mock.jpg",
            output_dir=tmp,
            write_outputs=True,
            allow_deterministic_fallback=False,
        )
        summary = result["pipeline_summary"]
        assert summary["num_w1_evidence"] >= 3
        assert "student_structured" in result
        assert "tc_candidate_lifecycle" in result
        assert result["student_structured"]["schema_version"] == "student_structured_v13"
        assert os.path.exists(os.path.join(tmp, "v13_evidence_pipeline_result.json"))
        assert os.path.exists(os.path.join(tmp, "v13_w1_admissibility_audit.json"))
        assert os.path.exists(os.path.join(tmp, "v13_w1_admissibility_audit.jsonl"))
        assert os.path.exists(os.path.join(tmp, "v13_w1_regional_synthesis.json"))
        assert os.path.exists(os.path.join(tmp, "v13_w1_interaction_graph.json"))
        assert os.path.exists(os.path.join(tmp, "v13_w1_tc_consumption.json"))
        assert os.path.exists(os.path.join(tmp, "v13_w1_admissibility_review_report.json"))
        assert os.path.exists(os.path.join(tmp, "v13_w1_admissibility_review_report.md"))
        assert os.path.exists(os.path.join(tmp, "v13_open_pl_candidate_audit.json"))
        assert os.path.exists(os.path.join(tmp, "v13_tc_candidate_pool.json"))
        assert os.path.exists(os.path.join(tmp, "v13_tc_candidate_pool.jsonl"))
        assert os.path.exists(os.path.join(tmp, "audit_export_v13.jsonl"))
        assert os.path.exists(os.path.join(tmp, "student_train_manifest_v13.json"))
        assert os.path.exists(os.path.join(tmp, "student_train_decision_compact_v13.jsonl"))
        assert os.path.exists(os.path.join(tmp, "student_train_boundary_compact_v13.jsonl"))
        assert os.path.exists(os.path.join(tmp, "student_train_tc_composition_compact_v13.jsonl"))
        assert os.path.exists(os.path.join(tmp, "student_vlm_tc_pl_compact_sft_v13.jsonl"))
        assert os.path.exists(os.path.join(tmp, "student_vlm_tc_pl_compact_target_v13.json"))
        assert os.path.exists(os.path.join(tmp, "student_vlm_tc_pl_compact_manifest_v13.json"))
        assert os.path.exists(os.path.join(tmp, "student_train_sampling_manifest_v13.json"))
        reasoning = [
            json.loads(line)
            for line in open(os.path.join(tmp, "student_train_reasoning_light_v13.jsonl"), encoding="utf-8")
            if line.strip()
        ]
        assert reasoning
        result_json = json.load(open(os.path.join(tmp, "v13_evidence_pipeline_result.json"), encoding="utf-8"))
        assert "tc_candidate_pool" in result_json
        assert "w1_admissibility_review_report" in result_json
        assert result_json["student_vlm_tc_pl_compact_quality"]["valid"]
        audit_record = [
            json.loads(line)
            for line in open(os.path.join(tmp, "audit_export_v13.jsonl"), encoding="utf-8")
            if line.strip()
        ][0]
        assert audit_record["human_label_fields"]["label_source"] == "assistant_expert_gold"
        assert audit_record["human_label_fields"]["human_verify_label"] == "verified_by_assistant_expert"
        for pl in result_json["student_structured"]["active_pls"]:
            assert any(r.get("unit_type") == "active_pl" and r.get("unit_id") == pl for r in reasoning)


if __name__ == "__main__":
    test_evidence_ledger()
    test_scene_words_alone_do_not_make_w1_tc_admissible()
    test_non_admissible_w1_cannot_retain_tc()
    test_regional_synthesis_and_interaction_are_traceable()
    test_composite_tc_and_w1_consumption_records()
    test_open_pl_candidate_never_active_payload()
    test_tc_verifier_and_gate()
    test_pl_admissibility()
    test_soft_ontology_annotation_is_audit_signal_not_hard_gate()
    test_model_explicit_ontology_annotation_is_recorded()
    test_partial_ontology_annotation_is_not_hard_failure()
    test_invalid_ontology_annotation_does_not_create_activation_shortcut()
    test_broad_candidate_does_not_bypass_functional_boundary()
    test_rejects_hazard_or_fake_citation_tc()
    test_context_only_tc_is_audit_only()
    test_retained_secondary_moderate_link_does_not_activate_pl()
    test_classification_pl_requires_class_ambiguity()
    test_road_structure_pl_requires_road_anchor()
    test_abstention_taxonomy_generated_but_no_retained()
    test_rejected_admissibility_reason_is_specific()
    test_near_duplicate_tc_demoted_to_audit_only()
    test_student_vlm_compact_target_has_trace_links()
    test_student_vlm_compact_target_merges_same_mechanism_tcs()
    test_student_vlm_compact_abstain_has_no_fake_tc_or_pl()
    test_student_vlm_compact_sft_record_is_qwen_style()
    test_full_pipeline_no_external_modules_required()
    print("[SUCCESS] V13 evidence pipeline smoke tests passed.")
