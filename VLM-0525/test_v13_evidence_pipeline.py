#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Smoke tests for the image-first V13 evidence pipeline.

These tests do not require DashScope. They verify the structural contract that
Python validates and packages outputs without generating semantic W1/TC/PL
fallback content.
"""

import json
import os
import tempfile

from sotif_teacher_V13_evidence_pipeline import (
    _direct_w1_obj_to_ledger,
    _partial_valid_w1_tc_eligibility_review,
    _partial_valid_llm_tc_pl_mapping,
    build_evidence_ledger_with_vlm,
    build_student_visual_tc_pl_lite_manifest_v6,
    build_student_visual_tc_pl_lite_target_v6,
    map_tcs_to_pls_with_llm_only,
    normalize_tc_record,
    run_sotif_v13_evidence_pipeline,
    validate_direct_w1_evidence_ledger,
    validate_llm_tc_pl_mapping,
    validate_w1_tc_eligibility_review,
)


def make_visual_w1():
    return {
        "schema_version": "direct_vlm_w1_visual_evidence_v1",
        "w1_evidence_items": [
            {
                "evidence_id": "W1_E001",
                "region": "front_right",
                "visible_anchor": "red traffic signal behind roadside fencing",
                "visible_state": "partly hidden by vertical fence bars",
                "visual_cues": ["partial occlusion", "thin vertical bars"],
                "object_terms": ["traffic signal", "roadside fencing"],
                "evidence_phrase": "A red traffic signal in the front-right area is partly hidden by roadside fencing.",
                "confidence": "high",
            }
        ],
    }


def make_internal_ledger():
    visual = make_visual_w1()["w1_evidence_items"][0]
    review = {
        "evidence_id": "W1_E001",
        "tc_eligibility": "eligible",
        "functional_entity_class": "traffic_control",
        "open_world_label": "red traffic signal behind roadside fencing",
        "visual_state": "occluded",
        "candidate_mechanisms": ["partial_occlusion"],
        "candidate_functions": ["traffic_control_recognition"],
        "driving_relevance": "critical",
        "visual_trigger_reason": "The signal indication is partly hidden by a visible occluder.",
        "review_confidence": "probable",
    }
    reviewed = {
        "evidence_id": "W1_E001",
        "region": "front_right",
        "raw_visual_claim": "A red traffic signal in the front-right area is partly hidden by roadside fencing.",
        "functional_entity_class": "traffic_control",
        "open_world_label": "red traffic signal behind roadside fencing",
        "visual_state": "occluded",
        "degradation_mechanisms": ["partial_occlusion"],
        "driving_relevance": "critical",
        "affected_driving_question_candidates": ["traffic_control_recognition"],
        "confidence_label": "probable",
        "w1_admissibility": "admissible",
        "eligible_for_tc": True,
        "w1_visual_evidence": {
            "visible_anchor": "red traffic signal behind roadside fencing",
            "visible_state": "partly hidden by vertical fence bars",
            "visual_cues": ["partial occlusion", "thin vertical bars"],
            "object_terms": ["traffic signal", "roadside fencing"],
            "confidence": "high",
        },
        "w1_tc_eligibility_review": review,
    }
    return {
        "schema_version": "w1_evidence_ledger_v3",
        "w1_visual_evidence_items": [visual],
        "w1_tc_eligibility_review": [review],
        "reviewed_w1_trace_items": [reviewed],
        "w1_evidence_items": [reviewed],
        "tc_eligible_evidence_items": [reviewed],
        "w1_admissibility_audit": [],
        "ledger_meta": {
            "num_evidence": 1,
            "num_tc_eligible": 1,
            "source": "test_internal_ledger_from_llm_review",
            "legacy_python_semantic_conversion": False,
        },
    }


def test_direct_w1_visual_schema_accepts_pure_evidence():
    validation = validate_direct_w1_evidence_ledger(make_visual_w1())
    assert validation["valid"], validation


def test_direct_w1_visual_schema_rejects_semantic_extra_keys():
    obj = make_visual_w1()
    obj["w1_evidence_items"][0]["degradation_mechanisms"] = ["partial_occlusion"]
    validation = validate_direct_w1_evidence_ledger(obj)
    assert not validation["valid"]
    assert "w1_visual_item_contains_semantic_or_extra_keys" in validation["item_issues"][0]["issues"]


def test_w1_tc_eligibility_review_is_structural_and_trace_checked():
    review = {
        "schema_version": "w1_tc_eligibility_review_v1",
        "reviewed_w1": [
            {
                "evidence_id": "W1_E001",
                "tc_eligibility": "eligible",
                "functional_entity_class": "traffic_control",
                "open_world_label": "red traffic signal behind roadside fencing",
                "visual_state": "occluded",
                "candidate_mechanisms": ["partial_occlusion"],
                "candidate_functions": ["traffic_control_recognition"],
                "driving_relevance": "critical",
                "visual_trigger_reason": "The signal indication is partly hidden by a visible occluder.",
                "review_confidence": "probable",
            }
        ],
    }
    validation = validate_w1_tc_eligibility_review(review, ["W1_E001"])
    assert validation["valid"], validation


def test_partial_w1_tc_review_drops_invalid_items_without_semantic_repair():
    review = {
        "schema_version": "w1_tc_eligibility_review_v1",
        "reviewed_w1": [
            {
                "evidence_id": "W1_E001",
                "tc_eligibility": "eligible",
                "functional_entity_class": "traffic_control",
                "open_world_label": "red traffic signal behind roadside fencing",
                "visual_state": "occluded",
                "candidate_mechanisms": ["partial_occlusion"],
                "candidate_functions": ["traffic_control_recognition"],
                "driving_relevance": "critical",
                "visual_trigger_reason": "The signal indication is partly hidden by a visible occluder.",
                "review_confidence": "probable",
            },
            {
                "evidence_id": "W1_E002",
                "tc_eligibility": "eligible",
                "functional_entity_class": "vehicle",
                "open_world_label": "vehicle",
                "visual_state": "visible-but-not-allowed",
                "candidate_mechanisms": [],
                "candidate_functions": ["classification"],
                "driving_relevance": "critical",
                "visual_trigger_reason": "Invalid enum should be dropped, not repaired.",
                "review_confidence": "probable",
            },
        ],
    }
    original = validate_w1_tc_eligibility_review(review, ["W1_E001", "W1_E002"])
    partial, validation = _partial_valid_w1_tc_eligibility_review(review, ["W1_E001", "W1_E002"], original)
    assert validation["valid"], validation
    assert validation["partial_accept"] is True
    assert [x["evidence_id"] for x in partial["reviewed_w1"]] == ["W1_E001"]
    assert validation["num_dropped_items"] == 1
    assert "W1_E002" in validation["missing_w1_ids"]


def test_w1_outputs_are_split_after_llm_review():
    visual_obj = make_visual_w1()
    review_obj = {
        "schema_version": "w1_tc_eligibility_review_v1",
        "reviewed_w1": [
            {
                "evidence_id": "W1_E001",
                "tc_eligibility": "eligible",
                "functional_entity_class": "traffic_control",
                "open_world_label": "red traffic signal behind roadside fencing",
                "visual_state": "occluded",
                "candidate_mechanisms": ["partial_occlusion"],
                "candidate_functions": ["traffic_control_recognition"],
                "driving_relevance": "critical",
                "visual_trigger_reason": "The signal indication is partly hidden by a visible occluder.",
                "review_confidence": "probable",
            }
        ],
    }
    ledger = _direct_w1_obj_to_ledger(
        visual_obj,
        validate_direct_w1_evidence_ledger(visual_obj),
        {},
        eligibility_review=review_obj,
        eligibility_validation=validate_w1_tc_eligibility_review(review_obj, ["W1_E001"]),
    )
    assert ledger["schema_version"] == "w1_evidence_ledger_v3"
    assert set(ledger["w1_visual_evidence_items"][0]) == {
        "evidence_id", "region", "visible_anchor", "visible_state", "visual_cues",
        "object_terms", "evidence_phrase", "confidence",
    }
    assert ledger["w1_tc_eligibility_review"][0]["tc_eligibility"] == "eligible"
    assert ledger["reviewed_w1_trace_items"][0]["eligible_for_tc"] is True


def test_no_api_w1_generation_fails_closed_without_legacy_conversion():
    ledger = build_evidence_ledger_with_vlm(image_file="dummy.jpg", api_key="")
    assert ledger["ledger_meta"]["source"] == "llm_disabled_no_legacy_w1_conversion"
    assert ledger["ledger_meta"]["legacy_python_semantic_conversion"] is False
    assert ledger["w1_evidence_items"] == []


def test_tc_normalization_does_not_infer_missing_semantic_fields():
    raw = {
        "tc_id": "TC_01",
        "tc_statement": "A front-right traffic signal is partly hidden by roadside fencing.",
        "cited_w1_evidence": ["W1_E001"],
        "confidence": "probable",
    }
    tc = normalize_tc_record(raw, 1, make_internal_ledger())
    assert tc["semantic_completion_source"] == "none_python_structural_only"
    assert tc["affected_operational_question"] == ""
    assert tc["affected_entity_class"] == ""
    assert "affected_operational_question" in tc["tc_structural_issues"]
    assert "affected_entity_class" in tc["tc_structural_issues"]


def test_llm_tc_pl_mapping_validation_accepts_traceable_links():
    obj = {
        "schema_version": "llm_tc_pl_mapping_v1",
        "tc_pl_links": [
            {
                "tc_id": "TC_01",
                "pl_key": "PL_traffic_control_limitation",
                "relevance_label": "strong",
                "semantic_reason": "The partly hidden signal directly limits recognition of traffic control.",
                "evidence_basis": ["W1_E001"],
            }
        ],
        "rejected_links": [],
    }
    validation = validate_llm_tc_pl_mapping(obj, ["TC_01"], ["W1_E001"], use_student_pl_keys=True)
    assert validation["valid"], validation


def test_partial_tc_pl_mapping_drops_unknown_pl_without_semantic_repair():
    obj = {
        "schema_version": "llm_tc_pl_mapping_v1",
        "tc_pl_links": [
            {
                "tc_id": "TC_01",
                "pl_key": "PL_traffic_control_limitation",
                "relevance_label": "strong",
                "semantic_reason": "The partly hidden signal directly limits recognition.",
                "evidence_basis": ["W1_E001"],
            },
            {
                "tc_id": "TC_01",
                "pl_key": "PL_free_space_occupancy_limitation",
                "relevance_label": "strong",
                "semantic_reason": "Invalid PL key should be dropped, not rewritten.",
                "evidence_basis": ["W1_E001"],
            },
        ],
        "rejected_links": [],
    }
    original = validate_llm_tc_pl_mapping(obj, ["TC_01"], ["W1_E001"], use_student_pl_keys=True)
    partial, validation = _partial_valid_llm_tc_pl_mapping(obj, ["TC_01"], ["W1_E001"], original, use_student_pl_keys=True)
    assert validation["valid"], validation
    assert validation["partial_accept"] is True
    assert [x["pl_key"] for x in partial["tc_pl_links"]] == ["PL_traffic_control_limitation"]
    assert validation["dropped_invalid_items"][0]["pl_key"] == "PL_free_space_occupancy_limitation"


def test_llm_tc_pl_mapping_without_api_fails_closed():
    tc = {
        "tc_id": "TC_01",
        "tc_statement": "A front-right traffic signal is partly hidden by roadside fencing.",
        "affected_operational_question": "traffic_control_recognition",
        "affected_entity_class": "traffic_control",
        "scope": "front_right",
        "mechanisms": ["partial_occlusion"],
        "confidence_label": "probable",
        "cited_w1_evidence": ["W1_E001"],
    }
    mapping = map_tcs_to_pls_with_llm_only([tc], make_internal_ledger(), image_file="dummy.jpg", api_key="")
    assert mapping["tc_pl_links"] == []
    assert mapping["mapping_meta"]["source"] == "llm_tc_pl_mapping_unavailable_no_fallback"
    assert mapping["mapping_meta"]["semantic_fallback"] is False


def test_pipeline_no_api_uses_direct_path_and_writes_outputs():
    with tempfile.TemporaryDirectory() as tmp:
        result = run_sotif_v13_evidence_pipeline(
            w1_norm={"legacy": "ignored"},
            teacher_full={},
            image_file="dummy.jpg",
            output_dir=tmp,
            model="qwen-vl-max",
            api_key="",
            write_outputs=True,
        )
        assert result["evidence_ledger"]["ledger_meta"]["legacy_python_semantic_conversion"] is False
        assert result["tc_pl_mapping"]["mapping_meta"]["semantic_fallback"] is False
        assert "tc_pl_mapping_policy" in result
        assert ("pl_" + "admissibility") not in result
        assert ("student_visual_tc_pl_" + "target") not in result
        assert ("student_visual_tc_pl_" + "sft") not in result
        assert ("student_visual_tc_pl_" + "quality") not in result
        assert os.path.exists(os.path.join(tmp, "audit_export_v13.jsonl"))
        assert os.path.exists(os.path.join(tmp, "v13_w1_visual_evidence.json"))
        assert os.path.exists(os.path.join(tmp, "v13_w1_tc_eligibility_review.json"))
        assert os.path.exists(os.path.join(tmp, "v13_reviewed_w1_trace.json"))
        assert os.path.exists(os.path.join(tmp, "v13_tc_pl_mapping_policy.json"))
        assert not os.path.exists(os.path.join(tmp, "v13_pl_" + "admissibility.json"))
        with open(os.path.join(tmp, "audit_export_v13.jsonl"), "r", encoding="utf-8") as f:
            audit = json.loads(f.readline())
        assert audit["schema_version"] == "audit_export_v13_evidence_v1"
        assert "tc_pl_mapping_policy" in audit


def test_student_target_blocked_without_llm_rank():
    student = {
        "active_tcs": [
            {
                "tc_id": "TC_01",
                "tc_statement": "A front-right traffic signal is partly hidden by roadside fencing.",
                "affected_functions": ["traffic_control_recognition"],
                "primary_w1_ids": ["W1_E001"],
            }
        ],
        "active_pls": ["PL_traffic_control_limitation"],
        "tc_pl_links": [
            {
                "tc_id": "TC_01",
                "pl_key": "PL_traffic_control_limitation",
                "relevance_label": "strong",
            }
        ],
    }
    target = build_student_visual_tc_pl_lite_target_v6(student, make_internal_ledger(), student_tc_rank={"ranked_tcs": []})
    quality = {"valid": True, "issues": []}
    manifest = build_student_visual_tc_pl_lite_manifest_v6(target, student, {"ranked_tcs": []}, quality)
    assert target == {"v": "stc6", "decision": "abstain", "ve": [], "tc": [], "pl": []}
    assert manifest["not_for_training"] is True
    assert manifest["student_target_status"] == "blocked_no_llm_rank"
    assert manifest["blocked_reason"] == "student_tc_rank_unavailable_no_python_fallback"


if __name__ == "__main__":
    for name, fn in sorted(globals().items()):
        if name.startswith("test_") and callable(fn):
            fn()
            print(f"PASS {name}")
