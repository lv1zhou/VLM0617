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
    W1_TC_ELIGIBILITY_INVALID_RECORD_REPAIR_PROMPT,
    W1_TC_ELIGIBILITY_REVIEW_REPAIR_PROMPT,
    _ablation_config,
    _ablation_raw_tcs_without_iso_review,
    _build_w1_tc_invalid_record_repair_prompt,
    _direct_w1_obj_to_ledger,
    _build_w1_tc_eligibility_repair_prompt,
    _partial_valid_w1_tc_eligibility_review,
    _partial_valid_llm_tc_pl_mapping,
    _tc_pl_mapping_prompt,
    build_evidence_ledger_with_vlm,
    build_student_answer_only_target_v13,
    build_student_visual_tc_pl_lite_manifest_v6,
    build_student_visual_tc_pl_lite_target_v6,
    map_tcs_to_pls_with_llm_only,
    normalize_tc_record,
    run_sotif_v13_evidence_pipeline,
    run_sotif_v13_replay_ablation_from_result,
    validate_direct_w1_evidence_ledger,
    validate_student_answer_only_target_v13,
    validate_llm_tc_pl_mapping,
    validate_w1_tc_eligibility_review,
)
from sotif_teacher_V13_challenge_module import (
    ISO21448_TC_REVIEW_AND_MERGE_PROMPT,
    STUDENT_TC_PRIORITY_RANK_PROMPT,
    strip_deprecated_tc_pl_candidates,
    validate_iso_review_contract,
)


def precision_check(reason="directly supported by TC text, image, and primary affected function"):
    return {
        "directly_supported_by_tc_text": True,
        "directly_supported_by_image": True,
        "uses_primary_affected_function": True,
        "not_only_secondary_or_downstream": True,
        "reason": reason,
    }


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


def test_w1_tc_eligibility_rejects_eligible_context_only_conflict():
    review = {
        "schema_version": "w1_tc_eligibility_review_v1",
        "reviewed_w1": [
            {
                "evidence_id": "W1_E001",
                "tc_eligibility": "eligible",
                "functional_entity_class": "background_artifact",
                "open_world_label": "distant skyline",
                "visual_state": "degraded",
                "candidate_mechanisms": ["haze_visibility"],
                "candidate_functions": ["visual_quality"],
                "driving_relevance": "context_only",
                "visual_trigger_reason": "Context-only background cannot be an activating TC anchor.",
                "review_confidence": "probable",
            }
        ],
    }
    validation = validate_w1_tc_eligibility_review(review, ["W1_E001"])
    assert not validation["valid"], validation
    assert "eligible_review_with_context_only_relevance" in validation["item_issues"][0]["issues"]


def test_partial_w1_tc_review_is_disabled_no_partial_acceptance():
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
    assert not validation["valid"], validation
    assert validation["partial_accept"] is False
    assert partial["reviewed_w1"] == []
    assert "partial_w1_tc_review_disabled_complete_llm_review_required" in validation["issues"]
    assert "W1_E001" in validation["missing_w1_ids"]
    assert "W1_E002" in validation["missing_w1_ids"]


def test_iso_review_contract_rejects_retained_tc_without_entity_class():
    review = {
        "schema_version": "iso21448_tc_review_v1",
        "review_contract": {
            "input_candidate_count": 1,
            "partitioned_source_tc_ids": ["TC_01"],
            "unassigned_source_tc_ids": [],
            "all_candidates_partitioned": True,
            "empty_review_reason": "",
        },
        "reviewed_tcs": [
            {
                "source_tc_ids": ["TC_01"],
                "decision": "retain",
                "strength": "strong",
                "tc_text": "A roadside barrier partially screens objects behind it.",
                "visible_condition": "A roadside barrier partially screens objects behind it.",
                "affected_entity_class": "",
                "open_world_entity_label": "roadside barrier",
                "scope": "right_roadside",
                "mechanisms": ["partial_occlusion"],
                "support_w1": ["W1_E001"],
                "sotif_chain": {"primary_affected_functions": [{"function": "observability"}]},
                "semantic_verdict": {
                    "ordinary_visible_state": False,
                    "generic_presence_only": False,
                    "sotif_trigger_strength": "strong",
                    "has_visible_perception_limiting_condition": True,
                    "direct_functional_insufficiency_supported": True,
                },
            }
        ],
        "audit_only_tcs": [],
        "dropped_tcs": [],
    }
    validation = validate_iso_review_contract(review, ["TC_01"])
    assert not validation["valid"], validation
    assert "reviewed_tcs[1]_missing_or_invalid_affected_entity_class" in validation["issues"]


def test_iso_review_contract_reports_invalid_mechanism_values():
    review = {
        "schema_version": "iso21448_tc_review_v1",
        "review_contract": {
            "input_candidate_count": 1,
            "partitioned_source_tc_ids": ["TC_01"],
            "unassigned_source_tc_ids": [],
            "all_candidates_partitioned": True,
            "empty_review_reason": "",
        },
        "reviewed_tcs": [
            {
                "source_tc_ids": ["TC_01"],
                "decision": "retain",
                "strength": "strong",
                "tc_text": "Two small riders are close together near the roadside.",
                "visible_condition": "Two small riders are close together near the roadside.",
                "affected_entity_class": "vru",
                "open_world_entity_label": "rider pair",
                "scope": "front_right",
                "mechanisms": ["grouped_movement"],
                "support_w1": ["W1_E001"],
                "sotif_chain": {"primary_affected_functions": [{"function": "observability"}]},
                "semantic_verdict": {
                    "ordinary_visible_state": False,
                    "generic_presence_only": False,
                    "sotif_trigger_strength": "strong",
                    "has_visible_perception_limiting_condition": True,
                    "direct_functional_insufficiency_supported": True,
                },
            }
        ],
        "audit_only_tcs": [],
        "dropped_tcs": [],
    }
    validation = validate_iso_review_contract(review, ["TC_01"])
    assert not validation["valid"], validation
    assert "grouped_movement" in validation["item_issues"][0]["invalid_mechanisms"]
    assert "motion_blur" in validation["item_issues"][0]["allowed_mechanisms"]


def test_w1_tc_eligibility_repair_prompt_keeps_llm_only_contract():
    visual_obj = make_visual_w1()
    previous = {
        "schema_version": "w1_tc_eligibility_review_v1",
        "reviewed_w1": [
            {
                "evidence_id": "W1_E001",
                "tc_eligibility": "eligible",
                "functional_entity_class": "traffic_control",
                "open_world_label": "traffic signal",
                "visual_state": "partly hidden",
                "candidate_mechanisms": ["occlusion"],
                "candidate_functions": ["sign recognition"],
                "driving_relevance": "critical",
                "visual_trigger_reason": "Previous output used invalid enum values.",
                "review_confidence": "probable",
            }
        ],
    }
    validation = validate_w1_tc_eligibility_review(previous, ["W1_E001"])
    prompt = _build_w1_tc_eligibility_repair_prompt(visual_obj, previous, validation)
    assert "previous_review_json" in prompt
    assert "validation_errors" in prompt
    assert "No Python enum normalization" in prompt
    assert "no partial acceptance" in prompt
    assert "Do not create, rename, merge, or drop W1 IDs" in W1_TC_ELIGIBILITY_REVIEW_REPAIR_PROMPT
    assert "audit_only" in W1_TC_ELIGIBILITY_REVIEW_REPAIR_PROMPT
    assert "visual_state is also an enum token" in W1_TC_ELIGIBILITY_REVIEW_REPAIR_PROMPT


def test_w1_tc_invalid_record_repair_prompt_is_surgical_and_llm_only():
    visual_obj = make_visual_w1()
    previous = {
        "schema_version": "w1_tc_eligibility_review_v1",
        "reviewed_w1": [
            {
                "evidence_id": "W1_E001",
                "tc_eligibility": "eligible",
                "functional_entity_class": "traffic_control",
                "open_world_label": "traffic signal",
                "visual_state": "clear",
                "candidate_mechanisms": ["rule uncertainty"],
                "candidate_functions": ["sign reading"],
                "driving_relevance": "critical",
                "visual_trigger_reason": "Invalid enums need LLM re-review.",
                "review_confidence": "probable",
            }
        ],
    }
    validation = validate_w1_tc_eligibility_review(previous, ["W1_E001"])
    prompt = _build_w1_tc_invalid_record_repair_prompt(visual_obj, previous, validation, ["W1_E001"])
    assert "repair_w1_ids" in prompt
    assert "previous_invalid_records" in prompt
    assert "Python will only merge" in prompt
    assert "Return exactly one reviewed_w1 record for every evidence_id listed" in W1_TC_ELIGIBILITY_INVALID_RECORD_REPAIR_PROMPT
    assert "no other records" in W1_TC_ELIGIBILITY_INVALID_RECORD_REPAIR_PROMPT
    assert "visual_state must be exactly one allowed_visual_states token" in W1_TC_ELIGIBILITY_INVALID_RECORD_REPAIR_PROMPT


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
                "precision_check": precision_check(),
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
                "precision_check": precision_check(),
            },
            {
                "tc_id": "TC_01",
                "pl_key": "PL_free_space_occupancy_limitation",
                "relevance_label": "strong",
                "semantic_reason": "Invalid PL key should be dropped, not rewritten.",
                "evidence_basis": ["W1_E001"],
                "precision_check": precision_check(),
            },
        ],
        "rejected_links": [],
    }
    original = validate_llm_tc_pl_mapping(obj, ["TC_01"], ["W1_E001"], use_student_pl_keys=True)
    partial, validation = _partial_valid_llm_tc_pl_mapping(obj, ["TC_01"], ["W1_E001"], original, use_student_pl_keys=True)
    assert validation["valid"], validation
    assert validation["partial_accept"] is True
    assert [x["pl_key"] for x in partial["tc_pl_links"]] == ["PL_traffic_control_limitation"]
    assert "pl_key" not in validation["dropped_invalid_items"][0]
    assert validation["dropped_invalid_items"][0]["pl_key_status"] == "invalid_or_unaccepted"
    assert "pl_key" not in validation["original_validation"]["item_issues"][0]


def test_iso_review_contract_rejects_empty_partition_for_nonempty_input():
    review = {
        "schema_version": "iso21448_tc_review_v1",
        "review_contract": {
            "input_candidate_count": 1,
            "partitioned_source_tc_ids": [],
            "unassigned_source_tc_ids": ["TC_01"],
            "all_candidates_partitioned": False,
            "empty_review_reason": "bad empty partition",
        },
        "reviewed_tcs": [],
        "audit_only_tcs": [],
        "dropped_tcs": [],
    }
    validation = validate_iso_review_contract(review, ["TC_01"])
    assert not validation["valid"]
    assert "empty_review_partition_for_nonempty_input" in validation["issues"]
    assert "unassigned_source_tc_ids" in validation["issues"]


def test_iso_review_contract_accepts_all_audit_or_drop_partition():
    review = {
        "schema_version": "iso21448_tc_review_v1",
        "review_contract": {
            "input_candidate_count": 2,
            "partitioned_source_tc_ids": ["TC_01", "TC_02"],
            "unassigned_source_tc_ids": [],
            "all_candidates_partitioned": True,
            "empty_review_reason": "all candidates are ordinary presence only",
        },
        "reviewed_tcs": [],
        "audit_only_tcs": [{"source_tc_ids": ["TC_01"], "reason": "weak"}],
        "dropped_tcs": [{"source_tc_ids": ["TC_02"], "reason": "not a TC"}],
    }
    validation = validate_iso_review_contract(review, ["TC_01", "TC_02"])
    assert validation["valid"], validation


def test_deprecated_pl_candidates_removed_from_tc_chain_without_semantic_repair():
    rec = {"sotif_chain": {"primary_affected_functions": [], "pl_candidates": ["PL_free_space_occupancy_limitation"]}}
    removed = strip_deprecated_tc_pl_candidates(rec)
    assert removed is True
    assert "pl_candidates" not in rec["sotif_chain"]
    assert rec["removed_deprecated_tc_pl_candidate_field"] is True


def test_tc_pl_mapping_requires_precision_check_for_strong_links():
    obj = {
        "schema_version": "llm_tc_pl_mapping_v1",
        "tc_pl_links": [
            {
                "tc_id": "TC_01",
                "pl_key": "PL_traffic_control_limitation",
                "relevance_label": "strong",
                "semantic_reason": "reason exists but precision contract is missing",
                "evidence_basis": ["W1_E001"],
            }
        ],
        "rejected_links": [],
    }
    validation = validate_llm_tc_pl_mapping(obj, ["TC_01"], ["W1_E001"], use_student_pl_keys=True)
    assert not validation["valid"]
    assert "missing_precision_check" in validation["item_issues"][0]["issues"]


def test_prompts_encode_contracts_without_python_semantic_fallback():
    assert "Never return" in ISO21448_TC_REVIEW_AND_MERGE_PROMPT
    assert "review_contract" in ISO21448_TC_REVIEW_AND_MERGE_PROMPT
    assert "Do not output pl_candidates" in ISO21448_TC_REVIEW_AND_MERGE_PROMPT
    assert "exact identifiers" in STUDENT_TC_PRIORITY_RANK_PROMPT
    assert "Do not use keyword matching" in STUDENT_TC_PRIORITY_RANK_PROMPT
    assert "license" in ISO21448_TC_REVIEW_AND_MERGE_PROMPT
    assert "plate strings" in ISO21448_TC_REVIEW_AND_MERGE_PROMPT
    assert "traffic-control rule semantics" in ISO21448_TC_REVIEW_AND_MERGE_PROMPT
    assert "speed-limit-30" in ISO21448_TC_REVIEW_AND_MERGE_PROMPT
    assert "Do not require the hidden object or future hazard to be visible" in ISO21448_TC_REVIEW_AND_MERGE_PROMPT
    assert "blocked line-of-sight or boundary ambiguity" in ISO21448_TC_REVIEW_AND_MERGE_PROMPT
    assert "mechanisms must contain only exact allowed enum tokens" in ISO21448_TC_REVIEW_AND_MERGE_PROMPT
    assert "temporary_traffic_control" in ISO21448_TC_REVIEW_AND_MERGE_PROMPT
    assert "bus restriction" in STUDENT_TC_PRIORITY_RANK_PROMPT
    assert "direct_support_w1" in ISO21448_TC_REVIEW_AND_MERGE_PROMPT
    assert "main visible anchor" in ISO21448_TC_REVIEW_AND_MERGE_PROMPT
    assert "Cover all active PLs" in STUDENT_TC_PRIORITY_RANK_PROMPT
    assert "license plate area" in ISO21448_TC_REVIEW_AND_MERGE_PROMPT
    assert "advertisement text or graphics" in ISO21448_TC_REVIEW_AND_MERGE_PROMPT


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


def test_student_target_uses_llm_strong_links_without_python_pl_function_filter():
    student = {
        "active_tcs": [
            {
                "tc_id": "TC_01",
                "tc_statement": "A white van partially occludes a sedan in the adjacent lane.",
                "affected_functions": ["observability"],
                "primary_w1_ids": ["W1_E001"],
                "sotif_chain": {
                    "primary_affected_functions": [
                        {"function": "observability", "directness": "direct"}
                    ]
                },
            }
        ],
        "active_pls": ["PL_object_detection_limitation"],
        "tc_pl_links": [
            {
                "tc_id": "TC_01",
                "pl_key": "PL_object_detection_limitation",
                "relevance_label": "strong",
            }
        ],
    }
    rank = {
        "ranking_meta": {"source": "llm_student_tc_priority_rank"},
        "ranked_tcs": [
            {
                "tc_id": "TC_01",
                "student_priority_rank": 1,
                "student_keep": True,
                "priority_reason": "direct LLM strong TC-PL link",
                "unique_pl_coverage": ["PL_object_detection_limitation"],
            }
        ],
    }
    target = build_student_visual_tc_pl_lite_target_v6(student, make_internal_ledger(), student_tc_rank=rank)
    assert target["decision"] == "activate", target
    assert target["pl"] == [{"key": "PL_object_detection_limitation", "tc": ["T1"]}]


def test_student_target_blocks_when_active_pl_would_be_dropped():
    student = {
        "active_tcs": [
            {
                "tc_id": "TC_01",
                "tc_statement": "A front-right traffic signal is partly hidden by roadside fencing.",
                "affected_functions": ["traffic_control_recognition"],
                "primary_w1_ids": ["W1_E001"],
            },
            {
                "tc_id": "TC_02",
                "tc_statement": "A lane marking is partly hidden by glare.",
                "affected_functions": ["road_structure_boundary"],
                "primary_w1_ids": ["W1_E001"],
            },
        ],
        "active_pls": ["PL_traffic_control_limitation", "PL_road_structure_limitation"],
        "tc_pl_links": [
            {
                "tc_id": "TC_01",
                "pl_key": "PL_traffic_control_limitation",
                "relevance_label": "strong",
            },
            {
                "tc_id": "TC_02",
                "pl_key": "PL_road_structure_limitation",
                "relevance_label": "strong",
            },
        ],
    }
    rank = {
        "ranking_meta": {"source": "llm_student_tc_priority_rank"},
        "ranked_tcs": [
            {
                "tc_id": "TC_01",
                "student_priority_rank": 1,
                "student_keep": True,
                "priority_reason": "traffic signal is compact",
                "unique_pl_coverage": ["PL_traffic_control_limitation"],
            }
        ],
    }
    target = build_student_visual_tc_pl_lite_target_v6(student, make_internal_ledger(), student_tc_rank=rank)
    quality = {"valid": True, "issues": []}
    manifest = build_student_visual_tc_pl_lite_manifest_v6(target, student, rank, quality)
    assert target == {"v": "stc6", "decision": "abstain", "ve": [], "tc": [], "pl": []}
    assert manifest["not_for_training"] is True
    assert manifest["blocked_reason"] == "student_lite_dropped_active_pl_no_python_coverage_fallback"


def test_student_target_keeps_llm_salient_distinct_tc_with_overlapping_pl():
    student = {
        "active_tcs": [
            {
                "tc_id": "TC_01",
                "tc_statement": "A continuous construction barrier screens the roadside behind the guardrail.",
                "affected_functions": ["observability", "road_structure_boundary"],
                "primary_w1_ids": ["W1_E001"],
            },
            {
                "tc_id": "TC_02",
                "tc_statement": "Traffic cones partially cover the striped curb edge near the left roadside.",
                "affected_functions": ["road_structure_boundary"],
                "primary_w1_ids": ["W1_E002"],
            },
        ],
        "active_pls": ["PL_road_structure_limitation"],
        "tc_pl_links": [
            {
                "tc_id": "TC_01",
                "pl_key": "PL_road_structure_limitation",
                "relevance_label": "strong",
            },
            {
                "tc_id": "TC_02",
                "pl_key": "PL_road_structure_limitation",
                "relevance_label": "strong",
            },
        ],
    }
    rank = {
        "ranking_meta": {"source": "llm_student_tc_priority_rank"},
        "ranked_tcs": [
            {
                "tc_id": "TC_01",
                "student_priority_rank": 1,
                "student_keep": True,
                "priority_reason": "salient roadside screening anchor",
                "unique_pl_coverage": ["PL_road_structure_limitation"],
            },
            {
                "tc_id": "TC_02",
                "student_priority_rank": 2,
                "student_keep": True,
                "priority_reason": "distinct cone-curb occlusion anchor with overlapping PL",
                "unique_pl_coverage": [],
            },
        ],
    }
    target = build_student_visual_tc_pl_lite_target_v6(student, make_internal_ledger(), student_tc_rank=rank)
    assert target["decision"] == "activate", target
    assert [tc["id"] for tc in target["tc"]] == ["T1", "T2"]
    assert target["pl"] == [{"key": "PL_road_structure_limitation", "tc": ["T1", "T2"]}]


def test_student_no_salient_overlap_ablation_drops_overlapping_tc():
    student = {
        "active_tcs": [
            {
                "tc_id": "TC_01",
                "tc_statement": "A continuous construction barrier screens the roadside behind the guardrail.",
                "affected_functions": ["road_structure_boundary"],
                "primary_w1_ids": ["W1_E001"],
            },
            {
                "tc_id": "TC_02",
                "tc_statement": "Traffic cones partially cover the striped curb edge near the left roadside.",
                "affected_functions": ["road_structure_boundary"],
                "primary_w1_ids": ["W1_E002"],
            },
        ],
        "active_pls": ["PL_road_structure_limitation"],
        "tc_pl_links": [
            {"tc_id": "TC_01", "pl_key": "PL_road_structure_limitation", "relevance_label": "strong"},
            {"tc_id": "TC_02", "pl_key": "PL_road_structure_limitation", "relevance_label": "strong"},
        ],
    }
    rank = {
        "ranking_meta": {"source": "llm_student_tc_priority_rank"},
        "ranked_tcs": [
            {"tc_id": "TC_01", "student_priority_rank": 1, "student_keep": True, "priority_reason": "first anchor"},
            {"tc_id": "TC_02", "student_priority_rank": 2, "student_keep": True, "priority_reason": "second anchor"},
        ],
    }
    target = build_student_visual_tc_pl_lite_target_v6(
        student,
        make_internal_ledger(),
        student_tc_rank=rank,
        keep_salient_overlap=False,
    )
    assert target["decision"] == "activate", target
    assert [tc["id"] for tc in target["tc"]] == ["T1"]
    assert target["pl"] == [{"key": "PL_road_structure_limitation", "tc": ["T1"]}]


def test_student_answer_only_target_v13():
    student = {
        "active_pls": ["PL_road_structure_limitation", "PL_traffic_control_limitation"],
        "abstain": False,
    }
    target = build_student_answer_only_target_v13(student)
    quality = validate_student_answer_only_target_v13(target)
    assert target == {
        "v": "ans1",
        "decision": "activate",
        "pl": ["PL_road_structure_limitation", "PL_traffic_control_limitation"],
    }
    assert quality["valid"] is True


def test_ablation_config_and_no_iso_raw_tc_routing():
    cfg = _ablation_config("no_iso_review")
    assert cfg["use_iso_review"] is False
    tc_generation = {
        "image_first_tc_generation": {
            "raw_tc_candidates": [
                {
                    "tc_id": "TC_01",
                    "tc_statement": "A van blocks the crosswalk ahead.",
                    "affected_entity_class": "vehicle",
                    "scope": "front_center",
                    "mechanisms": ["partial_occlusion"],
                    "cited_w1_evidence": ["W1_E001"],
                }
            ]
        },
        "triggering_conditions": [],
        "generation_meta": {"source": "image_first"},
    }
    routed, generated = _ablation_raw_tcs_without_iso_review(tc_generation)
    assert len(generated) == 1
    assert generated[0]["source"] == "ablation_no_iso_review_raw_tc"
    assert routed["generation_meta"]["ablation_mode"] == "no_iso_review"
    assert routed["image_first_tc_generation"]["iso21448_tc_review"]["review_meta"]["source"] == "ablation_no_iso_review_skipped"


def test_pl_precision_validation_can_be_disabled_for_ablation():
    obj = {
        "schema_version": "llm_tc_pl_mapping_v1",
        "tc_pl_links": [
            {
                "tc_id": "TC_01",
                "pl_key": "PL_road_structure_limitation",
                "relevance_label": "strong",
                "semantic_reason": "direct but precision field intentionally absent for ablation",
                "evidence_basis": ["W1_E001"],
            }
        ],
        "rejected_links": [],
    }
    strict = validate_llm_tc_pl_mapping(
        obj,
        ["TC_01"],
        ["W1_E001"],
        require_precision_check=True,
    )
    loose = validate_llm_tc_pl_mapping(
        obj,
        ["TC_01"],
        ["W1_E001"],
        require_precision_check=False,
    )
    assert strict["valid"] is False
    assert loose["valid"] is True


def test_no_pl_precision_ablation_uses_prompt_level_ablation_contract():
    strict_prompt = _tc_pl_mapping_prompt(require_precision_check=True)
    ablation_prompt = _tc_pl_mapping_prompt(require_precision_check=False)
    assert "Every strong tc_pl_links item must pass the precision_check" in strict_prompt
    assert "intentionally does not require the precision_check object" in ablation_prompt
    assert "Every strong tc_pl_links item must pass the precision_check" not in ablation_prompt


def test_replay_student_answer_only_from_full_trace_without_api():
    full = {
        "sample_id": "mock",
        "evidence_ledger": make_internal_ledger(),
        "tc_generation": {
            "triggering_conditions": [
                {
                    "tc_id": "TC_01",
                    "tc_statement": "A construction barrier screens the left roadside curb.",
                    "affected_functions": ["road_structure_boundary"],
                    "primary_w1_ids": ["W1_E001"],
                    "cited_w1_evidence": ["W1_E001"],
                }
            ],
            "generation_meta": {"source": "mock_full_trace"},
        },
        "tc_verification_report": {"records": []},
        "tc_reliability_gate": {
            "retained_tcs": [
                {
                    "tc_id": "TC_01",
                    "tc_statement": "A construction barrier screens the left roadside curb.",
                    "affected_functions": ["road_structure_boundary"],
                    "primary_w1_ids": ["W1_E001"],
                    "cited_w1_evidence": ["W1_E001"],
                    "confidence_label": "confirmed",
                }
            ],
            "audit_only_tcs": [],
            "rejected_tcs": [],
        },
        "tc_pl_mapping": {
            "tc_pl_links": [
                {
                    "tc_id": "TC_01",
                    "pl_key": "PL_road_structure_limitation",
                    "relevance_label": "strong",
                }
            ],
            "rejected_tc_pl_links": [],
        },
        "student_tc_priority_rank": {
            "ranking_meta": {"source": "llm_student_tc_priority_rank"},
            "ranked_tcs": [
                {
                    "tc_id": "TC_01",
                    "student_priority_rank": 1,
                    "student_keep": True,
                    "priority_reason": "direct road-structure limitation",
                }
            ],
        },
    }
    result = run_sotif_v13_replay_ablation_from_result(
        full,
        ablation_mode="student_answer_only",
        write_outputs=False,
    )
    assert result["student_ablation_target"]["v"] == "ans1"
    assert result["student_ablation_target"]["decision"] == "activate"
    assert result["student_ablation_target"]["pl"] == ["PL_road_structure_limitation"]
    assert result["pipeline_summary"]["ablation_mode"] == "student_answer_only"


if __name__ == "__main__":
    for name, fn in sorted(globals().items()):
        if name.startswith("test_") and callable(fn):
            fn()
            print(f"PASS {name}")
