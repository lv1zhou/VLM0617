#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Create Phase-1 teacher quality audit sheets and paper-style summaries.

This tool is intentionally conservative. It does not decide semantic TC
validity, image grounding, presence-only errors, duplicate semantics, or PL
correctness with Python word rules. It only extracts trace artifacts, checks
schema/citation consistency, emits human/LLM audit fields, and summarizes
filled audit labels when they are provided.
"""

from __future__ import annotations

import argparse
import csv
import json
from collections import defaultdict
from pathlib import Path
from typing import Any, Dict, Iterable, List, Sequence


SAMPLE_AUDIT_FIELDS = [
    "review_teacher_artifact_score",
    "review_salient_recall",
    "review_abstain_correct",
    "review_sample_notes",
]

TC_AUDIT_FIELDS = [
    "review_tc_valid",
    "review_image_grounded",
    "review_presence_only",
    "review_duplicate_of",
    "review_salient_condition_missed",
    "review_specificity_score",
    "review_risk_chain_score",
    "review_salience_score",
    "review_missing_salient_condition",
    "review_notes",
]

PL_AUDIT_FIELDS = [
    "review_pl_correct",
    "review_over_broad_pl",
    "review_tc_pl_directness_score",
    "review_missing_pl",
    "review_notes",
]

GOLD_REFERENCE_FIELDS = [
    "gold_should_activate",
    "gold_tc_id",
    "gold_tc_text",
    "gold_visible_anchor",
    "gold_region",
    "gold_trigger_mechanism",
    "gold_affected_functions",
    "gold_pl_keys",
    "gold_notes",
]

TC_MATCH_FIELDS = [
    "matched_gold_tc_ids",
    "tc_match_status",
    "tc_match_notes",
]

TC_PL_LINK_MATCH_FIELDS = [
    "matched_gold_tc_id",
    "link_match_status",
    "link_match_notes",
]


def as_dict(value: Any) -> Dict[str, Any]:
    return value if isinstance(value, dict) else {}


def as_list(value: Any) -> List[Any]:
    return value if isinstance(value, list) else []


def clean(value: Any) -> str:
    return str(value).strip() if value is not None else ""


def sample_key(value: Any) -> str:
    text = clean(value).replace("\\", "/").split("/")[-1].lower()
    if text.endswith(".jpg"):
        text = text[:-4]
    if text.endswith("_jpg"):
        text = text[:-4]
    if text.endswith(".jpeg"):
        text = text[:-5]
    if text.endswith("_jpeg"):
        text = text[:-5]
    return text


def compact_json(value: Any) -> str:
    if value in (None, "", [], {}):
        return ""
    return json.dumps(value, ensure_ascii=False, separators=(",", ":"))


def load_json(path: Path) -> Dict[str, Any]:
    try:
        return as_dict(json.loads(path.read_text(encoding="utf-8")))
    except Exception:
        return {}


def load_csv_rows(path: Path) -> List[Dict[str, str]]:
    if not path.exists():
        return []
    with path.open("r", encoding="utf-8-sig", newline="") as f:
        return [dict(row) for row in csv.DictReader(f)]


def write_csv(path: Path, rows: Sequence[Dict[str, Any]], fields: Sequence[str]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8-sig", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(fields), extrasaction="ignore")
        writer.writeheader()
        for row in rows:
            writer.writerow({field: row.get(field, "") for field in fields})


def iter_run_dirs(root: Path) -> Iterable[Path]:
    if root.is_file() and root.name == "v13_evidence_pipeline_result.json":
        yield root.parent
        return
    if not root.exists():
        return
    for result_path in sorted(root.glob("**/v13_evidence_pipeline_result.json")):
        yield result_path.parent


def result_for_run(run_dir: Path) -> Dict[str, Any]:
    return load_json(run_dir / "v13_evidence_pipeline_result.json")


def latest_run_dirs(run_dirs: Sequence[Path]) -> List[Path]:
    latest: Dict[tuple[str, str], Path] = {}
    for run_dir in run_dirs:
        result = result_for_run(run_dir)
        if not result:
            continue
        key = (mode_for_run(result, run_dir), sample_id_for_run(result, run_dir))
        current = latest.get(key)
        if current is None:
            latest[key] = run_dir
            continue
        current_result = current / "v13_evidence_pipeline_result.json"
        candidate_result = run_dir / "v13_evidence_pipeline_result.json"
        if candidate_result.stat().st_mtime >= current_result.stat().st_mtime:
            latest[key] = run_dir
    return [latest[key] for key in sorted(latest)]


def mode_for_run(result: Dict[str, Any], run_dir: Path) -> str:
    summary = as_dict(result.get("pipeline_summary"))
    ablation = as_dict(result.get("ablation_config"))
    mode = clean(ablation.get("ablation_mode") or summary.get("ablation_mode"))
    if mode:
        return mode
    for part in reversed(run_dir.parts):
        if part in {
            "full",
            "direct_vlm_one_shot",
            "no_iso_review",
            "no_pl_precision",
            "student_answer_only",
            "student_no_salient_overlap",
        }:
            return part
    return "unknown"


def sample_id_for_run(result: Dict[str, Any], run_dir: Path) -> str:
    return clean(result.get("sample_id")) or run_dir.parent.name


def image_ref_for_run(result: Dict[str, Any]) -> str:
    student = as_dict(result.get("student_structured"))
    if clean(student.get("image_path")):
        return clean(student.get("image_path"))
    if clean(student.get("image_url")):
        return clean(student.get("image_url"))
    return clean(result.get("image_ref"))


def evidence_items(result: Dict[str, Any], run_dir: Path) -> Dict[str, Dict[str, Any]]:
    ledger = as_dict(result.get("evidence_ledger")) or load_json(run_dir / "v13_evidence_ledger.json")
    items = as_list(ledger.get("w1_evidence_items"))
    if not items:
        items = as_list(ledger.get("w1_visual_evidence_items"))
    out: Dict[str, Dict[str, Any]] = {}
    for item in items:
        item_dict = as_dict(item)
        evidence_id = clean(item_dict.get("evidence_id") or item_dict.get("id"))
        if evidence_id:
            out[evidence_id] = item_dict
    return out


def tc_text(tc: Dict[str, Any]) -> str:
    return clean(
        tc.get("description")
        or tc.get("tc_statement")
        or tc.get("visible_condition")
        or tc.get("text")
        or tc.get("challenge_text")
    )


def tc_id(tc: Dict[str, Any], index: int) -> str:
    return clean(tc.get("tc_id") or tc.get("id") or f"TC_{index:02d}")


def cited_w1_ids(tc: Dict[str, Any]) -> List[str]:
    ids: List[str] = []
    for key in [
        "cited_w1_evidence",
        "cited_evidence_ids",
        "support_w1",
        "direct_support_w1",
        "primary_w1_ids",
    ]:
        for value in as_list(tc.get(key)):
            value_text = clean(value)
            if value_text and value_text not in ids:
                ids.append(value_text)
    return ids


def tc_records(result: Dict[str, Any]) -> List[Dict[str, Any]]:
    gate = as_dict(result.get("tc_reliability_gate"))
    records: List[Dict[str, Any]] = []
    for disposition, key in [
        ("retained", "retained_tcs"),
        ("audit_only", "audit_only_tcs"),
        ("rejected", "rejected_tcs"),
    ]:
        for tc in as_list(gate.get(key)):
            row = as_dict(tc).copy()
            row["_disposition"] = disposition
            records.append(row)
    if records:
        return records

    generated = as_list(as_dict(result.get("tc_generation")).get("triggering_conditions"))
    for tc in generated:
        row = as_dict(tc).copy()
        row["_disposition"] = "generated"
        records.append(row)
    if records:
        return records

    target = as_dict(result.get("student_ablation_target")) or as_dict(result.get("student_visual_tc_pl_lite_target"))
    for tc in as_list(target.get("tc")):
        row = as_dict(tc).copy()
        row["_disposition"] = "direct_or_student_target"
        records.append(row)
    return records


def verification_by_tc(result: Dict[str, Any]) -> Dict[str, Dict[str, Any]]:
    report = as_dict(result.get("tc_verification_report"))
    out: Dict[str, Dict[str, Any]] = {}
    for item in as_list(report.get("tc_verification")):
        item_dict = as_dict(item)
        key = clean(item_dict.get("tc_id"))
        if key:
            out[key] = item_dict
    return out


def tc_pl_links(result: Dict[str, Any], run_dir: Path) -> List[Dict[str, Any]]:
    mapping = load_json(run_dir / "v13_tc_pl_links.json")
    if not mapping:
        mapping = as_dict(result.get("tc_pl_mapping"))
    links = as_list(mapping.get("tc_pl_links"))
    if links:
        return [as_dict(x) for x in links]

    rows: List[Dict[str, Any]] = []
    for pl in as_list(result.get("pl_hypotheses")):
        pl_dict = as_dict(pl)
        pl_key = clean(pl_dict.get("pl_key") or pl_dict.get("key"))
        for tc in as_list(pl_dict.get("supporting_tcs")):
            tc_dict = as_dict(tc)
            rows.append({
                "tc_id": tc_dict.get("tc_id"),
                "pl_key": pl_key,
                "relevance_label": tc_dict.get("relevance_label"),
                "role": "supporting",
                "semantic_reason": pl_dict.get("activation_reason"),
            })
    return rows


def pl_keys_from_target(target: Dict[str, Any]) -> List[str]:
    keys: List[str] = []
    for item in as_list(target.get("pl")):
        if isinstance(item, dict):
            key = clean(item.get("key") or item.get("pl_key") or item.get("pl"))
        else:
            key = clean(item)
        if key and key not in keys:
            keys.append(key)
    return keys


def target_for_result(result: Dict[str, Any], run_dir: Path) -> Dict[str, Any]:
    for key in ["student_ablation_target", "student_visual_tc_pl_lite_target"]:
        target = as_dict(result.get(key))
        if target:
            return target
    return load_json(run_dir / "student_visual_tc_pl_lite_target_v6.json")


def hard_truncation_detected(target: Dict[str, Any]) -> bool:
    text = json.dumps(target, ensure_ascii=False)
    return "..." in text or "…" in text


def collect_rows(run_dirs: Iterable[Path]) -> tuple[List[Dict[str, Any]], List[Dict[str, Any]], List[Dict[str, Any]]]:
    sample_rows: List[Dict[str, Any]] = []
    tc_rows: List[Dict[str, Any]] = []
    pl_rows: List[Dict[str, Any]] = []

    for run_dir in run_dirs:
        result = result_for_run(run_dir)
        if not result:
            continue
        summary = as_dict(result.get("pipeline_summary"))
        mode = mode_for_run(result, run_dir)
        sample_id = sample_id_for_run(result, run_dir)
        key = sample_key(sample_id)
        image_ref = image_ref_for_run(result)
        evidence = evidence_items(result, run_dir)
        verification = verification_by_tc(result)
        target = target_for_result(result, run_dir)
        links = tc_pl_links(result, run_dir)
        links_by_tc: Dict[str, List[Dict[str, Any]]] = defaultdict(list)
        for link in links:
            links_by_tc[clean(link.get("tc_id"))].append(link)

        decision = clean(target.get("decision"))
        if not decision:
            decision = "abstain" if summary.get("abstain") else "activate"
        student_valid = summary.get("student_ablation_valid", summary.get("student_lite_v6_valid"))
        sample_rows.append({
            "mode": mode,
            "sample_key": key,
            "sample_id": sample_id,
            "decision": decision,
            "image_ref": image_ref,
            "run_dir": str(run_dir),
            "num_w1_evidence": summary.get("num_w1_evidence", len(evidence)),
            "num_tc_eligible_evidence": summary.get("num_tc_eligible_evidence", ""),
            "num_generated_tcs": summary.get("num_generated_tcs", ""),
            "num_retained_tcs": summary.get("num_retained_tcs", ""),
            "num_audit_only_tcs": summary.get("num_audit_only_tcs", ""),
            "num_rejected_tcs": summary.get("num_rejected_tcs", ""),
            "num_tc_pl_links": summary.get("num_tc_pl_links", len(links)),
            "num_pl_hypotheses": summary.get("num_pl_hypotheses", ""),
            "student_valid": student_valid,
            "student_tc_count": len(as_list(target.get("tc"))),
            "student_pl_count": len(as_list(target.get("pl"))),
            "student_pl_keys": ";".join(pl_keys_from_target(target)),
            "dropped_active_pl": summary.get("student_lite_v6_dropped_unique_pl", ""),
            "compression_ratio": summary.get("student_lite_v6_compression_ratio", ""),
            "hard_truncation_detected": hard_truncation_detected(target),
        })
        for field in SAMPLE_AUDIT_FIELDS:
            sample_rows[-1][field] = ""

        for index, tc in enumerate(tc_records(result), 1):
            tc_key = tc_id(tc, index)
            cited = cited_w1_ids(tc)
            missing = [eid for eid in cited if eid not in evidence]
            verify = verification.get(tc_key, {})
            linked = links_by_tc.get(tc_key, [])
            base = {
                "mode": mode,
                "sample_key": key,
                "sample_id": sample_id,
                "tc_id": tc_key,
                "tc_disposition": clean(tc.get("_disposition")),
                "tc_text": tc_text(tc),
                "affected_functions": compact_json(tc.get("affected_functions") or tc.get("affected_operational_questions")),
                "affected_question": clean(tc.get("affected_operational_question") or tc.get("question")),
                "visible_objects": compact_json(tc.get("visible_objects")),
                "condition_type": compact_json(tc.get("condition_type")),
                "mechanisms": compact_json(tc.get("mechanisms") or tc.get("sotif_mechanism")),
                "scope": clean(tc.get("scope")),
                "confidence": clean(tc.get("confidence") or tc.get("confidence_label")),
                "severity": clean(tc.get("severity") or tc.get("severity_label")),
                "group_id": clean(tc.get("group_id") or tc.get("visual_trigger_group_id")),
                "cited_w1": ";".join(cited),
                "citation_count": len(cited),
                "missing_cited_w1": ";".join(missing),
                "all_cited_w1_exist": bool(cited) and not missing,
                "support_label": clean(verify.get("support_label")),
                "support_score_label": clean(verify.get("support_score_label")),
                "verification_pass": verify.get("verification_pass", ""),
                "verification_reason": clean(verify.get("verification_reason")),
                "linked_pls": ";".join(clean(x.get("pl_key")) for x in linked if clean(x.get("pl_key"))),
                "linked_pl_relevance": compact_json([
                    {
                        "pl_key": clean(x.get("pl_key")),
                        "relevance": clean(x.get("relevance_label")),
                        "role": clean(x.get("role")),
                    }
                    for x in linked
                ]),
                "image_ref": image_ref,
                "run_dir": str(run_dir),
            }
            for field in TC_AUDIT_FIELDS:
                base[field] = ""
            tc_rows.append(base)

        for link in links:
            tc_key = clean(link.get("tc_id"))
            precision = as_dict(link.get("precision_check"))
            row = {
                "mode": mode,
                "sample_key": key,
                "sample_id": sample_id,
                "tc_id": tc_key,
                "pl_key": clean(link.get("pl_key")),
                "canonical_pl_key": clean(link.get("canonical_pl_key")),
                "relevance_label": clean(link.get("relevance_label")),
                "role": clean(link.get("role")),
                "semantic_reason": clean(link.get("semantic_reason") or link.get("reasoning")),
                "evidence_basis": compact_json(link.get("evidence_basis")),
                "precision_check": compact_json(precision),
                "directly_supported_by_tc_text": precision.get("directly_supported_by_tc_text", ""),
                "directly_supported_by_image": precision.get("directly_supported_by_image", ""),
                "uses_primary_affected_function": precision.get("uses_primary_affected_function", ""),
                "not_only_secondary_or_downstream": precision.get("not_only_secondary_or_downstream", ""),
                "image_ref": image_ref,
                "run_dir": str(run_dir),
            }
            for field in PL_AUDIT_FIELDS:
                row[field] = ""
            pl_rows.append(row)

    return sample_rows, tc_rows, pl_rows


def boolish_yes(value: Any) -> str:
    text = clean(value).lower()
    if text in {"yes", "y", "true", "1", "valid", "correct"}:
        return "yes"
    if text in {"partial", "partly", "maybe", "uncertain"}:
        return "partial"
    if text in {"no", "n", "false", "0", "invalid", "wrong"}:
        return "no"
    return ""


def score_value(value: Any) -> float | None:
    text = clean(value)
    if not text:
        return None
    try:
        return float(text)
    except ValueError:
        return None


def percent(numerator: int, denominator: int) -> str:
    if denominator <= 0:
        return "NA"
    return f"{100.0 * numerator / denominator:.1f}%"


def avg(values: Sequence[float]) -> str:
    if not values:
        return "NA"
    return f"{sum(values) / len(values):.2f}"


def group_by_mode(rows: Iterable[Dict[str, Any]]) -> Dict[str, List[Dict[str, Any]]]:
    grouped: Dict[str, List[Dict[str, Any]]] = defaultdict(list)
    for row in rows:
        grouped[clean(row.get("mode")) or "unknown"].append(row)
    return grouped


def split_keys(value: Any) -> List[str]:
    text = clean(value)
    if not text:
        return []
    if text.startswith("["):
        try:
            return [clean(x) for x in json.loads(text) if clean(x)]
        except Exception:
            pass
    out: List[str] = []
    for chunk in text.replace(",", ";").split(";"):
        item = clean(chunk)
        if item and item not in out:
            out.append(item)
    return out


def make_gold_reference_rows(sample_rows: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    seen: Dict[str, Dict[str, Any]] = {}
    for row in sample_rows:
        key = clean(row.get("sample_key"))
        if not key or key in seen:
            continue
        seen[key] = {
            "sample_key": key,
            "sample_id_example": clean(row.get("sample_id")),
            "image_ref": clean(row.get("image_ref")),
        }
        for field in GOLD_REFERENCE_FIELDS:
            seen[key][field] = ""
    return [seen[key] for key in sorted(seen)]


def merge_gold_reference_rows(generated_rows: List[Dict[str, Any]], previous_rows: List[Dict[str, str]]) -> List[Dict[str, Any]]:
    generated_by_key = {clean(row.get("sample_key")): row for row in generated_rows}
    merged: List[Dict[str, Any]] = []
    seen_keys: set[str] = set()
    for old in previous_rows:
        key = clean(old.get("sample_key"))
        if not key:
            continue
        base = generated_by_key.get(key, {})
        row: Dict[str, Any] = {
            "sample_key": key,
            "sample_id_example": clean(old.get("sample_id_example")) or clean(base.get("sample_id_example")),
            "image_ref": clean(old.get("image_ref")) or clean(base.get("image_ref")),
        }
        for field in GOLD_REFERENCE_FIELDS:
            row[field] = old.get(field, "")
        merged.append(row)
        seen_keys.add(key)
    for row in generated_rows:
        key = clean(row.get("sample_key"))
        if key not in seen_keys:
            merged.append(row)
    return merged


def make_tc_match_rows(tc_rows: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    rows: List[Dict[str, Any]] = []
    for row in tc_rows:
        if clean(row.get("tc_disposition")) not in {"retained", "generated", "direct_or_student_target"}:
            continue
        out = {
            "mode": clean(row.get("mode")),
            "sample_key": clean(row.get("sample_key")),
            "sample_id": clean(row.get("sample_id")),
            "pred_tc_id": clean(row.get("tc_id")),
            "pred_tc_text": clean(row.get("tc_text")),
            "pred_tc_disposition": clean(row.get("tc_disposition")),
            "linked_pls": clean(row.get("linked_pls")),
            "image_ref": clean(row.get("image_ref")),
        }
        for field in TC_MATCH_FIELDS:
            out[field] = ""
        rows.append(out)
    return rows


def make_tc_pl_link_match_rows(pl_rows: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    rows: List[Dict[str, Any]] = []
    for row in pl_rows:
        out = {
            "mode": clean(row.get("mode")),
            "sample_key": clean(row.get("sample_key")),
            "sample_id": clean(row.get("sample_id")),
            "pred_tc_id": clean(row.get("tc_id")),
            "pred_pl_key": clean(row.get("pl_key")),
            "relevance_label": clean(row.get("relevance_label")),
            "semantic_reason": clean(row.get("semantic_reason")),
            "image_ref": clean(row.get("image_ref")),
        }
        for field in TC_PL_LINK_MATCH_FIELDS:
            out[field] = ""
        rows.append(out)
    return rows


def gold_by_sample(gold_rows: List[Dict[str, Any]]) -> Dict[str, List[Dict[str, Any]]]:
    grouped: Dict[str, List[Dict[str, Any]]] = defaultdict(list)
    for row in gold_rows:
        key = clean(row.get("sample_key"))
        if key and clean(row.get("gold_tc_id")):
            grouped[key].append(row)
    return grouped


def gold_pl_by_sample(gold_rows: List[Dict[str, Any]]) -> Dict[str, List[str]]:
    grouped: Dict[str, List[str]] = defaultdict(list)
    for row in gold_rows:
        key = clean(row.get("sample_key"))
        if not key:
            continue
        for pl in split_keys(row.get("gold_pl_keys")):
            if pl not in grouped[key]:
                grouped[key].append(pl)
    return grouped


def status_value(value: Any) -> str:
    text = clean(value).lower()
    if text in {"tp", "true_positive", "match", "matched"}:
        return "tp"
    if text in {"fp", "false_positive", "wrong", "unmatched"}:
        return "fp"
    if text in {"fn", "false_negative", "missed"}:
        return "fn"
    if text in {"partial", "partly_matched"}:
        return "partial"
    return ""


def prf(tp: float, fp: float, fn: float) -> tuple[str, str, str]:
    precision = tp / (tp + fp) if tp + fp else None
    recall = tp / (tp + fn) if tp + fn else None
    f1 = (2 * precision * recall / (precision + recall)) if precision is not None and recall is not None and precision + recall else None
    fmt = lambda x: "NA" if x is None else f"{100.0 * x:.1f}%"
    return fmt(precision), fmt(recall), fmt(f1)


def detection_metric_table(
    sample_rows: List[Dict[str, Any]],
    gold_rows: List[Dict[str, Any]],
    tc_match_rows: List[Dict[str, Any]],
    link_match_rows: List[Dict[str, Any]],
) -> str:
    sample_by_mode = group_by_mode(sample_rows)
    gold_tc = gold_by_sample(gold_rows)
    gold_pl = gold_pl_by_sample(gold_rows)
    match_by_mode = group_by_mode(tc_match_rows)
    link_by_mode = group_by_mode(link_match_rows)
    modes = [
        mode for mode in sorted(sample_by_mode)
        if not mode.startswith("student_")
    ]
    lines = [
        "# Phase-1 Detection Metrics Table",
        "",
        "| Mode | Samples | Gold TC Samples | TC Precision | TC Recall | TC F1 | TC Partial | PL Micro-P | PL Micro-R | PL Micro-F1 | Link Precision | Link Recall | Link F1 |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for mode in modes:
        samples = sample_by_mode.get(mode, [])
        sample_keys = {clean(row.get("sample_key")) for row in samples}
        mode_gold_ids = {
            f"{key}:{clean(gold.get('gold_tc_id'))}"
            for key in sample_keys
            for gold in gold_tc.get(key, [])
            if clean(gold.get("gold_tc_id"))
        }

        tp_tc = 0.0
        fp_tc = 0.0
        partial_tc = 0
        matched_gold: set[str] = set()
        for row in match_by_mode.get(mode, []):
            status = status_value(row.get("tc_match_status"))
            matched_ids = split_keys(row.get("matched_gold_tc_ids"))
            if status == "tp":
                tp_tc += 1
                for gid in matched_ids:
                    matched_gold.add(f"{clean(row.get('sample_key'))}:{gid}")
            elif status == "fp":
                fp_tc += 1
            elif status == "partial":
                partial_tc += 1
        fn_tc = max(0, len(mode_gold_ids - matched_gold))
        tc_p, tc_r, tc_f1 = prf(tp_tc, fp_tc, float(fn_tc))

        pl_tp = pl_fp = pl_fn = 0.0
        pl_eval_samples = 0
        for row in samples:
            key = clean(row.get("sample_key"))
            gold_set = set(gold_pl.get(key, []))
            if not gold_set:
                continue
            pred_set = set(split_keys(row.get("student_pl_keys")))
            pl_eval_samples += 1
            pl_tp += len(gold_set & pred_set)
            pl_fp += len(pred_set - gold_set)
            pl_fn += len(gold_set - pred_set)
        pl_p, pl_r, pl_f1 = prf(pl_tp, pl_fp, pl_fn)
        if not pl_eval_samples:
            pl_p = pl_r = pl_f1 = "NA"

        tp_link = fp_link = partial_link = 0.0
        mode_gold_links = {
            f"{key}:{clean(gold.get('gold_tc_id'))}:{pl}"
            for key in sample_keys
            for gold in gold_tc.get(key, [])
            for pl in split_keys(gold.get("gold_pl_keys"))
            if clean(gold.get("gold_tc_id")) and pl
        }
        matched_links: set[str] = set()
        for row in link_by_mode.get(mode, []):
            status = status_value(row.get("link_match_status"))
            if status == "tp":
                tp_link += 1
                gold_id = clean(row.get("matched_gold_tc_id"))
                pl_key = clean(row.get("pred_pl_key"))
                if gold_id and pl_key:
                    matched_links.add(f"{clean(row.get('sample_key'))}:{gold_id}:{pl_key}")
            elif status == "fp":
                fp_link += 1
            elif status == "partial":
                partial_link += 1
        link_fn = max(0.0, float(len(mode_gold_links - matched_links)))
        link_p, link_r, link_f1 = prf(tp_link, fp_link, link_fn)
        if not mode_gold_links:
            link_p = link_r = link_f1 = "NA"
        elif not any(status_value(row.get("link_match_status")) for row in link_by_mode.get(mode, [])):
            link_p = link_r = link_f1 = "NA"

        lines.append(
            f"| {mode} | {len(samples)} | {len([k for k in sample_keys if gold_tc.get(k)])} | "
            f"{tc_p} | {tc_r} | {tc_f1} | {partial_tc} | "
            f"{pl_p} | {pl_r} | {pl_f1} | {link_p} | {link_r} | {link_f1} |"
        )
    lines.extend([
        "",
        "Notes:",
        "",
        "- TC matching is not computed from text similarity. Fill `tc_match_status`",
        "  and `matched_gold_tc_ids` in `teacher_tc_match_sheet.csv`.",
        "- PL metrics are set-based over fixed PL keys once `gold_pl_keys` are filled.",
        "- Link metrics require filled `link_match_status` in",
        "  `teacher_tc_pl_link_match_sheet.csv`.",
        "",
    ])
    return "\n".join(lines)


def merge_review_fields(
    rows: List[Dict[str, Any]],
    previous_rows: List[Dict[str, str]],
    key_fields: Sequence[str],
    review_fields: Sequence[str],
) -> None:
    previous: Dict[tuple[str, ...], Dict[str, str]] = {}
    for row in previous_rows:
        key = tuple(clean(row.get(field)) for field in key_fields)
        if any(key) and any(clean(row.get(field)) for field in review_fields):
            previous[key] = row
    for row in rows:
        key = tuple(clean(row.get(field)) for field in key_fields)
        old = previous.get(key)
        if not old:
            continue
        for field in review_fields:
            if clean(old.get(field)):
                row[field] = old.get(field, "")


def audit_metric(rows: List[Dict[str, Any]], field: str, positive: str = "yes") -> tuple[str, str]:
    judged = [boolish_yes(row.get(field)) for row in rows if boolish_yes(row.get(field))]
    if not judged:
        return "NA", "0"
    return percent(sum(1 for value in judged if value == positive), len(judged)), str(len(judged))


def tc_quality_table(sample_rows: List[Dict[str, Any]], tc_rows: List[Dict[str, Any]], pl_rows: List[Dict[str, Any]]) -> str:
    sample_by_mode = group_by_mode(sample_rows)
    tc_by_mode = group_by_mode([row for row in tc_rows if clean(row.get("tc_disposition")) in {"retained", "generated", "direct_or_student_target"}])
    pl_by_mode = group_by_mode(pl_rows)
    modes = [
        mode for mode in sorted(set(sample_by_mode) | set(tc_by_mode) | set(pl_by_mode))
        if not mode.startswith("student_")
    ]
    lines = [
        "# Phase-1 Teacher Quality Pilot Table",
        "",
        "| Mode | Samples | Activate | Avg Retained TC | Artifact Score | Salient Recall | Citation Struct Valid | TC Valid | Grounding | Presence Error | Duplicate | PL Precision | Over-broad PL | Student Valid | Hard Truncation |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for mode in modes:
        samples = sample_by_mode.get(mode, [])
        tcs = tc_by_mode.get(mode, [])
        retained = [row for row in tcs if clean(row.get("tc_disposition")) == "retained"]
        denom_cited = [row for row in retained if int(row.get("citation_count") or 0) > 0]
        citation_valid = percent(sum(1 for row in denom_cited if row.get("all_cited_w1_exist") is True), len(denom_cited))
        activate = sum(1 for row in samples if clean(row.get("decision")) == "activate")
        avg_retained = avg([float(row.get("num_retained_tcs") or 0) for row in samples])
        artifact_scores = [
            score for score in (score_value(row.get("review_teacher_artifact_score")) for row in samples)
            if score is not None
        ]
        artifact_score = avg(artifact_scores)
        salient_recall, _ = audit_metric(samples, "review_salient_recall")
        tc_valid, _ = audit_metric(tcs, "review_tc_valid")
        grounding, _ = audit_metric(tcs, "review_image_grounded")
        presence_error, _ = audit_metric(tcs, "review_presence_only")
        duplicate_den = [row for row in tcs if clean(row.get("review_duplicate_of"))]
        duplicate = percent(len(duplicate_den), len([row for row in tcs if clean(row.get("review_tc_valid"))]))
        pl_precision, _ = audit_metric(pl_by_mode.get(mode, []), "review_pl_correct")
        over_broad, _ = audit_metric(pl_by_mode.get(mode, []), "review_over_broad_pl")
        student_valid = percent(sum(1 for row in samples if str(row.get("student_valid")).lower() == "true"), len(samples))
        trunc = sum(1 for row in samples if str(row.get("hard_truncation_detected")).lower() == "true")
        lines.append(
            f"| {mode} | {len(samples)} | {activate} | {avg_retained} | {artifact_score} | "
            f"{salient_recall} | {citation_valid} | {tc_valid} | {grounding} | "
            f"{presence_error} | {duplicate} | {pl_precision} | "
            f"{over_broad} | {student_valid} | {trunc} |"
        )
    lines.extend([
        "",
        "Notes:",
        "",
        "- `Citation Struct Valid` is automatic: cited W1 ids exist in the evidence ledger.",
        "- `Artifact Score` and `Salient Recall` require filled sample-level review fields.",
        "- `TC Valid`, `Grounding`, `Presence Error`, `Duplicate`, `PL Precision`, and",
        "  `Over-broad PL` require filled TC-level or PL-link review fields.",
        "  They remain `NA` before human or LLM-assisted audit labels are added.",
        "- Student-only ablations are intentionally excluded from this teacher table.",
        "- Python does not infer semantic correctness from scene words.",
        "",
    ])
    return "\n".join(lines)


def target_quality_table(sample_rows: List[Dict[str, Any]]) -> str:
    grouped = group_by_mode(sample_rows)
    lines = [
        "# Phase-1 Student Target Structural Table",
        "",
        "| Mode | Samples | Activate | Abstain | Student Valid | Avg Student TC | Avg Student PL | Dropped PL | Avg Compression | Hard Truncation |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for mode, rows in sorted(grouped.items()):
        activate = sum(1 for row in rows if clean(row.get("decision")) == "activate")
        abstain = sum(1 for row in rows if clean(row.get("decision")) == "abstain")
        valid = sum(1 for row in rows if str(row.get("student_valid")).lower() == "true")
        avg_tc = avg([float(row.get("student_tc_count") or 0) for row in rows])
        avg_pl = avg([float(row.get("student_pl_count") or 0) for row in rows])
        dropped = sum(int(float(row.get("dropped_active_pl") or 0)) for row in rows)
        ratios = [float(row.get("compression_ratio")) for row in rows if clean(row.get("compression_ratio"))]
        trunc = sum(1 for row in rows if str(row.get("hard_truncation_detected")).lower() == "true")
        lines.append(
            f"| {mode} | {len(rows)} | {activate} | {abstain} | {valid}/{len(rows)} | "
            f"{avg_tc} | {avg_pl} | {dropped} | {avg(ratios)} | {trunc} |"
        )
    lines.append("")
    return "\n".join(lines)


def write_markdown_summary(
    output_dir: Path,
    sample_rows: List[Dict[str, Any]],
    tc_rows: List[Dict[str, Any]],
    pl_rows: List[Dict[str, Any]],
    gold_rows: List[Dict[str, Any]],
    tc_match_rows: List[Dict[str, Any]],
    link_match_rows: List[Dict[str, Any]],
) -> None:
    output_dir.mkdir(parents=True, exist_ok=True)
    summary_lines = [
        "# Phase-1 Teacher Quality Audit Summary",
        "",
        "This report is generated from existing V13 pipeline artifacts. It separates",
        "automatic trace checks from semantic review fields. Semantic quality metrics",
        "become available after the gold reference, TC match, and PL link audit",
        "sheets are filled.",
        "",
        "## Structural Snapshot",
        "",
    ]
    summary_lines.append(target_quality_table(sample_rows))
    summary_lines.extend([
        "## Teacher Quality Table",
        "",
        tc_quality_table(sample_rows, tc_rows, pl_rows),
        "## Detection Metrics Table",
        "",
        detection_metric_table(sample_rows, gold_rows, tc_match_rows, link_match_rows),
        "## Output Files",
        "",
        "- `teacher_sample_summary.csv`: one row per sample/run.",
        "- `teacher_gold_reference_sheet.csv`: gold TC/PL rows to fill.",
        "- `teacher_tc_audit_sheet.csv`: one row per TC with review fields.",
        "- `teacher_tc_match_sheet.csv`: one row per predicted TC with TP/FP/FN matching fields.",
        "- `teacher_pl_link_audit_sheet.csv`: one row per TC-PL link with review fields.",
        "- `teacher_tc_pl_link_match_sheet.csv`: one row per predicted TC-PL link with matching fields.",
        "- `phase1_teacher_quality_table.md`: paper-style teacher quality table.",
        "- `phase1_detection_metric_table.md`: precision/recall/F1 table.",
        "- `phase1_student_target_table.md`: student target structural table.",
        "",
        "## Recommended Review Workflow",
        "",
        "1. Fill `teacher_gold_reference_sheet.csv` with gold salient TCs and PLs.",
        "2. Fill `teacher_tc_match_sheet.csv` with `TP`, `FP`, or `partial` matches.",
        "3. Fill `teacher_tc_audit_sheet.csv` and `teacher_pl_link_audit_sheet.csv`",
        "   with quality review fields.",
        "4. Fill `teacher_tc_pl_link_match_sheet.csv` for link precision/recall.",
        "5. Rerun this tool; it preserves filled fields and regenerates metrics.",
        "6. Use the resulting metrics as the Phase-1 decision gate before scaling.",
        "",
    ])
    (output_dir / "phase1_teacher_quality_audit_summary.md").write_text(
        "\n".join(summary_lines), encoding="utf-8"
    )
    (output_dir / "phase1_teacher_quality_table.md").write_text(
        tc_quality_table(sample_rows, tc_rows, pl_rows), encoding="utf-8"
    )
    (output_dir / "phase1_detection_metric_table.md").write_text(
        detection_metric_table(sample_rows, gold_rows, tc_match_rows, link_match_rows), encoding="utf-8"
    )
    (output_dir / "phase1_student_target_table.md").write_text(
        target_quality_table(sample_rows), encoding="utf-8"
    )


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", nargs="+", required=True, help="One or more roots containing V13 run outputs.")
    parser.add_argument("--output-dir", required=True, help="Directory for audit CSV and Markdown outputs.")
    parser.add_argument("--gold-input", default="", help="Optional filled gold reference CSV to merge.")
    parser.add_argument("--tc-audit-input", default="", help="Optional filled TC audit CSV to merge.")
    parser.add_argument("--pl-audit-input", default="", help="Optional filled PL audit CSV to merge.")
    parser.add_argument("--tc-match-input", default="", help="Optional filled TC match CSV to merge.")
    parser.add_argument("--link-match-input", default="", help="Optional filled TC-PL link match CSV to merge.")
    args = parser.parse_args()

    roots = [Path(x) for x in args.root]
    output_dir = Path(args.output_dir)
    run_dirs: List[Path] = []
    for root in roots:
        run_dirs.extend(iter_run_dirs(root))
    run_dirs = latest_run_dirs(run_dirs)
    sample_rows, tc_rows, pl_rows = collect_rows(run_dirs)
    if not sample_rows:
        raise SystemExit(f"No v13_evidence_pipeline_result.json files found under {roots}")

    gold_rows = make_gold_reference_rows(sample_rows)
    tc_match_rows = make_tc_match_rows(tc_rows)
    link_match_rows = make_tc_pl_link_match_rows(pl_rows)

    gold_input = Path(args.gold_input) if clean(args.gold_input) else output_dir / "teacher_gold_reference_sheet.csv"
    tc_audit_input = Path(args.tc_audit_input) if clean(args.tc_audit_input) else output_dir / "teacher_tc_audit_sheet.csv"
    pl_audit_input = Path(args.pl_audit_input) if clean(args.pl_audit_input) else output_dir / "teacher_pl_link_audit_sheet.csv"
    tc_match_input = Path(args.tc_match_input) if clean(args.tc_match_input) else output_dir / "teacher_tc_match_sheet.csv"
    link_match_input = Path(args.link_match_input) if clean(args.link_match_input) else output_dir / "teacher_tc_pl_link_match_sheet.csv"
    gold_rows = merge_gold_reference_rows(gold_rows, load_csv_rows(gold_input))
    merge_review_fields(
        sample_rows,
        load_csv_rows(output_dir / "teacher_sample_summary.csv"),
        ["mode", "sample_id"],
        SAMPLE_AUDIT_FIELDS,
    )
    merge_review_fields(
        tc_rows,
        load_csv_rows(tc_audit_input),
        ["mode", "sample_id", "tc_id"],
        TC_AUDIT_FIELDS,
    )
    merge_review_fields(
        pl_rows,
        load_csv_rows(pl_audit_input),
        ["mode", "sample_id", "tc_id", "pl_key"],
        PL_AUDIT_FIELDS,
    )
    merge_review_fields(
        tc_match_rows,
        load_csv_rows(tc_match_input),
        ["mode", "sample_key", "pred_tc_id"],
        TC_MATCH_FIELDS,
    )
    merge_review_fields(
        link_match_rows,
        load_csv_rows(link_match_input),
        ["mode", "sample_key", "pred_tc_id", "pred_pl_key"],
        TC_PL_LINK_MATCH_FIELDS,
    )

    sample_fields = [
        "mode",
        "sample_key",
        "sample_id",
        "decision",
        "image_ref",
        "num_w1_evidence",
        "num_tc_eligible_evidence",
        "num_generated_tcs",
        "num_retained_tcs",
        "num_audit_only_tcs",
        "num_rejected_tcs",
        "num_tc_pl_links",
        "num_pl_hypotheses",
        "student_valid",
        "student_tc_count",
        "student_pl_count",
        "student_pl_keys",
        "dropped_active_pl",
        "compression_ratio",
        "hard_truncation_detected",
        *SAMPLE_AUDIT_FIELDS,
        "run_dir",
    ]
    gold_fields = [
        "sample_key",
        "sample_id_example",
        "image_ref",
        *GOLD_REFERENCE_FIELDS,
    ]
    tc_fields = [
        "mode",
        "sample_key",
        "sample_id",
        "tc_id",
        "tc_disposition",
        "tc_text",
        "affected_functions",
        "affected_question",
        "visible_objects",
        "condition_type",
        "mechanisms",
        "scope",
        "confidence",
        "severity",
        "group_id",
        "cited_w1",
        "citation_count",
        "missing_cited_w1",
        "all_cited_w1_exist",
        "support_label",
        "support_score_label",
        "verification_pass",
        "verification_reason",
        "linked_pls",
        "linked_pl_relevance",
        *TC_AUDIT_FIELDS,
        "image_ref",
        "run_dir",
    ]
    pl_fields = [
        "mode",
        "sample_key",
        "sample_id",
        "tc_id",
        "pl_key",
        "canonical_pl_key",
        "relevance_label",
        "role",
        "semantic_reason",
        "evidence_basis",
        "precision_check",
        "directly_supported_by_tc_text",
        "directly_supported_by_image",
        "uses_primary_affected_function",
        "not_only_secondary_or_downstream",
        *PL_AUDIT_FIELDS,
        "image_ref",
        "run_dir",
    ]
    tc_match_fields = [
        "mode",
        "sample_key",
        "sample_id",
        "pred_tc_id",
        "pred_tc_text",
        "pred_tc_disposition",
        "linked_pls",
        *TC_MATCH_FIELDS,
        "image_ref",
    ]
    link_match_fields = [
        "mode",
        "sample_key",
        "sample_id",
        "pred_tc_id",
        "pred_pl_key",
        "relevance_label",
        "semantic_reason",
        *TC_PL_LINK_MATCH_FIELDS,
        "image_ref",
    ]

    write_csv(output_dir / "teacher_sample_summary.csv", sample_rows, sample_fields)
    write_csv(output_dir / "teacher_gold_reference_sheet.csv", gold_rows, gold_fields)
    write_csv(output_dir / "teacher_tc_audit_sheet.csv", tc_rows, tc_fields)
    write_csv(output_dir / "teacher_tc_match_sheet.csv", tc_match_rows, tc_match_fields)
    write_csv(output_dir / "teacher_pl_link_audit_sheet.csv", pl_rows, pl_fields)
    write_csv(output_dir / "teacher_tc_pl_link_match_sheet.csv", link_match_rows, link_match_fields)
    write_markdown_summary(output_dir, sample_rows, tc_rows, pl_rows, gold_rows, tc_match_rows, link_match_rows)

    print(json.dumps({
        "samples": len(sample_rows),
        "gold_rows": len(gold_rows),
        "tc_rows": len(tc_rows),
        "tc_match_rows": len(tc_match_rows),
        "pl_link_rows": len(pl_rows),
        "link_match_rows": len(link_match_rows),
        "output_dir": str(output_dir),
    }, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
