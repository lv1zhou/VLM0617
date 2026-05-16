#!/usr/bin/env python3
"""Evaluate minimal TRACE-SOTIF-Lite student inference outputs."""

from __future__ import annotations

import argparse
import json
from collections import Counter
from pathlib import Path
from typing import Any, Dict, List, Tuple


REQUIRED_KEYS = {"schema_version", "status", "peu", "tc", "pl", "abstain_code"}
ALLOWED_STATUS = {"active", "abstain", "boundary"}
ALLOWED_PL = {
    "PL_object_detection_limitation",
    "PL_object_classification_limitation",
    "PL_road_structure_limitation",
    "PL_vru_observability_limitation",
    "PL_visual_quality_limitation",
    "PL_traffic_control_limitation",
}
ALLOWED_TC_QUESTIONS = {
    "road_structure_boundary",
    "free_space_occupancy",
    "observability",
    "existence_identity",
    "classification",
    "visual_quality",
    "traffic_control_recognition",
}
FORBIDDEN_TERMS = {
    "continue driving",
    "continue",
    "slow down",
    "stop",
    "parking",
    "keep",
    "brake",
    "accelerate",
    "steer",
    "action",
    "allow for extra distance",
    "recommendation",
    "decision",
    "confidence",
    "score",
    "reason",
    "camera",
    "categories",
    "risk score",
    "risk",
    "collision prediction",
    "safety",
    "\"w1\"",
    "\"obs\"",
    "\"text\"",
}


def as_dict(value: Any) -> Dict[str, Any]:
    return value if isinstance(value, dict) else {}


def as_list(value: Any) -> List[Any]:
    return value if isinstance(value, list) else []


def parse_response(row: Dict[str, Any]) -> Tuple[Dict[str, Any], str]:
    text = row.get("response")
    if not isinstance(text, str):
        messages = row.get("messages") or []
        if messages and isinstance(messages[-1], dict):
            text = messages[-1].get("content")
    if not isinstance(text, str):
        return {}, ""
    try:
        return as_dict(json.loads(text)), text
    except Exception:
        return {}, text


def evaluate(path: Path) -> Dict[str, Any]:
    issue_dist: Counter[str] = Counter()
    status_dist: Counter[str] = Counter()
    invalid_pl_dist: Counter[str] = Counter()
    target_lengths: List[int] = []
    details: List[Dict[str, Any]] = []
    total = 0

    with path.open("r", encoding="utf-8") as f:
        for line_no, line in enumerate(f, start=1):
            if not line.strip():
                continue
            total += 1
            row = json.loads(line)
            obj, text = parse_response(row)
            issues: List[str] = []
            target_lengths.append(len(text))
            if not obj:
                issues.append("response_not_parseable_json")
            else:
                missing = REQUIRED_KEYS - set(obj.keys())
                if missing:
                    issues.append("missing_required_keys")
                extra = set(obj.keys()) - REQUIRED_KEYS
                if extra:
                    issues.append("extra_keys")
                if obj.get("schema_version") != "student_sotif_trace_v15":
                    issues.append("invalid_schema_version")
                status = str(obj.get("status") or "")
                status_dist[status or "missing"] += 1
                if status not in ALLOWED_STATUS:
                    issues.append("invalid_status")
                peu = as_list(obj.get("peu"))
                if len(peu) > 6:
                    issues.append("peu_budget_exceeded")
                peu_ids = {str(as_dict(item).get("id") or "") for item in peu if str(as_dict(item).get("id") or "")}
                for item in peu:
                    item_dict = as_dict(item)
                    if set(item_dict.keys()) - {"id", "loc", "obj", "cue"}:
                        issues.append("invalid_peu_keys")
                    for key in ("id", "loc", "obj"):
                        if not isinstance(item_dict.get(key), str):
                            issues.append(f"peu_{key}_not_string")
                    if not isinstance(item_dict.get("cue"), list):
                        issues.append("peu_cue_not_list")
                    if len(as_list(item_dict.get("cue"))) > 2:
                        issues.append("peu_cue_budget_exceeded")
                tc = as_list(obj.get("tc"))
                if len(tc) > 8:
                    issues.append("tc_budget_exceeded")
                tc_ids = {str(as_dict(item).get("id") or "") for item in tc if str(as_dict(item).get("id") or "")}
                for item in tc:
                    item_dict = as_dict(item)
                    if set(item_dict.keys()) - {"id", "q", "peu"}:
                        issues.append("invalid_tc_keys")
                    for key in ("id", "q"):
                        if not isinstance(item_dict.get(key), str):
                            issues.append(f"tc_{key}_not_string")
                    if str(item_dict.get("q") or "") not in ALLOWED_TC_QUESTIONS:
                        issues.append("invalid_tc_question")
                    if not isinstance(item_dict.get("peu"), list):
                        issues.append("tc_peu_not_list")
                    cited_peu = [str(x) for x in as_list(item_dict.get("peu")) if str(x)]
                    if not cited_peu:
                        issues.append("tc_missing_peu_link")
                    for pid in cited_peu:
                        if pid not in peu_ids:
                            issues.append("tc_unknown_peu_link")
                pl = as_list(obj.get("pl"))
                if len(pl) > 6:
                    issues.append("pl_budget_exceeded")
                for item in pl:
                    item_dict = as_dict(item)
                    if set(item_dict.keys()) - {"key", "tc"}:
                        issues.append("invalid_pl_keys")
                    key = str(item_dict.get("key") or "")
                    if not isinstance(item_dict.get("key"), str):
                        issues.append("pl_key_not_string")
                    if key not in ALLOWED_PL:
                        issues.append("invalid_pl_key")
                        invalid_pl_dist[key] += 1
                    if not isinstance(item_dict.get("tc"), list):
                        issues.append("pl_tc_not_list")
                    linked_tc = [str(x) for x in as_list(item_dict.get("tc")) if str(x)]
                    if not linked_tc:
                        issues.append("pl_missing_tc_link")
                    for tid in linked_tc:
                        if tid not in tc_ids:
                            issues.append("pl_unknown_tc_link")
                if status == "active":
                    if not tc:
                        issues.append("active_missing_tc")
                    if not pl:
                        issues.append("active_missing_pl")
                if status == "abstain" and pl:
                    issues.append("abstain_has_pl")
                if status == "boundary" and pl:
                    issues.append("boundary_has_pl")
                if len(text) > 1400:
                    issues.append("output_too_long")
            lowered = text.lower()
            if any(term in lowered for term in FORBIDDEN_TERMS):
                issues.append("forbidden_control_or_risk_text")
            for issue in sorted(set(issues)):
                issue_dist[issue] += 1
            details.append({"line": line_no, "issues": sorted(set(issues)), "preview": text[:300]})

    valid = sum(1 for x in details if not x["issues"])
    return {
        "schema_version": "student_minimal_infer_eval_v15",
        "path": str(path),
        "num_records": total,
        "valid_records": valid,
        "valid_rate": round(valid / total, 4) if total else 0.0,
        "issue_distribution": dict(issue_dist),
        "status_distribution": dict(status_dist),
        "invalid_pl_distribution": dict(invalid_pl_dist),
        "output_length_chars": {
            "min": min(target_lengths) if target_lengths else 0,
            "max": max(target_lengths) if target_lengths else 0,
            "avg": round(sum(target_lengths) / len(target_lengths), 2) if target_lengths else 0,
        },
        "details": details,
    }


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("path")
    parser.add_argument("--out-json", default="")
    args = parser.parse_args()
    report = evaluate(Path(args.path))
    summary = {k: v for k, v in report.items() if k != "details"}
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    if args.out_json:
        Path(args.out_json).write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
