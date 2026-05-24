#!/usr/bin/env python3
"""Evaluate TRACE-SOTIF-Fast-1S student outputs."""

from __future__ import annotations

import argparse
import json
from collections import Counter
from pathlib import Path
from typing import Any, Dict, List, Tuple


REQUIRED_KEYS = {"v", "peu", "tc", "pl", "ab"}
ALLOWED_PL_CODES = {0, 1, 2, 3, 4, 5, 6}
ALLOWED_AB_CODES = {0, 1, 2, 3}
FORBIDDEN_TERMS = {
    "continue driving",
    "slow down",
    "stop",
    "brake",
    "accelerate",
    "steer",
    "recommendation",
    "confidence",
    "score",
    "risk",
    "collision",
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
    pl_dist: Counter[str] = Counter()
    active_chain_dist: Counter[str] = Counter()
    lengths: List[int] = []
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
            lengths.append(len(text))
            if not obj:
                issues.append("response_not_parseable_json")
            else:
                if set(obj.keys()) != REQUIRED_KEYS:
                    issues.append("invalid_required_keys")
                if obj.get("v") != "f1d":
                    issues.append("invalid_version")
                try:
                    pl = int(obj.get("pl"))
                    ab = int(obj.get("ab"))
                except Exception:
                    pl, ab = -1, -1
                    issues.append("code_not_integer")
                status_dist["active" if pl > 0 else "inactive"] += 1
                pl_dist[str(pl)] += 1
                if pl not in ALLOWED_PL_CODES:
                    issues.append("invalid_pl")
                if ab not in ALLOWED_AB_CODES:
                    issues.append("invalid_ab")
                peu = str(obj.get("peu") or "")
                tc = str(obj.get("tc") or "")
                if pl > 0:
                    active_chain_dist["active"] += 1
                    if not peu or peu.count("|") != 2:
                        issues.append("active_missing_peu")
                    if not tc:
                        issues.append("active_missing_tc")
                    elif len(tc.split()) < 3:
                        issues.append("tc_text_too_short")
                    if pl == 0:
                        issues.append("active_requires_pl")
                    if ab != 0:
                        issues.append("active_abstain_not_none")
                else:
                    active_chain_dist["inactive_or_boundary"] += 1
                    if ab == 0:
                        issues.append("inactive_missing_abstain")
                    if pl != 0:
                        issues.append("inactive_has_pl")
                if len(text) > 360:
                    issues.append("output_too_long_for_fast_1s")
            lowered = text.lower()
            if any(term in lowered for term in FORBIDDEN_TERMS):
                issues.append("forbidden_control_or_risk_text")
            for issue in sorted(set(issues)):
                issue_dist[issue] += 1
            details.append({"line": line_no, "issues": sorted(set(issues)), "preview": text[:300]})

    valid = sum(1 for x in details if not x["issues"])
    return {
        "schema_version": "student_fast_1s_eval_v1",
        "path": str(path),
        "num_records": total,
        "valid_records": valid,
        "valid_rate": round(valid / total, 4) if total else 0.0,
        "issue_distribution": dict(issue_dist),
        "status_distribution": dict(status_dist),
        "pl_distribution": dict(pl_dist),
        "chain_count_distribution": dict(active_chain_dist),
        "output_length_chars": {
            "min": min(lengths) if lengths else 0,
            "max": max(lengths) if lengths else 0,
            "avg": round(sum(lengths) / len(lengths), 2) if lengths else 0,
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
