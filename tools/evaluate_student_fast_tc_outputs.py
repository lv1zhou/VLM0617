#!/usr/bin/env python3
"""Evaluate TRACE-SOTIF-Fast-TC important-set student outputs."""

from __future__ import annotations

import argparse
import json
from collections import Counter
from pathlib import Path
from typing import Any, Dict, List, Tuple


REQUIRED_KEYS = {"v", "tc", "ab"}
ALLOWED_PL_CODES = {1, 2, 3, 4, 5, 6}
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
    ab_dist: Counter[str] = Counter()
    pl_dist: Counter[str] = Counter()
    chain_count_dist: Counter[int] = Counter()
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
                if obj.get("v") != "ftc2":
                    issues.append("invalid_version")
                chains = as_list(obj.get("tc"))
                chain_count_dist[len(chains)] += 1
                try:
                    ab = int(obj.get("ab"))
                except Exception:
                    ab = -1
                    issues.append("ab_not_integer")
                ab_dist[str(ab)] += 1
                if ab not in ALLOWED_AB_CODES:
                    issues.append("invalid_ab")
                if len(chains) > 6:
                    issues.append("tc_budget_exceeded")
                for item in chains:
                    if not isinstance(item, dict) or set(item.keys()) != {"peu", "text", "pl"}:
                        issues.append("invalid_tc_item")
                        continue
                    peu, tc_text, pl_code = item.get("peu"), item.get("text"), item.get("pl")
                    if not isinstance(peu, str) or peu.count("|") != 2:
                        issues.append("invalid_peu")
                    if not isinstance(tc_text, str) or len(tc_text.split()) < 3:
                        issues.append("invalid_tc_text")
                    if "..." in tc_text or "…" in tc_text:
                        issues.append("tc_text_has_ellipsis")
                    try:
                        code = int(pl_code)
                    except Exception:
                        code = -1
                        issues.append("pl_not_integer")
                    pl_dist[str(code)] += 1
                    if code not in ALLOWED_PL_CODES:
                        issues.append("invalid_pl")
                if chains and ab != 0:
                    issues.append("active_ab_not_zero")
                if not chains and ab == 0:
                    issues.append("empty_tc_ab_zero")
                if len(text) > 900:
                    issues.append("output_too_long_for_fast_tc")
            lowered = text.lower()
            if any(term in lowered for term in FORBIDDEN_TERMS):
                issues.append("forbidden_control_or_risk_text")
            for issue in sorted(set(issues)):
                issue_dist[issue] += 1
            details.append({"line": line_no, "issues": sorted(set(issues)), "preview": text[:400]})

    valid = sum(1 for x in details if not x["issues"])
    return {
        "schema_version": "student_fast_tc_eval_v1",
        "path": str(path),
        "num_records": total,
        "valid_records": valid,
        "valid_rate": round(valid / total, 4) if total else 0.0,
        "issue_distribution": dict(issue_dist),
        "ab_distribution": dict(ab_dist),
        "pl_distribution": dict(pl_dist),
        "chain_count_distribution": dict(sorted(chain_count_dist.items())),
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
