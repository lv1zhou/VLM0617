#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Audit existing V13 teacher TC outputs for image-specific TC quality.

This tool does not synthesize replacement TCs. It inspects generated teacher
artifacts and reports whether active TCs are VLM-like, cited, and non-template.
"""

from __future__ import annotations

import argparse
import json
import re
from collections import Counter
from pathlib import Path
from typing import Any, Dict, Iterable, List


def as_dict(x: Any) -> Dict[str, Any]:
    return x if isinstance(x, dict) else {}


def as_list(x: Any) -> List[Any]:
    return x if isinstance(x, list) else []


def clean(x: Any) -> str:
    return str(x).strip() if x is not None else ""


def template_like(text: str) -> bool:
    t = clean(text).lower()
    return (
        not t
        or "degradation_evidence" in t
        or re.match(r"^[a-z_, ]+ affects [a-z_]+ for ", t) is not None
        or re.match(r"^[a-z_, ]+ across .* may affect [a-z_]+ for .* through interactions among ", t) is not None
        or " through interactions among " in t
    )


def load_json(path: Path) -> Dict[str, Any]:
    try:
        return as_dict(json.loads(path.read_text(encoding="utf-8")))
    except Exception:
        return {}


def load_first_jsonl(path: Path) -> Dict[str, Any]:
    try:
        for line in path.read_text(encoding="utf-8").splitlines():
            if line.strip():
                return as_dict(json.loads(line))
    except Exception:
        pass
    return {}


def find_case_dirs(root: Path) -> List[Path]:
    dirs = {p.parent for p in root.glob("**/v13_evidence_ledger.json")}
    dirs.update(p.parent for p in root.glob("**/student_train_structured_v13.jsonl"))
    return sorted(dirs)


def active_tcs_for_case(case_dir: Path) -> List[Dict[str, Any]]:
    result = load_json(case_dir / "v13_evidence_pipeline_result.json")
    student = as_dict(result.get("student_structured"))
    if not student:
        student = load_first_jsonl(case_dir / "student_train_structured_v13.jsonl")
    return [as_dict(x) for x in as_list(student.get("active_tcs"))]


def evidence_for_case(case_dir: Path) -> Dict[str, Dict[str, Any]]:
    ledger = load_json(case_dir / "v13_evidence_ledger.json")
    return {
        clean(x.get("evidence_id")): as_dict(x)
        for x in as_list(ledger.get("w1_evidence_items"))
        if clean(as_dict(x).get("evidence_id"))
    }


def claim_overlap(desc: str, cited: Iterable[str], evidence: Dict[str, Dict[str, Any]]) -> int:
    stop = {"with", "from", "that", "this", "less", "clear", "limits", "makes", "object", "visual", "region", "assessment"}
    desc_words = {w for w in re.findall(r"[a-zA-Z]{4,}", desc.lower()) if w not in stop}
    claims = " ".join(
        clean(evidence.get(eid, {}).get("raw_visual_claim") or evidence.get(eid, {}).get("open_world_label"))
        for eid in cited
    ).lower()
    claim_words = set(re.findall(r"[a-zA-Z]{4,}", claims))
    return len(desc_words & claim_words)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default="output_v13_evidence")
    ap.add_argument("--limit", type=int, default=10)
    ap.add_argument("--show", type=int, default=3)
    args = ap.parse_args()

    root = Path(args.root)
    cases = find_case_dirs(root)[: args.limit]
    counts = Counter()
    total_tcs = 0

    print("root =", root)
    print("cases =", len(cases))
    for idx, case_dir in enumerate(cases, 1):
        result = load_json(case_dir / "v13_evidence_pipeline_result.json")
        meta = as_dict(as_dict(result.get("tc_generation")).get("tc_generation_meta"))
        source = clean(meta.get("source")) or "missing"
        if source in {"deterministic_from_evidence_ledger", "deterministic_tc_fallback", "deterministic_after_llm_failure"}:
            counts["deterministic_source_case"] += 1
        tcs = active_tcs_for_case(case_dir)
        evidence = evidence_for_case(case_dir)
        print("\n" + "=" * 90)
        print(f"CASE {idx}: {case_dir}")
        print("tc_generation_source =", source)
        print("active_tcs =", len(tcs))
        for tc in tcs:
            total_tcs += 1
            desc = clean(tc.get("description") or tc.get("tc_statement"))
            cited = [clean(x) for x in as_list(tc.get("cited_w1_evidence")) if clean(x)]
            quality = clean(tc.get("tc_text_quality")) or ("template_like" if template_like(desc) else "image_specific")
            if quality != "image_specific":
                counts[f"tc_quality_{quality}"] += 1
            if not cited:
                counts["missing_citation"] += 1
            if any(eid not in evidence for eid in cited):
                counts["bad_citation"] += 1
            if claim_overlap(desc, cited, evidence) < 2 and cited:
                counts["weak_w1_overlap"] += 1
            if idx <= args.show:
                print("-", quality, "|", desc)
                print("  cited =", cited, "q =", tc.get("affected_operational_question"), "entity =", tc.get("affected_entity_class"))

    print("\nSUMMARY")
    print("total_tcs =", total_tcs)
    print("issue_counts =", dict(counts))
    return 1 if counts else 0


if __name__ == "__main__":
    raise SystemExit(main())
