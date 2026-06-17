#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Aggregate V13 ablation run outputs into CSV and Markdown summaries."""

from __future__ import annotations

import argparse
import csv
import json
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any, Dict, Iterable, List


def clean_text(value: Any) -> str:
    return str(value).strip() if value is not None else ""


def as_dict(value: Any) -> Dict[str, Any]:
    return value if isinstance(value, dict) else {}


def as_list(value: Any) -> List[Any]:
    return value if isinstance(value, list) else []


def load_json(path: Path) -> Dict[str, Any]:
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except Exception:
        return {}


def latest_run_dir(sample_dir: Path) -> Path | None:
    runs = [p for p in sample_dir.iterdir() if p.is_dir()] if sample_dir.exists() else []
    runs = [p for p in runs if (p / "v13_evidence_pipeline_result.json").exists()]
    return sorted(runs)[-1] if runs else None


def iter_sample_runs(root: Path) -> Iterable[Path]:
    for sample_dir in sorted(p for p in root.iterdir() if p.is_dir() and p.name[:3].isdigit()):
        run = latest_run_dir(sample_dir)
        if run:
            yield run


def pl_key(item: Any) -> str:
    if isinstance(item, dict):
        return clean_text(item.get("key") or item.get("pl_key") or item.get("pl") or item.get("id"))
    return clean_text(item)


def summarize_run(run: Path) -> Dict[str, Any]:
    result = load_json(run / "v13_evidence_pipeline_result.json")
    summary = as_dict(result.get("pipeline_summary"))
    ablation = as_dict(result.get("ablation_config")) or load_json(run / "v13_ablation_config.json")
    student = load_json(run / "student_visual_tc_pl_lite_target_v6.json")
    ablation_target = load_json(run / "student_ablation_target.json")
    ablation_quality = load_json(run / "student_ablation_quality.json")
    mapping = load_json(run / "v13_tc_pl_links.json")
    sample_id = run.parent.name
    target_for_mode = ablation_target if ablation_target else student
    target_tcs = as_list(target_for_mode.get("tc"))
    target_pls = as_list(target_for_mode.get("pl"))
    return {
        "sample_id": sample_id,
        "run_dir": str(run),
        "ablation_mode": clean_text(ablation.get("ablation_mode") or summary.get("ablation_mode") or "full"),
        "decision": clean_text(target_for_mode.get("decision")),
        "num_generated_tcs": int(summary.get("num_generated_tcs", 0) or 0),
        "num_retained_tcs": int(summary.get("num_retained_tcs", 0) or 0),
        "num_audit_only_tcs": int(summary.get("num_audit_only_tcs", 0) or 0),
        "num_rejected_tcs": int(summary.get("num_rejected_tcs", 0) or 0),
        "num_tc_pl_links": int(summary.get("num_tc_pl_links", 0) or 0),
        "num_candidate_false_negative_w1": int(summary.get("num_candidate_false_negative_w1", 0) or 0),
        "student_tc_count": len(target_tcs),
        "student_pl_count": len(target_pls),
        "student_valid": bool(summary.get("student_ablation_valid", summary.get("student_lite_v6_valid"))),
        "student_lite_ratio": summary.get("student_lite_v6_compression_ratio"),
        "dropped_unique_pl": int(summary.get("student_lite_v6_dropped_unique_pl", 0) or 0),
        "pl_keys": ";".join(pl_key(x) for x in target_pls if pl_key(x)),
        "mapping_source": clean_text(as_dict(mapping.get("mapping_meta")).get("source")),
        "pl_precision_required": as_dict(mapping.get("mapping_meta")).get("pl_precision_required"),
        "ablation_quality_valid": ablation_quality.get("valid", ""),
    }


def write_outputs(rows: List[Dict[str, Any]], output_root: Path) -> None:
    output_root.mkdir(parents=True, exist_ok=True)
    csv_path = output_root / "ablation_summary.csv"
    fields = [
        "sample_id",
        "ablation_mode",
        "decision",
        "num_generated_tcs",
        "num_retained_tcs",
        "num_audit_only_tcs",
        "num_rejected_tcs",
        "num_tc_pl_links",
        "num_candidate_false_negative_w1",
        "student_tc_count",
        "student_pl_count",
        "student_valid",
        "student_lite_ratio",
        "dropped_unique_pl",
        "pl_keys",
        "mapping_source",
        "pl_precision_required",
        "ablation_quality_valid",
        "run_dir",
    ]
    with csv_path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        for row in rows:
            writer.writerow({field: row.get(field, "") for field in fields})

    by_mode: Dict[str, List[Dict[str, Any]]] = defaultdict(list)
    for row in rows:
        by_mode[clean_text(row.get("ablation_mode")) or "unknown"].append(row)
    lines = ["# V13 Ablation Summary", ""]
    for mode, mode_rows in sorted(by_mode.items()):
        decisions = Counter(clean_text(r.get("decision")) for r in mode_rows)
        tc_counts = Counter(int(r.get("student_tc_count", 0) or 0) for r in mode_rows)
        valid = sum(1 for r in mode_rows if r.get("student_valid") is True)
        dropped = sum(int(r.get("dropped_unique_pl", 0) or 0) for r in mode_rows)
        lines.extend([
            f"## {mode}",
            "",
            f"- samples: {len(mode_rows)}",
            f"- decisions: {dict(decisions)}",
            f"- student_valid: {valid}/{len(mode_rows)}",
            f"- student_tc_count: {dict(sorted(tc_counts.items()))}",
            f"- dropped_unique_pl_total: {dropped}",
            "",
        ])
    (output_root / "ablation_report.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    table_lines = [
        "# V13 Paper Ablation Table",
        "",
        "| Mode | Samples | Activate | Abstain | Student Valid | Avg Generated TC | Avg Retained TC | Avg TC-PL Links | Avg Student TC | Avg Student PL | Dropped PL |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for mode, mode_rows in sorted(by_mode.items()):
        n = len(mode_rows)
        if not n:
            continue
        activate = sum(1 for r in mode_rows if clean_text(r.get("decision")) == "activate")
        abstain = sum(1 for r in mode_rows if clean_text(r.get("decision")) == "abstain")
        valid = sum(1 for r in mode_rows if r.get("student_valid") is True)
        avg_generated = sum(float(r.get("num_generated_tcs", 0) or 0) for r in mode_rows) / n
        avg_retained = sum(float(r.get("num_retained_tcs", 0) or 0) for r in mode_rows) / n
        avg_links = sum(float(r.get("num_tc_pl_links", 0) or 0) for r in mode_rows) / n
        avg_student_tc = sum(float(r.get("student_tc_count", 0) or 0) for r in mode_rows) / n
        avg_student_pl = sum(float(r.get("student_pl_count", 0) or 0) for r in mode_rows) / n
        dropped = sum(int(r.get("dropped_unique_pl", 0) or 0) for r in mode_rows)
        table_lines.append(
            f"| {mode} | {n} | {activate} | {abstain} | {valid}/{n} | "
            f"{avg_generated:.2f} | {avg_retained:.2f} | {avg_links:.2f} | "
            f"{avg_student_tc:.2f} | {avg_student_pl:.2f} | {dropped} |"
        )
    table_lines.extend([
        "",
        "Note: This table reports automatic structural and trace-derived metrics. "
        "Human-audited TC validity, grounding, duplicate rate, and PL precision/F1 "
        "should be added for the final TVT table.",
        "",
    ])
    (output_root / "ablation_paper_table.md").write_text("\n".join(table_lines), encoding="utf-8")


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", required=True, help="Ablation output root or one mode output directory.")
    parser.add_argument("--output-dir", default="", help="Where to write summary files; defaults to --root.")
    args = parser.parse_args()
    root = Path(args.root)
    output_dir = Path(args.output_dir) if clean_text(args.output_dir) else root
    rows: List[Dict[str, Any]] = []
    if any(p.is_dir() and p.name[:3].isdigit() for p in root.iterdir() if root.exists()):
        rows.extend(summarize_run(run) for run in iter_sample_runs(root))
    else:
        for mode_dir in sorted(p for p in root.iterdir() if p.is_dir()):
            rows.extend(summarize_run(run) for run in iter_sample_runs(mode_dir))
    write_outputs(rows, output_dir)
    print(json.dumps({"rows": len(rows), "output_dir": str(output_dir)}, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
