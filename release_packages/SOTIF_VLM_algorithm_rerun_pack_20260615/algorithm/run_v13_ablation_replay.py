#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Replay V13 paper ablations from saved full pipeline traces."""

from __future__ import annotations

import argparse
import json
import os
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, Iterable, List

from sotif_teacher_V13_evidence_pipeline import (
    _ablation_config,
    run_sotif_v13_replay_ablation_from_result,
)


DEFAULT_REPLAY_MODES = [
    "no_iso_review",
    "no_pl_precision",
    "student_answer_only",
    "student_no_salient_overlap",
]


def clean_text(value: Any) -> str:
    return str(value).strip() if value is not None else ""


def load_json(path: Path) -> Dict[str, Any]:
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except Exception:
        return {}


def latest_run_dir(sample_dir: Path) -> Path | None:
    runs = [p for p in sample_dir.iterdir() if p.is_dir()] if sample_dir.exists() else []
    runs = [p for p in runs if (p / "v13_evidence_pipeline_result.json").exists()]
    return sorted(runs)[-1] if runs else None


def iter_full_runs(root: Path) -> Iterable[Path]:
    if (root / "v13_evidence_pipeline_result.json").exists():
        yield root
        return
    if any(p.is_dir() and p.name[:3].isdigit() for p in root.iterdir() if root.exists()):
        for sample_dir in sorted(p for p in root.iterdir() if p.is_dir() and p.name[:3].isdigit()):
            run = latest_run_dir(sample_dir)
            if run:
                yield run
        return
    for mode_or_group in sorted(p for p in root.iterdir() if p.is_dir()):
        for sample_dir in sorted(p for p in mode_or_group.iterdir() if p.is_dir() and p.name[:3].isdigit()):
            run = latest_run_dir(sample_dir)
            if run:
                yield run


def load_full_trace(run_dir: Path) -> Dict[str, Any]:
    trace = load_json(run_dir / "v13_ablation_trace.json")
    result = load_json(run_dir / "v13_evidence_pipeline_result.json")
    manifest = load_json(run_dir / "run_manifest_v13_direct.json")
    full = result
    if trace:
        full = dict(result)
        for key, value in trace.items():
            full.setdefault(key, value)
        full["evidence_ledger"] = trace.get("evidence_ledger", result.get("evidence_ledger", {}))
        full["tc_generation"] = trace.get("tc_generation", result.get("tc_generation", {}))
        full["tc_verification_report"] = trace.get("tc_verification_report", result.get("tc_verification_report", {}))
        full["tc_reliability_gate"] = trace.get("tc_reliability_gate", result.get("tc_reliability_gate", {}))
        full["tc_pl_mapping"] = trace.get("tc_pl_mapping", result.get("tc_pl_mapping", {}))
        full["student_structured_raw"] = trace.get("student_structured", result.get("student_structured_raw", {}))
        full["student_tc_priority_rank"] = trace.get("student_tc_priority_rank", result.get("student_tc_priority_rank", {}))
    full["image_url"] = clean_text(full.get("image_url")) or clean_text(manifest.get("image_url"))
    full["image_file"] = clean_text(full.get("image_file")) or clean_text(manifest.get("image_file"))
    full["source_run_dir"] = str(run_dir)
    return full


def parse_modes(value: str) -> List[str]:
    modes = [clean_text(x) for x in value.split(",") if clean_text(x)]
    return modes or list(DEFAULT_REPLAY_MODES)


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--full-root", required=True, help="Full pipeline output root or one full run directory.")
    parser.add_argument("--output-root", required=True, help="Replay ablation output root.")
    parser.add_argument("--modes", default=",".join(DEFAULT_REPLAY_MODES))
    parser.add_argument("--model", default=os.getenv("QWEN_VL_MODEL", "qwen-vl-max"))
    parser.add_argument("--api-key", default=os.getenv("DASHSCOPE_API_KEY", ""))
    parser.add_argument("--mapping-temperature", type=float, default=float(os.getenv("V13_MAPPING_TEMPERATURE", "0.05")))
    parser.add_argument("--skip-existing", action="store_true")
    args = parser.parse_args()

    modes = parse_modes(args.modes)
    for mode in modes:
        _ablation_config(mode)

    full_runs = list(iter_full_runs(Path(args.full_root)))
    output_root = Path(args.output_root)
    output_root.mkdir(parents=True, exist_ok=True)
    rows = []
    for run_dir in full_runs:
        full = load_full_trace(run_dir)
        sample_name = run_dir.parent.name if run_dir.parent.name[:3].isdigit() else clean_text(full.get("sample_id")) or run_dir.name
        for mode in modes:
            out_dir = output_root / mode / sample_name / (datetime.now().strftime("%Y-%m-%d_%H%M%S") + "_replay_run")
            if args.skip_existing:
                existing_parent = output_root / mode / sample_name
                if existing_parent.exists() and any(p.is_dir() for p in existing_parent.iterdir()):
                    continue
            result = run_sotif_v13_replay_ablation_from_result(
                full,
                output_dir=str(out_dir),
                model=args.model,
                api_key=args.api_key,
                ablation_mode=mode,
                mapping_temperature=args.mapping_temperature,
                write_outputs=True,
            )
            rows.append({
                "sample": sample_name,
                "mode": mode,
                "run_dir": str(out_dir),
                "summary": result.get("pipeline_summary", {}),
            })
            print(json.dumps(rows[-1], ensure_ascii=False))

    (output_root / "replay_manifest.json").write_text(json.dumps({
        "schema_version": "v13_ablation_replay_manifest_v1",
        "full_root": str(Path(args.full_root)),
        "output_root": str(output_root),
        "modes": modes,
        "num_full_runs": len(full_runs),
        "num_replay_runs": len(rows),
        "runs": rows,
    }, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps({"num_full_runs": len(full_runs), "num_replay_runs": len(rows)}, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
