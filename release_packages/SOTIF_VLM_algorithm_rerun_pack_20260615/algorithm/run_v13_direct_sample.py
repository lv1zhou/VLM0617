#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Run one image through the direct V13 SOTIF pipeline.

This entrypoint intentionally bypasses the historical V11 W1 runner. The W1
evidence ledger is generated directly by the VLM inside
run_sotif_v13_evidence_pipeline(...), and Python only validates/exports the
resulting trace.
"""

from __future__ import annotations

import json
import os
from datetime import datetime
from pathlib import Path
from typing import Any, Dict

from sotif_teacher_V13_evidence_pipeline import run_sotif_v13_evidence_pipeline


def _clean_text(value: Any) -> str:
    return str(value).strip() if value is not None else ""


def _write_json(path: Path, obj: Dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, ensure_ascii=False, indent=2), encoding="utf-8")


def main() -> int:
    image_url = _clean_text(os.getenv("IMAGE_URL"))
    image_file = _clean_text(os.getenv("IMAGE_FILE"))
    output_dir = Path(_clean_text(os.getenv("OUTPUT_DIR")) or "output_v13_direct")
    model = _clean_text(os.getenv("QWEN_VL_MODEL")) or _clean_text(os.getenv("VLM_MODEL")) or "qwen-vl-max"
    api_key = _clean_text(os.getenv("DASHSCOPE_API_KEY"))
    seed_text = _clean_text(os.getenv("SEED"))
    seed = int(seed_text) if seed_text.isdigit() else None
    ablation_mode = _clean_text(os.getenv("V13_ABLATION_MODE")) or _clean_text(os.getenv("ABLATION_MODE")) or "full"

    if not image_url and not image_file:
        raise SystemExit("Set IMAGE_URL or IMAGE_FILE")

    run_name = datetime.now().strftime("%Y-%m-%d_%H%M%S_strict_run")
    run_dir = output_dir / run_name
    run_dir.mkdir(parents=True, exist_ok=True)

    os.environ.setdefault("VLM0525_UNIFIED_ONLY", "1")

    manifest = {
        "schema_version": "v13_direct_run_manifest_v1",
        "run_directory": str(run_dir),
        "image_url": image_url,
        "image_file": image_file,
        "model": model,
        "w1_policy": "direct_vlm_w1_visual_evidence_plus_llm_tc_eligibility",
        "legacy_python_w1_conversion": "removed",
        "tc_pl_mapping_policy": "llm_only",
        "ablation_mode": ablation_mode,
        "started_at": datetime.now().isoformat(timespec="seconds"),
    }
    _write_json(run_dir / "run_manifest_v13_direct.json", manifest)

    result = run_sotif_v13_evidence_pipeline(
        w1_norm={},
        teacher_full={},
        image_url=image_url,
        image_file=image_file,
        output_dir=str(run_dir),
        model=model,
        api_key=api_key,
        seed=seed,
        num_samples=int(os.getenv("V13_TC_NUM_SAMPLES", "2")),
        tc_temperature=float(os.getenv("V13_TC_TEMPERATURE", "0.3")),
        mapping_temperature=float(os.getenv("V13_MAPPING_TEMPERATURE", "0.05")),
        use_student_pl_keys=True,
        write_outputs=True,
        ablation_mode=ablation_mode,
    )

    manifest["finished_at"] = datetime.now().isoformat(timespec="seconds")
    manifest["pipeline_summary"] = result.get("pipeline_summary", {})
    manifest["generated_files"] = sorted(p.name for p in run_dir.iterdir() if p.is_file())
    _write_json(run_dir / "run_manifest_v13_direct.json", manifest)
    print(json.dumps({"run_dir": str(run_dir), "summary": manifest["pipeline_summary"]}, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
